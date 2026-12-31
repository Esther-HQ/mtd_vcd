"""Stage 4: build shot-level lexical / dense features and video-level score matrices.

Outputs (mtd_vcd/cache/features/):
  video_scores.npz : vis_lex, vis_dense, vis_distinct, aud_lex, aud_dense, has_speech flags
  dense_shot_meta.json / lex config
  video_meta.json  : ordered ref/query ids, shot offsets
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from .common import (
    CACHE_DIR, DATA_DIR, FIELDS, FIELD_WEIGHTS, LOG_DIR, MODEL_DIR, ensure_dirs,
    read_csv_dicts, read_json, write_json, SEED, set_seed,
)

FEAT_DIR = Path(os.environ.get("MTD_FEAT_DIR", str(CACHE_DIR / "features")))
FEAT_DIR.mkdir(parents=True, exist_ok=True)
CAP_DIR = Path(os.environ.get("MTD_CAPTION_DIR", str(CACHE_DIR / "captions")))
ASR_DIR = CACHE_DIR / "asr"
SHOT_DIR = CACHE_DIR / "shots"
FP_DIR = CACHE_DIR / "fingerprint"

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "from", "by",
    "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those",
    "it", "its", "as", "into", "over", "under", "while", "then", "than", "very", "some",
    "there", "their", "they", "his", "her", "he", "she", "we", "you", "i", "not", "no",
    "can", "could", "would", "should", "has", "have", "had", "do", "does", "did", "but",
    "if", "so", "up", "out", "about", "also", "more", "most", "other", "such", "only",
    "video", "shot", "scene", "frame", "image", "one", "two", "three", "first", "second",
    "new", "using", "used", "shows", "showing", "shown", "appears", "appear", "visible",
}

try:
    from snowballstemmer import SnowballStemmer
    _STEMMER = SnowballStemmer("english")
    def stem_word(w: str) -> str:
        try:
            return _STEMMER.stemWord(w)
        except Exception:
            return w
except Exception:
    _STEMMER = None
    def stem_word(w: str) -> str:
        if len(w) > 4 and w.endswith("ing"):
            return w[:-3]
        if len(w) > 4 and w.endswith("ed"):
            return w[:-2]
        if len(w) > 4 and w.endswith("es"):
            return w[:-2]
        if len(w) > 3 and w.endswith("s"):
            return w[:-1]
        return w

_TOKEN_RE = re.compile(r"[a-z0-9]+")
DISTINCT_FIELDS = ("on_screen_text", "brand_or_logo")


def tokenize(text: str, do_stem: bool = True) -> List[str]:
    out = []
    for t in _TOKEN_RE.findall((text or "").lower()):
        if t in STOPWORDS:
            continue
        if len(t) < 2 and not t.isdigit():
            continue
        out.append(stem_word(t) if do_stem else t)
    return out


def clean_phrase(text: str) -> str:
    toks = _TOKEN_RE.findall((text or "").lower())
    toks = [t for t in toks if t not in STOPWORDS and (len(t) >= 2 or t.isdigit())]
    return " ".join(toks)


def keyword_keys(keywords: Sequence[str]) -> List[str]:
    keys = []
    seen = set()
    for kw in keywords or []:
        if not isinstance(kw, str):
            kw = str(kw)
        phrase = clean_phrase(kw)
        if phrase and phrase not in seen:
            seen.add(phrase)
            keys.append(phrase)
        for t in tokenize(kw, do_stem=True):
            if t not in seen:
                seen.add(t)
                keys.append(t)
    return keys


def load_caption_shots(video_id: str, role: str, rel_path: str) -> List[Dict[str, Any]]:
    p = CAP_DIR / f"{video_id}.json"
    if p.exists():
        doc = read_json(p)
        return doc.get("shots", [])
    # fallback: legacy whole-video description only (used only when explicitly allowed)
    if os.environ.get("MTD_ALLOW_LEGACY_FALLBACK") == "1":
        for leg in [Path("video_to_words/all_videos_manifest_description.csv"),
                    Path("COSENT_text_embedding-master/BM25_calculate/851captions_first.csv")]:
            if leg.exists():
                rows = read_csv_dicts(leg)
                for r in rows:
                    if r.get("video_id") == video_id and r.get("description", "").strip():
                        return [{"shot_id": 0, "start_time": 0.0, "end_time": 0.0, "fields": {
                            "subject": r["description"], "scene": "", "action_sequence": "",
                            "on_screen_text": "", "brand_or_logo": "", "composition": "",
                            "camera_motion": "", "keywords": []}}]
    raise FileNotFoundError(f"Caption missing for {video_id}: {p}")


def build_video_record(row: Dict[str, Any]) -> Dict[str, Any]:
    vid = row["video_id"]
    shots_doc = read_json(SHOT_DIR / f"{vid}.json")
    shots = shots_doc["shots"]
    cap_by_id = {}
    caps = load_caption_shots(vid, row["role"], row["rel_path"])
    for c in caps:
        cap_by_id[int(c.get("shot_id", len(cap_by_id)))] = c
    shot_rows = []
    keywords: List[str] = []
    seen_kw = set()
    for s in shots:
        sid = int(s["shot_id"])
        c = cap_by_id.get(sid)
        if c is None:
            # align by chronological order if shot ids differ
            idx = int(sid)
            c = caps[idx] if idx < len(caps) else None
        fields = (c or {}).get("fields", {}) if c else {}
        fvals = {}
        for f in FIELDS:
            v = fields.get(f, "")
            if isinstance(v, list):
                v = "; ".join(map(str, v))
            fvals[f] = re.sub(r"\s+", " ", str(v or "")).strip()
        kws = fields.get("keywords", []) if c else []
        if isinstance(kws, str):
            kws = [kws]
        for k in kws:
            k = str(k).strip()
            if k and k.lower() not in seen_kw:
                seen_kw.add(k.lower())
                keywords.append(k)
        full = " ".join(fvals[f] for f in FIELDS if fvals[f]).strip()
        distinct_text = " ".join(fvals[f] for f in DISTINCT_FIELDS if fvals[f]).strip()
        shot_rows.append({
            "shot_id": sid,
            "start_time": float(s.get("start_time", 0.0)),
            "end_time": float(s.get("end_time", 0.0)),
            "fields": fvals,
            "full_text": full,
            "distinct_text": distinct_text,
            "keywords": kws,
            "tokens_by_field": {f: tokenize(fvals[f]) for f in FIELDS},
            "tokens_full": tokenize(full),
            "tokens_distinct": tokenize(distinct_text),
        })
    # ASR
    asr_p = ASR_DIR / f"{vid}.json"
    asr_shots = []
    has_speech = False
    if asr_p.exists():
        asr = read_json(asr_p)
        asr_by = {int(x["shot_id"]): x.get("text", "") for x in asr.get("shots", [])}
        for s in shot_rows:
            txt = (asr_by.get(int(s["shot_id"]), "") or "").strip()
            toks = tokenize(txt)
            if toks:
                has_speech = True
            asr_shots.append({"shot_id": s["shot_id"], "text": txt, "tokens": toks})
    else:
        for s in shot_rows:
            asr_shots.append({"shot_id": s["shot_id"], "text": "", "tokens": []})
    # keyword keys: generated keywords; fallback content tokens if none
    kkeys = keyword_keys(keywords)
    if not kkeys:
        fallback = []
        for s in shot_rows:
            fallback.extend(s["tokens_full"])
        kkeys = list(dict.fromkeys(fallback))
    return {
        "video_id": vid,
        "role": row["role"],
        "source_id": row["source_id"],
        "variant_type": row["variant_type"],
        "family": row.get("family", ""),
        "category": row.get("category", ""),
        "split": row.get("split", ""),
        "shots": shot_rows,
        "keywords_raw": keywords,
        "keyword_keys": kkeys,
        "asr_shots": asr_shots,
        "has_speech": has_speech,
        "full_text": " ".join(s["full_text"] for s in shot_rows if s["full_text"]),
        "asr_full_text": " ".join(x["text"] for x in asr_shots if x["text"]),
    }


# ---------------- BM25 sparse ----------------
def build_bm25_sparse(ref_docs: List[List[str]], q_docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
    """Return csr W (n_ref x V) and csr Q (n_q x V) such that (Q @ W.T)[q, d] = standard BM25."""
    from scipy import sparse

    N = len(ref_docs)
    doc_len = np.asarray([len(d) for d in ref_docs], dtype=np.float32)
    avgdl = float(doc_len.mean()) if N and doc_len.sum() > 0 else 1.0
    df: Counter = Counter()
    tf_list = []
    for d in ref_docs:
        c = Counter(d)
        tf_list.append(c)
        df.update(c.keys())
    idf = {}
    for t, f in df.items():
        idf[t] = math.log(N - f + 0.5) - math.log(f + 0.5)
    neg = [v for v in idf.values() if v < 0]
    if neg:
        eps = 0.25
        avg_idf = sum(idf.values()) / len(idf)
        for t in list(idf.keys()):
            if idf[t] < 0:
                idf[t] = eps * avg_idf
    vocab = {t: i for i, t in enumerate(sorted(idf.keys()))}
    V = len(vocab)
    # W rows
    w_rows, w_cols, w_data = [], [], []
    for i, c in enumerate(tf_list):
        dl = doc_len[i]
        denom_const = k1 * (1.0 - b + b * dl / avgdl)
        for t, f in c.items():
            j = vocab.get(t)
            if j is None:
                continue
            w = (f * (k1 + 1.0)) / (f + denom_const)
            if w != 0.0:
                w_rows.append(i); w_cols.append(j); w_data.append(w)
    W = sparse.coo_matrix((np.asarray(w_data, dtype=np.float32), (w_rows, w_cols)), shape=(N, V)).tocsr()
    # Q rows
    q_rows, q_cols, q_data = [], [], []
    for i, d in enumerate(q_docs):
        c = Counter(d)
        for t, f in c.items():
            j = vocab.get(t)
            if j is None:
                continue
            q_rows.append(i); q_cols.append(j); q_data.append(float(f) * idf.get(t, 0.0))
    Q = sparse.coo_matrix((np.asarray(q_data, dtype=np.float32), (q_rows, q_cols)), shape=(len(q_docs), V)).tocsr()
    return Q, W


def align_score(S: np.ndarray, gap_q: float = 0.25) -> float:
    """Subsequence alignment: all query shots aligned to an ordered subset of ref shots.

    Query shots may be skipped at cost gap_q; skipping ref shots is free.  Returns score/n_q.
    """
    nq, nr = S.shape
    if nq == 0 or nr == 0:
        return 0.0
    prev = np.zeros(nr + 1, dtype=np.float32)
    for i in range(nq):
        base = prev[0] - gap_q
        cand = np.maximum(prev[:-1] + S[i], prev[1:] - gap_q)
        cand = np.maximum(cand, base)
        cur = np.empty(nr + 1, dtype=np.float32)
        cur[0] = base
        cur[1:] = np.maximum.accumulate(cand)
        prev = cur
    return float(prev[nr] / nq)


def _flat_shots(videos: List[Dict[str, Any]], key: str, token_field: Optional[str] = None):
    """Return flat list of (video_idx, shot_idx) and token lists for non-empty docs."""
    flat = []
    docs = []
    for vi, v in enumerate(videos):
        for si, s in enumerate(v[key]):
            if token_field is None:
                toks = s.get("tokens", [])
            else:
                toks = s.get(token_field, [])
            if toks:
                flat.append((vi, si))
                docs.append(toks)
    return flat, docs


def dense_encode(texts: List[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    import torch
    local = MODEL_DIR / "all-MiniLM-L6-v2"
    mp = str(local) if (local / "config.json").exists() else model_name
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading sentence model {mp} on {dev}...", flush=True)
    model = SentenceTransformer(mp, device=dev, local_files_only=(local / "config.json").exists())
    try:
        model.max_seq_length = 128
    except Exception:
        pass
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True, device=dev)
    emb = np.asarray(emb, dtype=np.float32)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb


def compute_audio_matrices(ref_vids, q_vids, model_name: str):
    R = len(ref_vids); Qn = len(q_vids)
    rflat, rdocs = _flat_shots(ref_vids, "asr_shots")
    qflat, qdocs = _flat_shots(q_vids, "asr_shots")
    print(f"audio text shots: ref={len(rdocs)} query={len(qdocs)}", flush=True)
    lex = np.zeros((Qn, R), dtype=np.float32)
    dense = np.zeros((Qn, R), dtype=np.float32)
    if not rdocs or not qdocs:
        return lex, dense, {"r_shots": len(rdocs), "q_shots": len(qdocs)}
    # lexical shot matrix
    Qmat, Wmat = build_bm25_sparse(rdocs, qdocs, 1.5, 0.75)
    S = (Qmat @ Wmat.T).toarray().astype(np.float32)
    del Qmat, Wmat
    # mapping shots -> video contiguous offsets
    r_off = defaultdict(list); q_off = defaultdict(list)
    for k, (vi, si) in enumerate(rflat): r_off[vi].append(k)
    for k, (vi, si) in enumerate(qflat): q_off[vi].append(k)
    r_off = {k: np.asarray(v, dtype=np.int32) for k, v in r_off.items()}
    q_off = {k: np.asarray(v, dtype=np.int32) for k, v in q_off.items()}
    # precompute ref video row blocks
    for qi, qv in enumerate(q_vids):
        qidx = q_off.get(qi)
        if qidx is None:
            continue
        for ri, rv in enumerate(ref_vids):
            ridx = r_off.get(ri)
            if ridx is None:
                continue
            blk = S[np.ix_(qidx, ridx)]
            mx = float(blk.max()) if blk.size else 0.0
            if mx > 0:
                blk = blk / mx
            lex[qi, ri] = align_score(blk, gap_q=0.25)
    del S
    # dense
    rtexts = [" ".join(ref_vids[vi]["asr_shots"][si]["tokens"]) for vi, si in rflat]
    qtexts = [" ".join(q_vids[vi]["asr_shots"][si]["tokens"]) for vi, si in qflat]
    both = dense_encode(rtexts + qtexts, model_name)
    re, qe = both[:len(rtexts)], both[len(rtexts):]
    D = (qe @ re.T).astype(np.float32)
    D = np.clip(D, 0.0, 1.0)
    for qi, qv in enumerate(q_vids):
        qidx = q_off.get(qi)
        if qidx is None:
            continue
        for ri, rv in enumerate(ref_vids):
            ridx = r_off.get(ri)
            if ridx is None:
                continue
            blk = D[np.ix_(qidx, ridx)]
            dense[qi, ri] = align_score(blk, gap_q=0.25)
    return lex, dense, {"r_shots": len(rdocs), "q_shots": len(qdocs)}


def _video_ranges(videos, key="shots"):
    starts, ends = [], []
    c = 0
    for v in videos:
        starts.append(c)
        c += len(v[key])
        ends.append(c)
    return starts, ends


def align_blocks(mat: np.ndarray, q_starts, q_ends, r_starts, r_ends, scale_per_query: bool = True, gap_ratio: float = 0.25):
    """Align every (query video, ref video) block of a flat shot-shot matrix."""
    Qn, R = len(q_starts), len(r_starts)
    out = np.zeros((Qn, R), dtype=np.float32)
    for qi in range(Qn):
        q0, q1 = q_starts[qi], q_ends[qi]
        if q1 <= q0:
            continue
        sub = mat[q0:q1, :]
        mx = float(sub.max()) if scale_per_query else 1.0
        if mx <= 0:
            continue
        for ri in range(R):
            r0, r1 = r_starts[ri], r_ends[ri]
            if r1 <= r0:
                continue
            blk = sub[:, r0:r1] / mx if scale_per_query else sub[:, r0:r1]
            out[qi, ri] = align_score(blk, gap_q=gap_ratio)
    return out


def build_visual_matrices(ref_vids, q_vids, model_name: str, weight_grid: bool = False):
    """Faithful shot-level field-weighted BM25 + dense features.

    For every field f, field BM25 scores are computed between reference shots and query
    shots, weighted, and summed into one shot-shot matrix L.  Video scores are then
    obtained by subsequence alignment.  Dense scores are aligned separately.
    When weight_grid=True, the distinctive-field weight variants 1.0 and 3.0
    (default is 2.0) are accumulated in the same BM25 pass and aligned too.
    """
    R = len(ref_vids); Qn = len(q_vids)
    n_r = sum(len(v["shots"]) for v in ref_vids)
    n_q = sum(len(v["shots"]) for v in q_vids)
    print(f"visual shots: refs={n_r} queries={n_q} weight_grid={weight_grid}", flush=True)
    L = np.zeros((n_q, n_r), dtype=np.float32)
    L_dist = np.zeros((n_q, n_r), dtype=np.float32)
    L_w1 = np.zeros((n_q, n_r), dtype=np.float32) if weight_grid else None
    L_w3 = np.zeros((n_q, n_r), dtype=np.float32) if weight_grid else None
    for f in FIELDS:
        r_global, rdocs = [], []
        for v in ref_vids:
            for s in v["shots"]:
                toks = s["tokens_by_field"].get(f, [])
                if toks:
                    r_global.append(s.get("_global_idx", -1)); rdocs.append(toks)
        q_global, qdocs = [], []
        for v in q_vids:
            for s in v["shots"]:
                toks = s["tokens_by_field"].get(f, [])
                if toks:
                    q_global.append(s.get("_global_idx", -1)); qdocs.append(toks)
        if not rdocs or not qdocs:
            print(f"field {f}: empty, skipped", flush=True)
            continue
        Qmat, Wmat = build_bm25_sparse(rdocs, qdocs, 1.5, 0.75)
        S = (Qmat @ Wmat.T).toarray().astype(np.float32)
        del Qmat, Wmat
        w = float(FIELD_WEIGHTS.get(f, 1.0))
        idx = np.ix_(np.asarray(q_global, dtype=np.int64), np.asarray(r_global, dtype=np.int64))
        L[idx] += w * S
        is_dist = f in DISTINCT_FIELDS
        if is_dist:
            L_dist[idx] += S
        if weight_grid:
            if is_dist:
                L_w1[idx] += 1.0 * S
                L_w3[idx] += 3.0 * S
            else:
                L_w1[idx] += S
                L_w3[idx] += S
        del S
        gc.collect()
        print(f"  field {f}: ref_docs={len(rdocs)} q_docs={len(qdocs)} done", flush=True)
    r_starts, r_ends = _video_ranges(ref_vids)
    q_starts, q_ends = _video_ranges(q_vids)
    print("aligning lexical shot matrix...", flush=True)
    vis_lex = align_blocks(L, q_starts, q_ends, r_starts, r_ends, scale_per_query=True, gap_ratio=0.25)
    vis_distinct = align_blocks(L_dist, q_starts, q_ends, r_starts, r_ends, scale_per_query=True, gap_ratio=0.25)
    lex_out = {"default": vis_lex}
    if weight_grid:
        print("aligning field-weight sensitivity matrices...", flush=True)
        lex_out["w1"] = align_blocks(L_w1, q_starts, q_ends, r_starts, r_ends, scale_per_query=True, gap_ratio=0.25)
        lex_out["w3"] = align_blocks(L_w3, q_starts, q_ends, r_starts, r_ends, scale_per_query=True, gap_ratio=0.25)
    del L, L_dist, L_w1, L_w3
    gc.collect()
    print("lexical alignment done", flush=True)

    # dense visual
    rtexts = []
    qtexts = []
    for v in ref_vids:
        for s in v["shots"]:
            rtexts.append(s["full_text"] or "empty")
    for v in q_vids:
        for s in v["shots"]:
            qtexts.append(s["full_text"] or "empty")
    print(f"dense visual shots: ref={len(rtexts)} query={len(qtexts)}", flush=True)
    both = dense_encode(rtexts + qtexts, model_name)
    re, qe = both[:len(rtexts)], both[len(rtexts):]
    D = (qe @ re.T).astype(np.float32)
    D = np.clip(D, 0.0, 1.0)
    del re, qe
    gc.collect()
    print("aligning dense shot matrix...", flush=True)
    vis_dense = align_blocks(D, q_starts, q_ends, r_starts, r_ends, scale_per_query=False, gap_ratio=0.25)
    del D
    gc.collect()
    print("  dense video alignment done", flush=True)
    return lex_out, vis_dense, vis_distinct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--weight-grid", action="store_true")
    ap.add_argument("--video-ids", default="", help="debug/pilot subset: comma-separated ids")
    args = ap.parse_args()
    ensure_dirs(); set_seed(SEED)
    manifest = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    if args.video_ids:
        ids = set(x.strip() for x in args.video_ids.split(",") if x.strip())
        manifest = [r for r in manifest if r["video_id"] in ids]
    refs_rows = [r for r in manifest if r["role"] == "ref"]
    q_rows = [r for r in manifest if r["role"] == "query"]
    print(f"building features for refs={len(refs_rows)} queries={len(q_rows)}", flush=True)
    t0 = time.time()
    ref_vids = []
    for i, r in enumerate(refs_rows):
        ref_vids.append(build_video_record(r))
        if (i + 1) % 50 == 0 or i + 1 == len(refs_rows):
            print(f"  loaded refs {i+1}/{len(refs_rows)}", flush=True)
    q_vids = []
    for i, r in enumerate(q_rows):
        q_vids.append(build_video_record(r))
        if (i + 1) % 100 == 0 or i + 1 == len(q_rows):
            print(f"  loaded queries {i+1}/{len(q_rows)}", flush=True)
    # save compact video metadata (without heavy per-shot tokens)
    def compact(v):
        return {k: v[k] for k in ("video_id", "role", "source_id", "variant_type", "family", "category", "split", "has_speech")}
    write_json(FEAT_DIR / "video_meta.json", {
        "refs": [compact(v) for v in ref_vids],
        "queries": [compact(v) for v in q_vids],
        "ref_shot_counts": [len(v["shots"]) for v in ref_vids],
        "query_shot_counts": [len(v["shots"]) for v in q_vids],
        "ref_asr_shot_counts": [sum(1 for s in v["asr_shots"] if s["tokens"]) for v in ref_vids],
        "query_asr_shot_counts": [sum(1 for s in v["asr_shots"] if s["tokens"]) for v in q_vids],
    })
    # keyword stats
    kw_data = {"refs": {}, "queries": {}}
    for v in ref_vids:
        kw_data["refs"][v["video_id"]] = v["keyword_keys"]
    for v in q_vids:
        kw_data["queries"][v["video_id"]] = v["keyword_keys"]
    write_json(FEAT_DIR / "keywords.json", kw_data)

    # global shot indices for the shot-shot matrix
    off = 0
    for v in ref_vids:
        for s in v["shots"]:
            s["_global_idx"] = off; off += 1
    off = 0
    for v in q_vids:
        for s in v["shots"]:
            s["_global_idx"] = off; off += 1
    lex_out, vis_dense, vis_distinct = build_visual_matrices(ref_vids, q_vids, args.model, weight_grid=args.weight_grid)
    lex_default = lex_out["default"]
    out = {
        "vis_lex": lex_default,
        "vis_dense": vis_dense,
        "vis_distinct": vis_distinct,
        "has_speech_q": np.asarray([v["has_speech"] for v in q_vids], dtype=np.uint8),
        "has_speech_r": np.asarray([v["has_speech"] for v in ref_vids], dtype=np.uint8),
    }
    for name, arr in lex_out.items():
        if name != "default":
            out[f"vis_lex_{name}"] = arr
    if not args.skip_audio:
        aud_lex, aud_dense, astats = compute_audio_matrices(ref_vids, q_vids, args.model)
        out["aud_lex"] = aud_lex
        out["aud_dense"] = aud_dense
        write_json(FEAT_DIR / "audio_feature_stats.json", astats)
    np.savez_compressed(FEAT_DIR / "video_scores.npz", **out)
    print(f"saved video_scores.npz in {time.time()-t0:.1f}s; keys={list(out.keys())}", flush=True)
    print("shapes:", {k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
