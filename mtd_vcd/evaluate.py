"""Stage 5: calibration on validation, frozen evaluation on test, ablations and reports.

Usage (from ASCII junction cwd):
    python -X utf8 -m mtd_vcd.evaluate
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    CACHE_DIR, DATA_DIR, FAMILY_LABELS, LOG_DIR, RESULT_DIR as BASE_RESULT_DIR, ensure_dirs,
    read_csv_dicts, read_json, write_csv, write_json, SEED,
)

RESULT_DIR = Path(os.environ.get("MTD_RESULT_DIR", str(BASE_RESULT_DIR)))
RESULT_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR = Path(os.environ.get("MTD_FEAT_DIR", str(CACHE_DIR / "features")))
FP_DIR = Path(os.environ.get("MTD_FP_DIR", str(CACHE_DIR / "fingerprint")))
ASR_DIR = Path(os.environ.get("MTD_ASR_DIR", str(CACHE_DIR / "asr")))
ASR_NOVAD_DIR = Path(os.environ.get("MTD_ASR_NOVAD_DIR", str(CACHE_DIR / "asr_no_vad")))
SHOT_DIR = CACHE_DIR / "shots"
CAPTION_DIR = Path(os.environ.get("MTD_CAPTION_DIR", str(CACHE_DIR / "captions")))

RHO_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0]
THETA_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
MIN_HITS_GRID = [3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
ALPHA_GRID = [round(0.1 * i, 2) for i in range(11)]
DELTA_GRID = [round(0.05 * i, 3) for i in range(7)]
FP_RATIO_THRESHOLD = 3.0


def minmax_ones(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def minmax_zero(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    hi = float(x.max())
    lo = float(x.min())
    if hi <= 1e-12:
        return np.zeros_like(x)
    if hi - lo < 1e-12:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def select_threshold(pos: np.ndarray, neg: np.ndarray, target_fpr: float) -> Tuple[float, float, float]:
    """Select score threshold: max recall subject to FPR <= target_fpr.

    Returns (threshold, recall, fpr).  Among thresholds on the max-recall plateau we
    take the lowest threshold (the ROC point closest to the allowed FPR budget); this
    keeps the largest candidate set with the same recall.  If no threshold satisfies
    the target FPR, a threshold strictly above every score (recall=0, FPR=0) is returned.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    P, N = len(pos), len(neg)
    if P == 0:
        return 0.0, 0.0, 0.0
    if N == 0:
        return float(pos.min()), 1.0, 0.0
    ts = np.unique(np.concatenate([pos, neg]))
    spos = np.sort(pos)
    sneg = np.sort(neg)
    rec = (P - np.searchsorted(spos, ts, side="left")) / P
    fpr = (N - np.searchsorted(sneg, ts, side="left")) / N
    valid = fpr <= target_fpr + 1e-12
    if not valid.any():
        # No observed score threshold achieves the target FPR.  The smallest-FPR
        # achievable operating point is a threshold strictly above every score.
        t = float(np.nextafter(ts.max(), np.inf))
        return t, 0.0, 0.0
    # maximize recall; tie -> lowest threshold (use the allowed FPR budget)
    cand = np.where(valid)[0]
    best = max(cand, key=lambda i: (rec[i], -ts[i]))
    return float(ts[best]), float(rec[best]), float(fpr[best])


class MTDEvaluator:
    def __init__(self, force_fp: bool = False):
        self.meta = read_json(FEAT_DIR / "video_meta.json")
        self.refs = self.meta["refs"]
        self.queries = self.meta["queries"]
        self.R = len(self.refs)
        self.Qn = len(self.queries)
        self.ref_index = {r["video_id"]: i for i, r in enumerate(self.refs)}
        self.true_ref = np.asarray([self.ref_index[q["source_id"]] for q in self.queries], dtype=np.int32)
        self.split = np.asarray([q["split"] for q in self.queries])
        self.val_idx = np.where(self.split == "val")[0]
        self.test_idx = np.where(self.split == "test")[0]
        print(f"loaded meta: R={self.R}, Q={self.Qn}, val={len(self.val_idx)}, test={len(self.test_idx)}", flush=True)
        d = np.load(FEAT_DIR / "video_scores.npz")
        self.vis_lex = d["vis_lex"].astype(np.float64)
        self.vis_dense = d["vis_dense"].astype(np.float64)
        self.vis_distinct = d["vis_distinct"].astype(np.float64)
        self.has_speech_q = d["has_speech_q"].astype(bool)
        self.aud_lex = d["aud_lex"].astype(np.float64) if "aud_lex" in d else np.zeros((self.Qn, self.R))
        self.aud_dense = d["aud_dense"].astype(np.float64) if "aud_dense" in d else np.zeros((self.Qn, self.R))
        # extra weight-grid matrices if present
        self.vis_lex_variants = {k: d[k].astype(np.float64) for k in d.files if k.startswith("vis_lex_")}
        print("feature matrices:", {k: getattr(self, k).shape for k in ("vis_lex", "vis_dense", "aud_lex", "aud_dense", "vis_distinct")}, flush=True)

        kw = read_json(FEAT_DIR / "keywords.json")
        self.ref_keys = [list(kw["refs"].get(r["video_id"], [])) for r in self.refs]
        self.q_keys = [list(kw["queries"].get(q["video_id"], [])) for q in self.queries]
        self.ref_key_sets = [set(x) for x in self.ref_keys]
        self.df = Counter()
        self.postings: Dict[str, List[int]] = defaultdict(list)
        for ri, ks in enumerate(self.ref_key_sets):
            for k in ks:
                self.df[k] += 1
                self.postings[k].append(ri)
        print(f"keyword vocab={len(self.df)}, refs with keywords={sum(1 for x in self.ref_keys if x)}", flush=True)

        self.fp_stats_path = FEAT_DIR / "fp_stats.npz"
        if force_fp or not self.fp_stats_path.exists():
            self._build_fp_stats()
        fp = np.load(self.fp_stats_path)
        self.fp_peak = fp["peak"].astype(np.int32)
        self.fp_second = fp["second"].astype(np.int32)
        self.fp_total = fp["total"].astype(np.int32)
        self.fp_ratio = fp["ratio"].astype(np.float64)
        print("fp stats loaded: peak>0 pairs=", int((self.fp_peak > 0).sum()), flush=True)

    # ---------------- fingerprint ----------------
    def _build_fp_stats(self) -> None:
        t0 = time.time()
        print("building fingerprint offset statistics...", flush=True)
        hs, rs, ans = [], [], []
        for ri, r in enumerate(self.refs):
            p = FP_DIR / f"{r['video_id']}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            if len(d["hashes"]) == 0:
                continue
            hs.append(d["hashes"].astype(np.int64))
            ans.append(d["anchors"].astype(np.int32))
            rs.append(np.full(len(d["hashes"]), ri, dtype=np.int32))
        Qn, R = self.Qn, self.R
        peak = np.zeros((Qn, R), dtype=np.int16)
        second = np.zeros((Qn, R), dtype=np.int16)
        total = np.zeros((Qn, R), dtype=np.int32)
        ratio = np.zeros((Qn, R), dtype=np.float32)
        if not hs:
            np.savez_compressed(self.fp_stats_path, peak=peak, second=second, total=total, ratio=ratio)
            return
        all_h = np.concatenate(hs); all_r = np.concatenate(rs); all_a = np.concatenate(ans)
        order = np.argsort(all_h, kind="stable")
        all_h = all_h[order]; all_r = all_r[order]; all_a = all_a[order]
        uniq, first = np.unique(all_h, return_index=True)
        last = np.r_[first[1:], len(all_h)].astype(np.int64)
        print(f"ref fingerprint index: postings={len(all_h)}, unique hashes={len(uniq)}", flush=True)
        n_ref_files = 0
        for qi in range(Qn):
            vid = self.queries[qi]["video_id"]
            p = FP_DIR / f"{vid}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            qh = d["hashes"].astype(np.int64); qa = d["anchors"].astype(np.int32)
            if len(qh) == 0:
                continue
            n_ref_files += 1
            pos = np.searchsorted(uniq, qh)
            ok = pos < len(uniq)
            if ok.any():
                ok_idx = np.where(ok)[0]
                ok[ok_idx] = uniq[pos[ok_idx]] == qh[ok_idx]
            per_ref: Dict[int, Dict[int, int]] = {}
            for hi, qf in zip(pos[ok], qa[ok]):
                s, e = int(first[hi]), int(last[hi])
                rr = all_r[s:e]; aa = all_a[s:e]
                for r, a in zip(rr, aa):
                    rr_i = int(r); off = int(qf) - int(a)
                    dr = per_ref.get(rr_i)
                    if dr is None:
                        dr = {}; per_ref[rr_i] = dr
                    dr[off] = dr.get(off, 0) + 1
            for ri, offs in per_ref.items():
                if not offs:
                    continue
                best_off, pk = max(offs.items(), key=lambda kv: kv[1])
                sc = 0
                for off, c in offs.items():
                    if abs(off - best_off) > 2 and c > sc:
                        sc = c
                tot = sum(offs.values())
                peak[qi, ri] = min(pk, 32767)
                second[qi, ri] = min(sc, 32767)
                total[qi, ri] = tot
                ratio[qi, ri] = pk / (sc + 1.0)
            if (qi + 1) % 100 == 0 or qi + 1 == Qn:
                print(f"  fp stats {qi+1}/{Qn} elapsed={time.time()-t0:.1f}s", flush=True)
        np.savez_compressed(self.fp_stats_path, peak=peak, second=second, total=total, ratio=ratio)
        print(f"fp stats saved in {time.time()-t0:.1f}s", flush=True)

    # ---------------- keyword candidates ----------------
    def candidate_for_query(self, qi: int, rho: float, theta: float) -> np.ndarray:
        max_df = max(1, int(round(rho * self.R)))
        keys = [k for k in self.q_keys[qi] if 0 < self.df.get(k, 0) <= max_df]
        if not keys:
            return np.zeros((0,), dtype=np.int32)
        cnt = defaultdict(int)
        for k in keys:
            for r in self.postings[k]:
                cnt[r] += 1
        need = theta * len(keys) - 1e-9
        cand = sorted(r for r, c in cnt.items() if c >= need)
        return np.asarray(cand, dtype=np.int32)

    def build_candidates(self, q_indices: Sequence[int], rho: float, theta: float) -> List[np.ndarray]:
        return [self.candidate_for_query(int(qi), rho, theta) for qi in q_indices]

    def calibrate_keywords(self, val_idx: Sequence[int]) -> Dict[str, Any]:
        print("calibrating keyword filter on validation...", flush=True)
        rows = []
        for rho in RHO_GRID:
            for theta in THETA_GRID:
                cands = self.build_candidates(val_idx, rho, theta)
                rec = []
                nums = []
                empty = 0
                for qi, c in zip(val_idx, cands):
                    tr = int(self.true_ref[qi])
                    rec.append(1.0 if tr in set(c.tolist()) else 0.0)
                    nums.append(len(c))
                    if len(c) == 0:
                        empty += 1
                rows.append({"rho": rho, "theta": theta, "cand_recall": float(np.mean(rec)),
                             "avg_cand": float(np.mean(nums)), "median_cand": float(np.median(nums)),
                             "max_cand": int(np.max(nums)) if nums else 0,
                             "empty_rate": empty / len(val_idx)})
        feasible = [x for x in rows if x["cand_recall"] >= 0.99]
        if feasible:
            best = min(feasible, key=lambda x: (x["avg_cand"], -x["cand_recall"], x["rho"], x["theta"]))
        else:
            best = max(rows, key=lambda x: (x["cand_recall"], -x["avg_cand"]))
        write_csv(RESULT_DIR / "calibration_keyword_grid.csv", rows)
        print("keyword grid selected:", best, flush=True)
        return best

    # ---------------- score preparation / evaluation ----------------
    def prepare_items(self, q_indices: Sequence[int], cand_lists: Sequence[np.ndarray], min_hits: int) -> List[Dict[str, Any]]:
        items = []
        for qi, cand in zip(q_indices, cand_lists):
            qi = int(qi); cand = np.asarray(cand, dtype=np.int32)
            rec: Dict[str, Any] = {"qi": qi, "cand": cand, "true_ref": int(self.true_ref[qi]),
                                   "has_aud": False, "empty": len(cand) == 0}
            if len(cand) > 0:
                sl = self.vis_lex[qi, cand]; sd = self.vis_dense[qi, cand]
                # min-max over the candidate list; degenerate constant lists map to 0
                rec["z_lex"] = minmax_zero(sl); rec["z_dense"] = minmax_zero(sd)
                rec["s_vis"] = 0.5 * rec["z_lex"] + 0.5 * rec["z_dense"]
                al = self.aud_lex[qi, cand]; ad = self.aud_dense[qi, cand]
                if bool(self.has_speech_q[qi]) and (float(al.max()) > 1e-12 or float(ad.max()) > 1e-12):
                    rec["z_alex"] = minmax_zero(al); rec["z_adense"] = minmax_zero(ad)
                    rec["s_aud"] = 0.5 * rec["z_alex"] + 0.5 * rec["z_adense"]
                    rec["has_aud"] = True
                else:
                    rec["s_aud"] = np.zeros(len(cand), dtype=np.float64)
                rec["hit"] = ((self.fp_peak[qi, cand] >= int(min_hits)) &
                              (self.fp_ratio[qi, cand] > FP_RATIO_THRESHOLD)).astype(bool)
            items.append(rec)
        return items

    @staticmethod
    def score_arrays(rec: Dict[str, Any], alpha: float, delta: float, use_audio: bool,
                     use_fp: bool, symmetric: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        s_vis = rec["s_vis"]
        if use_audio and rec.get("has_aud", False):
            sav = (1.0 - alpha) * s_vis + alpha * rec["s_aud"]
        else:
            sav = s_vis
        if use_fp:
            hit = rec["hit"].astype(np.float64)
            if symmetric:
                sf = np.where(rec["hit"], sav * (1.0 + delta), sav * (1.0 - delta))
            else:
                sf = sav * (1.0 + delta * hit)
        else:
            sf = sav
        return sav, sf

    def eval_items(self, items: Sequence[Dict[str, Any]], alpha: float, delta: float,
                   use_audio: bool = True, use_fp: bool = True, symmetric: bool = False,
                   collect: bool = False) -> Dict[str, Any]:
        ranks = []
        cand_counts = []
        recalls = []
        empty = 0
        details = [] if collect else None
        for rec in items:
            cand = rec["cand"]
            tr = rec["true_ref"]
            cand_counts.append(len(cand))
            if len(cand) == 0:
                empty += 1; ranks.append(self.R); recalls.append(0.0)
                if collect:
                    details.append({"qi": rec["qi"], "rank": self.R, "ap": 0.0, "cand": cand,
                                    "sav": np.zeros(0), "sf": np.zeros(0), "top1_pos": -1, "true_pos": -1})
                continue
            sav, sf = self.score_arrays(rec, alpha, delta, use_audio, use_fp, symmetric)
            # deterministic tie break by ref index
            order = np.lexsort((cand, -sf))
            sorted_refs = cand[order]
            pos = np.where(sorted_refs == tr)[0]
            if len(pos):
                rank = int(pos[0]) + 1; recalls.append(1.0)
            else:
                rank = self.R; recalls.append(0.0)
            ranks.append(rank)
            if collect:
                details.append({"qi": rec["qi"], "rank": rank, "ap": 1.0 / rank, "cand": cand,
                                "sav": sav, "sf": sf, "s_vis": rec["s_vis"], "hit": rec["hit"],
                                "order": order, "top1_pos": int(order[0]),
                                "true_pos": int(pos[0]) if len(pos) else -1})
        ranks = np.asarray(ranks, dtype=np.float64)
        out = {
            "n": len(items),
            "mAP": float(np.mean(1.0 / ranks)) if len(ranks) else 0.0,
            "MRR": float(np.mean(1.0 / ranks)) if len(ranks) else 0.0,
            "Top1": float(np.mean(ranks <= 1)) if len(ranks) else 0.0,
            "Top3": float(np.mean(ranks <= 3)) if len(ranks) else 0.0,
            "Top10": float(np.mean(ranks <= 10)) if len(ranks) else 0.0,
            "cand_recall": float(np.mean(recalls)) if recalls else 0.0,
            "avg_cand": float(np.mean(cand_counts)) if cand_counts else 0.0,
            "median_cand": float(np.median(cand_counts)) if cand_counts else 0.0,
            "empty_rate": empty / len(items) if items else 0.0,
        }
        if collect:
            out["details"] = details
        return out

    def collect_pair_scores(self, items, alpha, delta, use_audio=True, use_fp=True, symmetric=False):
        pos, neg = [], []
        for rec in items:
            cand = rec["cand"]; tr = rec["true_ref"]
            if len(cand) == 0:
                pos.append(0.0)
                neg.extend([0.0] * (self.R - 1))
                continue
            sav, sf = self.score_arrays(rec, alpha, delta, use_audio, use_fp, symmetric)
            posmap = {int(c): float(s) for c, s in zip(cand, sf)}
            pos.append(posmap.get(tr, 0.0))
            neg.extend(float(s) for c, s in zip(cand, sf) if int(c) != tr)
            neg.extend([0.0] * (self.R - 1 - sum(1 for c in cand if int(c) != tr)))
        return np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)

    def calibrate_min_hits(self, val_idx: Sequence[int]) -> Tuple[int, List[Dict[str, Any]]]:
        rows = []
        for mh in MIN_HITS_GRID:
            hit = (self.fp_peak >= mh) & (self.fp_ratio > FP_RATIO_THRESHOLD)
            pos_hit = 0; neg_hit = 0; pos_n = 0; neg_n = 0
            for qi in val_idx:
                tr = int(self.true_ref[qi])
                pos_n += 1
                if hit[qi, tr]:
                    pos_hit += 1
                neg_n += self.R - 1
                neg_hit += int(hit[qi].sum()) - (1 if hit[qi, tr] else 0)
            tpr = pos_hit / max(pos_n, 1); fpr = neg_hit / max(neg_n, 1)
            f1 = 2 * tpr * (1 - fpr) / max(tpr + (1 - fpr), 1e-12) if tpr > 0 else 0.0
            rows.append({"min_hits": mh, "hit_tpr_val": tpr, "hit_fpr_val": fpr, "hit_f1_val": f1,
                         "pos_hits": pos_hit, "pos_n": pos_n, "neg_hits": neg_hit, "neg_n": neg_n})
        best = max(rows, key=lambda x: (x["hit_f1_val"], x["hit_tpr_val"], -x["hit_fpr_val"], -x["min_hits"]))
        write_csv(RESULT_DIR / "calibration_min_hits_grid.csv", rows)
        print("min_hits grid selected:", best, flush=True)
        return int(best["min_hits"]), rows

    def calibrate_alpha_delta(self, items_val, use_audio=True, use_fp=True, symmetric=False):
        best = None
        grid_rows = []
        alphas = ALPHA_GRID if use_audio else [0.0]
        deltas = DELTA_GRID if use_fp else [0.0]
        for a in alphas:
            for d in deltas:
                m = self.eval_items(items_val, a, d, use_audio=use_audio, use_fp=use_fp, symmetric=symmetric)
                row = {"alpha": a, "delta": d, "val_mAP": m["mAP"], "val_Top1": m["Top1"]}
                grid_rows.append(row)
                key = (round(m["mAP"], 8), round(m["Top1"], 8), -d, -a)
                if best is None or key > best[0]:
                    best = (key, a, d, m)
        return best[1], best[2], best[3], grid_rows

    # ---------------- efficiency / storage ----------------
    def benchmark_retrieval(self, q_indices: Sequence[int], rho: float, theta: float,
                            min_hits: int, alpha: float, delta: float, repeats: int = 7) -> List[Dict[str, Any]]:
        """Per-query online retrieval timing (features already extracted).

        Stage 1 = keyword candidate generation; Stage 2 = candidate score fusion,
        fingerprint hit lookup and ranking.  Query preprocessing (captioning / ASR)
        is reported separately because it happens before retrieval.
        """
        import time
        out = []
        for name, use_filter in [("keyword_filter", True), ("no_filter_full_rerank", False)]:
            s1, s2, tot, ncand = [], [], [], []
            for qi in q_indices:
                qi = int(qi)
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    if use_filter:
                        cand = self.candidate_for_query(qi, rho, theta)
                    else:
                        cand = np.arange(self.R, dtype=np.int32)
                    t1 = time.perf_counter()
                    rec = self.prepare_items([qi], [cand], min_hits)[0]
                    if len(cand) > 0:
                        _sav, sf = self.score_arrays(rec, alpha, delta, True, True, False)
                        np.lexsort((cand, -sf))
                    t2 = time.perf_counter()
                    s1.append((t1 - t0) * 1000.0)
                    s2.append((t2 - t1) * 1000.0)
                    tot.append((t2 - t0) * 1000.0)
                    ncand.append(len(cand))
            out.append({
                "config": name, "repeats": repeats, "n_queries": len(q_indices),
                "stage1_ms_median": round(float(np.median(s1)), 4),
                "stage1_ms_mean": round(float(np.mean(s1)), 4),
                "stage1_ms_p95": round(float(np.percentile(s1, 95)), 4),
                "stage2_ms_median": round(float(np.median(s2)), 4),
                "stage2_ms_mean": round(float(np.mean(s2)), 4),
                "stage2_ms_p95": round(float(np.percentile(s2, 95)), 4),
                "total_ms_median": round(float(np.median(tot)), 4),
                "total_ms_mean": round(float(np.mean(tot)), 4),
                "total_ms_p95": round(float(np.percentile(tot, 95)), 4),
                "avg_candidates": round(float(np.mean(ncand)), 3),
                "median_candidates": round(float(np.median(ncand)), 3),
            })
        write_csv(RESULT_DIR / "efficiency_retrieval.csv", out)
        return out

    def query_preprocessing_stats(self) -> Dict[str, Any]:
        cap_elapsed, asr_elapsed, fp_exists = [], [], 0
        cap_by_vid = {}
        asr_by_vid = {}
        for q in self.queries:
            vid = q["video_id"]
            cp = CAPTION_DIR / f"{vid}.json"
            ap = ASR_DIR / f"{vid}.json"
            if cp.exists():
                d = read_json(cp)
                if d.get("elapsed") is not None:
                    cap_elapsed.append(float(d["elapsed"]))
            if ap.exists():
                d = read_json(ap)
                if d.get("elapsed_extract_asr") is not None:
                    asr_elapsed.append(float(d["elapsed_extract_asr"]))
            if (FP_DIR / f"{vid}.npz").exists():
                fp_exists += 1
        def stat(x):
            if not x:
                return {"n": 0, "mean_sec": None, "median_sec": None, "p95_sec": None}
            return {"n": len(x), "mean_sec": round(float(np.mean(x)), 3),
                    "median_sec": round(float(np.median(x)), 3),
                    "p95_sec": round(float(np.percentile(x, 95)), 3)}
        res = {"caption_frame_extract_and_qwen": stat(cap_elapsed),
               "audio_extract_vad_asr": stat(asr_elapsed),
               "queries_with_fingerprint": fp_exists, "n_test_queries": len(self.queries),
               "note": "Elapsed times are measured per video during offline query processing on the configured GPU; retrieval latency is reported separately in efficiency_retrieval.csv."}
        write_json(RESULT_DIR / "efficiency_query_preprocessing.json", res)
        return res

    def storage_stats(self) -> Dict[str, Any]:
        entries = [(r, "ref") for r in self.refs] + [(q, "query") for q in self.queries]
        rows = []
        for r, role in entries:
            vid = r["video_id"]
            sp = CACHE_DIR / "shots" / f"{vid}.json"
            cp = CAPTION_DIR / f"{vid}.json"
            ap = ASR_DIR / f"{vid}.json"
            fpp = FP_DIR / f"{vid}.npz"
            n_shots = 0
            shot_bytes = 0
            cap_compact = 0
            asr_compact = 0
            if sp.exists():
                sd = read_json(sp)
                n_shots = len(sd.get("shots", []))
                shot_bytes = len(json.dumps([[s["shot_id"], s["start_frame"], s["end_frame"]] for s in sd["shots"]],
                                            separators=(",", ":")).encode("utf-8"))
            if cp.exists():
                cd = read_json(cp)
                comp = []
                for s in cd.get("shots", []):
                    fl = s.get("fields", {})
                    comp.append({"s": s.get("shot_id"), "f": {k: v for k, v in fl.items() if k != "keywords"},
                                 "kw": fl.get("keywords", [])})
                cap_compact = len(json.dumps(comp, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if ap.exists():
                ad = read_json(ap)
                asr_compact = len(json.dumps([[s.get("shot_id"), s.get("text", "")] for s in ad.get("shots", [])],
                                             ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            fp_bytes = fpp.stat().st_size if fpp.exists() else 0
            dense_bytes = n_shots * 384 * 4  # float32 MiniLM shot vectors
            total = shot_bytes + cap_compact + asr_compact + fp_bytes + dense_bytes
            rows.append({"video_id": vid, "role": role, "variant_type": r["variant_type"],
                         "n_shots": n_shots, "shot_boundary_bytes": shot_bytes,
                         "caption_compact_bytes": cap_compact, "asr_compact_bytes": asr_compact,
                         "fingerprint_npz_bytes": fp_bytes, "dense_vis_bytes": dense_bytes,
                         "total_compact_bytes": total})
        write_csv(RESULT_DIR / "storage_per_video.csv", rows)
        out = {"per_video_definition": "shot boundaries + compact 7-field captions/keywords + aligned ASR shot text + fingerprint npz + float32 384-d visual shot vectors; keyword/BM25 posting overhead excluded",
               "by_role": {}}
        for label, pred in [("ref", lambda x: x["role"] == "ref"), ("query", lambda x: x["role"] == "query"),
                            ("all", lambda x: True)]:
            sub = [x for x in rows if pred(x)]
            tot = np.asarray([x["total_compact_bytes"] for x in sub], dtype=np.float64) / 1024.0
            out["by_role"][label] = {"n": len(sub), "avg_kb": round(float(tot.mean()), 2) if len(sub) else None,
                                     "median_kb": round(float(np.median(tot)), 2) if len(sub) else None,
                                     "total_gb": round(float(tot.sum() / 1024.0 / 1024.0), 4) if len(sub) else None}
        write_json(RESULT_DIR / "storage_stats.json", out)
        return out

    # ---------------- main run ----------------
    def run(self) -> None:
        t0 = time.time()
        kw = self.calibrate_keywords(self.val_idx)
        rho, theta = float(kw["rho"]), float(kw["theta"])
        min_hits, mh_rows = self.calibrate_min_hits(self.val_idx)
        cand_val = self.build_candidates(self.val_idx, rho, theta)
        cand_test = self.build_candidates(self.test_idx, rho, theta)
        items_val = self.prepare_items(self.val_idx, cand_val, min_hits)
        items_test = self.prepare_items(self.test_idx, cand_test, min_hits)
        α, δ, val_best, grid_ad = self.calibrate_alpha_delta(items_val, True, True, False)
        print(f"selected alpha={α}, delta={δ}, val mAP={val_best['mAP']:.4f}", flush=True)
        write_csv(RESULT_DIR / "calibration_alpha_delta_grid.csv", grid_ad)
        # V+S ablation weight, and symmetric-calibration ablation weight (each on validation only)
        a_vs, _, val_best_vs, grid_vs = self.calibrate_alpha_delta(items_val, True, False, False)
        write_csv(RESULT_DIR / "calibration_alpha_delta_grid_vs.csv", grid_vs)
        a_sym, d_sym, val_best_sym, grid_sym = self.calibrate_alpha_delta(items_val, True, True, True)
        write_csv(RESULT_DIR / "calibration_alpha_delta_grid_symmetric.csv", grid_sym)
        print(f"selected V+S alpha={a_vs}; symmetric alpha={a_sym}, delta={d_sym}", flush=True)

        # thresholds on validation (frozen)
        pos_val, neg_val = self.collect_pair_scores(items_val, α, δ, True, True, False)
        tau_high, rec_h, fpr_h = select_threshold(pos_val, neg_val, 0.01)
        tau_low, rec_l, fpr_l = select_threshold(pos_val, neg_val, 0.05)
        if tau_low > tau_high:
            tau_low = tau_high
        # text-only high threshold for hallucination flag (S_av, pre-fingerprint)
        pos_txt, neg_txt = self.collect_pair_scores(items_val, α, 0.0, True, False, False)
        tau_text_high, rec_th, fpr_th = select_threshold(pos_txt, neg_txt, 0.01)

        params = {
            "keyword_rho": rho, "keyword_theta": theta, "min_hits": min_hits,
            "fp_ratio_threshold": FP_RATIO_THRESHOLD,
            "alpha_audio": α, "delta_fp": δ,
            "alpha_vs": a_vs, "alpha_sym": a_sym, "delta_sym": d_sym,
            "tau_high": tau_high, "tau_low": tau_low, "tau_text_high": tau_text_high,
            "threshold_diagnostics": {
                "tau_high_val_recall": rec_h, "tau_high_val_fpr": fpr_h,
                "tau_low_val_recall": rec_l, "tau_low_val_fpr": fpr_l,
                "tau_text_high_val_recall": rec_th, "tau_text_high_val_fpr": fpr_th,
            },
            "split": {"val_sources": len(set(q["source_id"] for q in self.queries if q["split"] == "val")),
                      "test_sources": len(set(q["source_id"] for q in self.queries if q["split"] == "test")),
                      "val_queries": len(self.val_idx), "test_queries": len(self.test_idx)},
            "fixed": {"bm25_k1": 1.5, "bm25_b": 0.75, "distinct_field_weight": 2.0,
                      "dense_model": "all-MiniLM-L6-v2", "seq_len": 128,
                      "gap_penalty": 0.25, "vision_model": "Qwen2.5-VL-3B-Instruct-bf16"},
        }
        write_json(RESULT_DIR / "params.json", params)
        print("params:", json.dumps(params, ensure_ascii=False), flush=True)

        # ---------------- main test details ----------------
        test_res = self.eval_items(items_test, α, δ, True, True, False, collect=True)
        details = test_res["details"]
        # tier / flags per query
        per_q = []
        fp_count = 0; neg_count = 0
        tier_true = Counter(); pending_neg = 0
        top1_fp = 0; flagged_top1_pending = 0; flagged_top1_fp = 0; top1_pending = 0
        flagged_top1_correct = 0
        cand_pending_total = 0; cand_flagged_total = 0; cand_flagged_fp_total = 0
        cand_flagged_pending_total = 0; cand_total = 0
        for det in details:
            qi = det["qi"]; cand = det["cand"]; tr = int(self.true_ref[qi])
            qinfo = self.queries[qi]
            cc = len(cand)
            info = {
                "video_id": qinfo["video_id"], "source_id": qinfo["source_id"],
                "variant_type": qinfo["variant_type"], "family": qinfo["family"], "category": qinfo["category"],
                "split": qinfo["split"], "true_ref_index": tr, "n_candidates": cc,
                "rank": det["rank"], "ap": det["ap"], "top1_correct": int(det["rank"] == 1),
                "s_vis_true": "", "s_av_true": "", "s_final_true": "", "fp_hit_true": 0, "tier_true": "",
                "top1_ref_index": "", "top1_source_id": "", "top1_score": "", "top1_s_av": "",
                "top1_fp_hit": 0, "top1_tier": "", "hallucination_flag": 0,
                "n_pending_candidates": 0, "n_flagged_candidates": 0,
            }
            if cc == 0:
                tier_true["non_source"] += 1
                neg_count += self.R - 1
                per_q.append(info)
                continue
            sav, sf = det["sav"], det["sf"]
            order = det["order"]; sorted_refs = cand[order]
            # candidate-level tier / hallucination flags (all candidate references).
            # Paper 3.5.3 defines the hallucination flag by three conditions on a candidate
            # (high text similarity, no significant fingerprint hit, inconsistent distinctive
            # fields); it does not require the candidate to be in the pending tier.  The flag
            # never changes ranking or tier.
            c_tiers = np.where(sf >= tau_high, "same_source", np.where(sf >= tau_low, "pending", "non_source"))
            c_flag = (sav >= tau_text_high) & (~det["hit"]) & (self.vis_distinct[qi, cand] <= 0.0)
            cand_total += cc
            cand_pending_total += int((c_tiers == "pending").sum())
            cand_flagged_total += int(c_flag.sum())
            cand_flagged_fp_total += int((c_flag & (cand != tr)).sum())
            cand_flagged_pending_total += int((c_flag & (c_tiers == "pending")).sum())
            info["n_pending_candidates"] = int((c_tiers == "pending").sum())
            info["n_flagged_candidates"] = int(c_flag.sum())
            # map candidate ref -> position in cand
            cand_pos = {int(c): k for k, c in enumerate(cand)}
            if tr in cand_pos:
                k = cand_pos[tr]
                info["s_vis_true"] = f"{det['s_vis'][k]:.6f}"
                info["s_av_true"] = f"{sav[k]:.6f}"; info["s_final_true"] = f"{sf[k]:.6f}"
                info["fp_hit_true"] = int(bool(det["hit"][k]))
            ts = info["s_final_true"]
            ts_f = float(ts) if ts != "" else 0.0
            # tier of true source
            tier = "same_source" if ts_f >= tau_high else ("pending" if ts_f >= tau_low else "non_source")
            info["tier_true"] = tier; tier_true[tier] += 1
            # negatives FP / pending
            sf_true = sf[cand_pos[tr]] if tr in cand_pos else None
            fp_add = int((sf >= tau_high - 1e-15).sum()) - (1 if sf_true is not None and sf_true >= tau_high else 0)
            pend_add = int(((sf >= tau_low) & (sf < tau_high)).sum()) - (1 if sf_true is not None and tau_low <= sf_true < tau_high else 0)
            fp_count += fp_add; pending_neg += pend_add
            neg_count += self.R - 1
            # top1
            j = det["top1_pos"]; top_ref = int(sorted_refs[0])
            top_score = float(sf[j]); top_sav = float(sav[j]); top_hit = bool(self._hit_at(qi, top_ref, min_hits))
            top_tier = "same_source" if top_score >= tau_high else ("pending" if top_score >= tau_low else "non_source")
            distinct_ok = float(self.vis_distinct[qi, top_ref]) > 0.0
            flag = 1 if (top_sav >= tau_text_high and not top_hit and not distinct_ok) else 0
            info.update({
                "top1_ref_index": top_ref, "top1_source_id": self.refs[top_ref]["video_id"],
                "top1_score": f"{top_score:.6f}", "top1_s_av": f"{top_sav:.6f}",
                "top1_fp_hit": int(top_hit), "top1_tier": top_tier, "hallucination_flag": flag,
            })
            if flag:
                flagged_top1_pending += 1
                if top_ref == tr:
                    flagged_top1_correct += 1
            if top_tier == "pending":
                top1_pending += 1
            if top_ref != tr:
                top1_fp += 1
                if flag:
                    flagged_top1_fp += 1
            per_q.append(info)
        write_csv(RESULT_DIR / "main_per_query_test.csv", per_q)
        tier_stats = {
            "test_queries": len(test_res["details"]),
            "true_source_tiers": dict(tier_true),
            "same_source_recall_at_tau_high": tier_true["same_source"] / max(len(test_res["details"]), 1),
            "false_positive_rate_at_tau_high": fp_count / max(neg_count, 1),
            "negative_pending_rate": pending_neg / max(neg_count, 1),
            "top1_fp_count": top1_fp,
            "top1_pending_count": top1_pending,
            "top1_flagged_count": flagged_top1_pending,
            "top1_flagged_fp_count": flagged_top1_fp,
            "top1_flagged_correct_count": flagged_top1_correct,
            "top1_flagged_pending_count": flagged_top1_pending,
            "top1_flag_rate": flagged_top1_pending / max(len(test_res["details"]), 1),
            "top1_flag_precision_as_error": flagged_top1_fp / flagged_top1_pending if flagged_top1_pending else 0.0,
            "top1_fp_flag_coverage": flagged_top1_fp / top1_fp if top1_fp else 0.0,
            "top1_flag_rate_among_pending": flagged_top1_pending / top1_pending if top1_pending else 0.0,
            "top1_flagged_is_error_rate": flagged_top1_fp / flagged_top1_pending if flagged_top1_pending else 0.0,
            "candidate_total": cand_total,
            "candidate_pending_total": cand_pending_total,
            "candidate_flagged_total": cand_flagged_total,
            "candidate_flagged_pending_count": cand_flagged_pending_total,
            "flag_rate_among_candidates": cand_flagged_total / cand_total if cand_total else 0.0,
            "flag_rate_among_pending_candidates": cand_flagged_pending_total / cand_pending_total if cand_pending_total else 0.0,
            "candidate_flagged_non_source_count": cand_flagged_fp_total,
            "flag_precision_among_flagged_candidates": cand_flagged_fp_total / cand_flagged_total if cand_flagged_total else 0.0,
        }
        write_json(RESULT_DIR / "tier_stats.json", tier_stats)

        # ---------------- result tables ----------------
        def subset(items, dets, pred):
            idx = [k for k, d in enumerate(dets) if pred(self.queries[d["qi"]])]
            return [items[k] for k in idx]
        rows = []
        def add_row(scope, group, items_sub):
            m = self.eval_items(items_sub, α, δ, True, True, False)
            rows.append({"scope": scope, "group": group, "n_queries": m["n"], "mAP": round(m["mAP"], 6),
                         "MRR": round(m["MRR"], 6), "Top1": round(m["Top1"], 6), "Top3": round(m["Top3"], 6),
                         "Top10": round(m["Top10"], 6), "candidate_recall": round(m["cand_recall"], 6),
                         "avg_candidates": round(m["avg_cand"], 3), "empty_candidate_rate": round(m["empty_rate"], 6)})
        all_test = self.eval_items(items_test, α, δ, True, True, False)
        add_row("all", "ALL", items_test)
        STATIC_TYPES = ("h264_crf45", "bright_p30", "saturation_50", "contrast_150",
                        "blur_sigma5", "rotate_5", "watermark_pip")
        TEMPORAL_TYPES = ("speed_1_5x", "speed_0_75x", "trim_70pct")
        for vt in sorted(set(q["variant_type"] for q in self.queries)):
            add_row("all", vt, subset(items_test, details, lambda q, vt=vt: q["variant_type"] == vt))
        for fam in sorted(set(q["family"] for q in self.queries)):
            add_row("all", fam, subset(items_test, details, lambda q, fam=fam: q["family"] == fam))
        for cat in sorted(set(q["category"] for q in self.queries)):
            add_row("category", cat, subset(items_test, details, lambda q, cat=cat: q["category"] == cat))
        for sc, pred in [("original_633", lambda q: q["variant_type"] in STATIC_TYPES),
                         ("temporal_300", lambda q: q["variant_type"] in TEMPORAL_TYPES)]:
            sub = subset(items_test, details, pred)
            add_row(sc, "ALL", sub)
            for vt in sorted(set(q["variant_type"] for q in self.queries if pred(q))):
                add_row(sc, vt, [it for it in sub if self.queries[it["qi"]]["variant_type"] == vt])
        # paper-style broad groups
        paper_groups = [
            ("platform_encoding", ("h264_crf45",)),
            ("spatial_visual_all", ("bright_p30", "saturation_50", "contrast_150", "blur_sigma5", "rotate_5", "watermark_pip")),
            ("photometric_quality", ("bright_p30", "saturation_50", "contrast_150", "blur_sigma5")),
            ("geometry_overlay", ("rotate_5", "watermark_pip")),
            ("temporal", TEMPORAL_TYPES),
        ]
        for gname, gtypes in paper_groups:
            add_row("paper_group", gname, subset(items_test, details, lambda q, gtypes=gtypes: q["variant_type"] in gtypes))
        write_csv(RESULT_DIR / "main_results.csv", rows)
        # bootstrap CI for overall + per type
        ci_rows = self._bootstrap_ci(items_test, details, α, δ)
        write_csv(RESULT_DIR / "main_results_bootstrap_ci.csv", ci_rows)

        # ---------------- ablations ----------------
        abl = []
        def add_abl(name, use_audio, use_fp, symmetric, a, d, items_eval=None):
            it = items_eval if items_eval is not None else items_test
            m = self.eval_items(it, a, d, use_audio, use_fp, symmetric)
            abl.append({"config": name, "alpha": a, "delta": d, "symmetric": int(symmetric),
                        "test_mAP": round(m["mAP"], 6), "test_Top1": round(m["Top1"], 6),
                        "test_Top3": round(m["Top3"], 6), "test_Top10": round(m["Top10"], 6),
                        "test_candidate_recall": round(m["cand_recall"], 6),
                        "test_avg_candidates": round(m["avg_cand"], 3), "test_n": m["n"]})
        add_abl("V (visual text only)", False, False, False, 0.0, 0.0)
        add_abl("V+S (visual + speech text)", True, False, False, a_vs, 0.0)
        add_abl("V+S+F one-way (full)", True, True, False, α, δ)
        add_abl("V+S+F symmetric", True, True, True, a_sym, d_sym)
        write_csv(RESULT_DIR / "ablation_evidence.csv", abl)

        # progressive filter vs no-filter on test
        cand_full = [np.arange(self.R, dtype=np.int32) for _ in self.test_idx]
        items_full = self.prepare_items(self.test_idx, cand_full, min_hits)
        rows_prog = []
        for name, it in [("keyword_filter (proposed)", items_test), ("no_filter_full_rerank", items_full)]:
            m = self.eval_items(it, α, δ, True, True, False)
            rows_prog.append({"config": name, "test_mAP": round(m["mAP"], 6), "test_Top1": round(m["Top1"], 6),
                              "test_Top3": round(m["Top3"], 6), "test_Top10": round(m["Top10"], 6),
                              "test_avg_candidates": round(m["avg_cand"], 3),
                              "test_median_candidates": round(m["median_cand"], 3),
                              "test_candidate_recall": round(m["cand_recall"], 6)})
        write_csv(RESULT_DIR / "ablation_progressive.csv", rows_prog)

        # efficiency / storage / preprocessing stats
        eff = self.benchmark_retrieval(self.test_idx, rho, theta, min_hits, α, δ)
        prep = self.query_preprocessing_stats()
        storage = self.storage_stats()

        # delta sensitivity curve (validation and test, one-way, alpha fixed)
        sens = []
        for d in DELTA_GRID:
            mv = self.eval_items(items_val, α, d, True, True, False)
            mt = self.eval_items(items_test, α, d, True, True, False)
            sens.append({"delta": d, "val_mAP": round(mv["mAP"], 6), "val_Top1": round(mv["Top1"], 6),
                         "test_mAP": round(mt["mAP"], 6), "test_Top1": round(mt["Top1"], 6)})
        write_csv(RESULT_DIR / "sensitivity_delta.csv", sens)

        # field-weight sensitivity: default 2.0 plus variants 1.0 / 3.0 if available
        if self.vis_lex_variants:
            wconfigs = [("2.0 (default)", self.vis_lex)]
            for name, mat in sorted(self.vis_lex_variants.items()):
                val = name.replace("vis_lex_w", "")
                wconfigs.append((val, mat))
            wconfigs.sort(key=lambda x: float(x[0].split()[0]))
            wrows = []
            old = self.vis_lex
            for wlabel, mat in wconfigs:
                self.vis_lex = mat
                items_w = self.prepare_items(self.val_idx, cand_val, min_hits)
                a_w, d_w, mv, _ = self.calibrate_alpha_delta(items_w, True, True, False)
                items_wt = self.prepare_items(self.test_idx, cand_test, min_hits)
                mt = self.eval_items(items_wt, a_w, d_w, True, True, False)
                wrows.append({"distinct_weight": wlabel, "alpha": a_w, "delta": d_w,
                              "val_mAP": round(mv["mAP"], 6), "test_mAP": round(mt["mAP"], 6),
                              "test_Top1": round(mt["Top1"], 6), "test_Top3": round(mt["Top3"], 6),
                              "test_Top10": round(mt["Top10"], 6)})
            self.vis_lex = old
            write_csv(RESULT_DIR / "sensitivity_field_weight.csv", wrows)

        # VAD on/off stats if available
        vad_stats = self._vad_stats()
        # temporal / fingerprint diagnostics on the test split
        fp_diag = self._fp_diagnostics(min_hits)

        # summary JSON
        val_overall = self.eval_items(items_val, α, δ, True, True, False)
        summary = {"params": params, "tier_stats": tier_stats, "main_results": rows,
                   "val_overall": {k: val_overall[k] for k in ("n", "mAP", "Top1", "Top3", "Top10", "cand_recall", "avg_cand")},
                   "efficiency_retrieval": eff, "preprocessing": prep,
                   "storage": storage, "vad_stats": vad_stats, "fp_diagnostics": fp_diag,
                   "elapsed_eval_sec": round(time.time() - t0, 1)}
        write_json(RESULT_DIR / "summary.json", summary)
        print("evaluation done in", round(time.time() - t0, 1), "s", flush=True)
        print("overall test:", {k: round(all_test[k], 4) for k in ("mAP", "Top1", "Top3", "Top10", "cand_recall", "avg_cand")}, flush=True)
        print("tier stats:", json.dumps(tier_stats, ensure_ascii=False), flush=True)

    def _hit_at(self, qi: int, ri: int, min_hits: int) -> bool:
        return bool(self.fp_peak[qi, ri] >= min_hits and self.fp_ratio[qi, ri] > FP_RATIO_THRESHOLD)

    def _fp_diagnostics(self, min_hits: int) -> List[Dict[str, Any]]:
        """Fingerprint hit diagnostics on test true pairs, overall and by variant type."""
        STATIC = ("h264_crf45", "bright_p30", "saturation_50", "contrast_150",
                  "blur_sigma5", "rotate_5", "watermark_pip")
        TEMPORAL = ("speed_1_5x", "speed_0_75x", "trim_70pct")
        ti = self.test_idx
        def summarize(name, idx):
            if len(idx) == 0:
                return None
            refs = self.true_ref[idx]
            peaks = self.fp_peak[idx, refs].astype(np.float64)
            ratios = self.fp_ratio[idx, refs].astype(np.float64)
            hits = (peaks >= min_hits) & (ratios > FP_RATIO_THRESHOLD)
            return {"group": name, "n_queries": int(len(idx)), "fp_hit_rate_true_pair": round(float(hits.mean()), 6),
                    "peak_median": round(float(np.median(peaks)), 3),
                    "peak_ge_min_hits_rate": round(float((peaks >= min_hits).mean()), 6),
                    "ratio_gt3_rate": round(float((ratios > FP_RATIO_THRESHOLD).mean()), 6)}
        rows = []
        for name, idx in [("ALL", ti)]:
            r = summarize(name, idx)
            if r: rows.append(r)
        for vt in sorted(set(self.queries[i]["variant_type"] for i in ti)):
            idx = np.asarray([i for i in ti if self.queries[i]["variant_type"] == vt], dtype=int)
            r = summarize(vt, idx)
            if r: rows.append(r)
        for name, pred in [("original_633", lambda q: q["variant_type"] in STATIC),
                           ("temporal_300", lambda q: q["variant_type"] in TEMPORAL)]:
            idx = np.asarray([i for i in ti if pred(self.queries[i])], dtype=int)
            r = summarize(name, idx)
            if r: rows.append(r)
        write_csv(RESULT_DIR / "temporal_fingerprint_diagnostics.csv", rows)
        return rows

    def _bootstrap_ci(self, items, details, alpha, delta, n_boot: int = 1000) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(SEED)
        out = []
        STATIC = ("h264_crf45", "bright_p30", "saturation_50", "contrast_150",
                  "blur_sigma5", "rotate_5", "watermark_pip")
        TEMPORAL = ("speed_1_5x", "speed_0_75x", "trim_70pct")
        def groups():
            yield "ALL", [d for d in details]
            vts = sorted(set(self.queries[d["qi"]]["variant_type"] for d in details))
            for vt in vts:
                yield vt, [d for d in details if self.queries[d["qi"]]["variant_type"] == vt]
            extra = [
                ("original_633", lambda q: q["variant_type"] in STATIC),
                ("temporal_300", lambda q: q["variant_type"] in TEMPORAL),
                ("platform_encoding", lambda q: q["variant_type"] == "h264_crf45"),
                ("spatial_visual_all", lambda q: q["variant_type"] in STATIC and q["variant_type"] != "h264_crf45"),
                ("temporal", lambda q: q["variant_type"] in TEMPORAL),
            ]
            for name, pred in extra:
                yield name, [d for d in details if pred(self.queries[d["qi"]])]
        for name, ds in groups():
            if len(ds) == 0:
                continue
            ranks = np.asarray([d["rank"] for d in ds], dtype=np.float64)
            n = len(ranks)
            boot_map, boot_t1 = [], []
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)
                r = ranks[idx]
                boot_map.append(np.mean(1.0 / r)); boot_t1.append(np.mean(r <= 1))
            out.append({"group": name, "n_queries": n, "mAP": round(float(np.mean(1.0 / ranks)), 6),
                        "mAP_ci_low": round(float(np.percentile(boot_map, 2.5)), 6),
                        "mAP_ci_high": round(float(np.percentile(boot_map, 97.5)), 6),
                        "Top1": round(float(np.mean(ranks <= 1)), 6),
                        "Top1_ci_low": round(float(np.percentile(boot_t1, 2.5)), 6),
                        "Top1_ci_high": round(float(np.percentile(boot_t1, 97.5)), 6)})
        return out

    def _vad_stats(self) -> Dict[str, Any]:
        """VAD on/off statistics and silence hallucination rate.

        A video is treated as having no speech when it has an audio track but Silero VAD
        returns no speech segment.  For those videos we run ASR without VAD (stored in
        cache/asr_no_vad) and measure the fraction whose recognition output is non-empty.
        """
        mp = DATA_DIR / "canonical_manifest.csv"
        if not mp.exists():
            write_json(RESULT_DIR / "vad_stats.json", {"available": False, "reason": "canonical_manifest.csv missing"})
            return {"available": False}
        manifest_all = {r["video_id"]: r for r in read_csv_dicts(mp)}
        entries = [(r, "ref") for r in self.refs] + [(q, "query") for q in self.queries]
        rows = []
        novad_windows = set()
        for meta, role in entries:
            vid = meta["video_id"]
            r = manifest_all.get(vid, {"has_audio": "1", "variant_type": meta.get("variant_type", ""), "split": meta.get("split", "")})
            p1 = ASR_DIR / f"{vid}.json"; p2 = ASR_NOVAD_DIR / f"{vid}.json"
            t1 = ""; t2 = ""; vad_segments = []
            if p1.exists():
                d = read_json(p1)
                t1 = d.get("full_text", "") or ""
                vad_segments = d.get("vad_segments", []) or []
            if p2.exists():
                d2 = read_json(p2)
                t2 = d2.get("full_text", "") or ""
                if d2.get("window_seconds") is not None:
                    novad_windows.add(float(d2["window_seconds"]))
            has_audio = str(r["has_audio"]) == "1"
            rows.append({
                "video_id": vid, "role": role, "has_audio": int(has_audio),
                "vad_speech_segments": len(vad_segments),
                "has_speech_vad": bool(t1.strip()),
                "vad_no_speech_audio": bool(has_audio and len(vad_segments) == 0),
                "has_text_no_vad": bool(t2.strip()),
                "novad_exists": p2.exists(),
                "len_vad": len(t1), "len_no_vad": len(t2),
                "variant_type": r["variant_type"], "split": r.get("split", ""),
                "vad_text": t1[:300], "novad_text": t2[:300],
            })
        write_csv(RESULT_DIR / "vad_per_video.csv", rows)
        noaudio = [x for x in rows if x["has_audio"] == 0]
        audio_pos = [x for x in rows if x["has_audio"] == 1]
        silent = [x for x in audio_pos if x["vad_no_speech_audio"]]
        silent_run = [x for x in silent if x["novad_exists"]]
        silent_nonempty = [x for x in silent_run if x["has_text_no_vad"]]
        stats = {
            "available": True,
            "definition": "silent audio-present video = has audio track and Silero VAD returns zero speech segments",
            "novad_input_window_seconds": sorted(novad_windows) if novad_windows else None,
            "audio_present_videos": len(audio_pos),
            "audio_present_with_vad_speech": sum(1 for x in audio_pos if x["vad_speech_segments"] > 0),
            "audio_present_vad_no_speech": len(silent),
            "silent_audio_novad_run": len(silent_run),
            "silent_audio_novad_nonempty": len(silent_nonempty),
            "silent_hallucination_rate_no_vad": (len(silent_nonempty) / len(silent_run)) if silent_run else None,
            "no_audio_videos": len(noaudio),
            "no_audio_vad_nonempty": sum(1 for x in noaudio if x["has_speech_vad"]),
            "no_audio_no_vad_nonempty": sum(1 for x in noaudio if x["has_text_no_vad"] and x["novad_exists"]),
            "all_videos_vad_nonempty": sum(1 for x in rows if x["has_speech_vad"]),
            "all_videos_no_vad_nonempty": sum(1 for x in rows if x["has_text_no_vad"]),
        }
        write_json(RESULT_DIR / "vad_stats.json", stats)
        print("vad stats:", stats, flush=True)
        return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-fp", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    ev = MTDEvaluator(force_fp=args.force_fp)
    ev.run()


if __name__ == "__main__":
    main()
