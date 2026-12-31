"""After visual features (features.py --skip-audio) and full ASR exist, compute the
speech-text matrices and merge them into the existing video_scores.npz.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .common import DATA_DIR, CACHE_DIR, MODEL_DIR, SEED, ensure_dirs, read_csv_dicts, set_seed, write_json
from .features import FEAT_DIR, build_video_record, compute_audio_matrices


def main() -> None:
    ensure_dirs()
    set_seed(SEED)
    manifest = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    refs_rows = [r for r in manifest if r["role"] == "ref"]
    q_rows = [r for r in manifest if r["role"] == "query"]
    print(f"rebuilding video records refs={len(refs_rows)} queries={len(q_rows)}", flush=True)
    t0 = time.time()
    ref_vids = [build_video_record(r) for r in refs_rows]
    q_vids = [build_video_record(r) for r in q_rows]
    print(f"records built in {time.time()-t0:.1f}s", flush=True)

    # keep has_speech flags consistent with ASR
    vs_path = FEAT_DIR / "video_scores.npz"
    d = dict(np.load(vs_path))
    d["has_speech_q"] = np.asarray([v["has_speech"] for v in q_vids], dtype=np.uint8)
    d["has_speech_r"] = np.asarray([v["has_speech"] for v in ref_vids], dtype=np.uint8)

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print("computing audio text matrices...", flush=True)
    aud_lex, aud_dense, astats = compute_audio_matrices(ref_vids, q_vids, model_name)
    d["aud_lex"] = aud_lex.astype(np.float32)
    d["aud_dense"] = aud_dense.astype(np.float32)
    write_json(FEAT_DIR / "audio_feature_stats.json", astats)
    # save via temporary file
    tmp = vs_path.with_name("video_scores.tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, vs_path)
    print("merged audio matrices:", aud_lex.shape, aud_dense.shape, "in", round(time.time()-t0, 1), "s", flush=True)
    print("npz keys:", sorted(d.keys()), flush=True)


if __name__ == "__main__":
    main()
