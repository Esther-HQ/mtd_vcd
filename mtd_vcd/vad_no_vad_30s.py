"""VAD-off silence-hallucination ablation on a fixed 30 s window (single GPU).

For every audio-present video where Silero VAD found no speech segment, transcribe
the FIRST 30 seconds with the same faster-whisper large-v3 model/beam=5 but WITHOUT
VAD filtering, and record whether the recognition output is non-empty.

Why 30 s: full-track no-VAD decoding on music-only material can enter repetition
loops and take minutes per video; the fixed window bounds the ablation while still
measuring the paper's 'non-empty output on silent/no-speech videos' rate.
Outputs go to cache/asr_no_vad/{video_id}.json (same schema as audio.py --no-vad).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from .common import (
    CACHE_DIR, DATA_DIR, FFMPEG_BIN, ensure_dirs, read_csv_dicts, read_json,
    resolve_media_path, run_cmd, set_seed, SEED, write_json,
)
from .audio import SR, WhisperRunner, read_wav_float, align_words_to_shots

OUT_DIR = CACHE_DIR / "asr_no_vad"
TMP_DIR = CACHE_DIR / "tmp_audio"
WINDOW_SEC = 30.0


def extract_wav_window(rel_path: str, out_wav: Path, seconds: float = WINDOW_SEC) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    src = resolve_media_path(rel_path).resolve()
    cmd = [FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vn", "-t", f"{seconds:.3f}", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav)]
    run_cmd(cmd, timeout=120)


def main() -> None:
    ensure_dirs()
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    targets = []
    for r in rows:
        if str(r.get("has_audio", "0")) != "1":
            continue
        p = CACHE_DIR / "asr" / f"{r['video_id']}.json"
        if not p.exists():
            continue
        d = read_json(p)
        if len(d.get("vad_segments", []) or []) == 0:
            targets.append(r)
    print(f"no-VAD 30s ablation targets: {len(targets)}", flush=True)
    runner = WhisperRunner("large-v3", "float16", "cuda")
    t0 = time.time()
    nonempty = 0
    for i, r in enumerate(targets, 1):
        vid = r["video_id"]
        out_path = OUT_DIR / f"{vid}.json"
        if out_path.exists():
            try:
                old = read_json(out_path)
                if old.get("window_seconds") == WINDOW_SEC:
                    nonempty += int(bool((old.get("full_text") or "").strip()))
                    continue
            except Exception:
                pass
        wav = TMP_DIR / f"{vid}_novad30.wav"
        ts = time.time()
        try:
            extract_wav_window(r["rel_path"], wav, WINDOW_SEC)
            x = read_wav_float(wav)
            x = x[: int(WINDOW_SEC * SR)]
            words = runner.transcribe_array(x) if len(x) >= int(0.1 * SR) else []
            shots_doc = read_json(CACHE_DIR / "shots" / f"{vid}.json")
            words2, shot_rows = align_words_to_shots(words, shots_doc["shots"])
            full = " ".join(w["w"] for w in words2).strip()
            write_json(out_path, {
                "video_id": vid, "has_audio": True, "no_vad": True, "vad_segments": [],
                "window_seconds": WINDOW_SEC, "speech_duration": None,
                "words": words2, "full_text": full, "shots": shot_rows,
                "n_words": len(words2), "elapsed_extract_asr": round(time.time() - ts, 2),
            })
            nonempty += int(bool(full))
        finally:
            if wav.exists():
                wav.unlink()
        if i % 10 == 0 or i == len(targets):
            print(f"[{i}/{len(targets)}] nonempty={nonempty} ({nonempty/max(i,1):.3f}) "
                  f"last={vid} t={time.time()-ts:.2f}s total={time.time()-t0:.1f}s", flush=True)
    print(f"done: {len(targets)} targets, nonempty={nonempty}, rate={nonempty/max(len(targets),1):.4f}, "
          f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
