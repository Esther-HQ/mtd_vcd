"""Stage 3: audio dual-channel preprocessing.

For every manifest video with an audio track:
  1. ffmpeg -> 16 kHz mono WAV (temp)
  2. Silero VAD (threshold=0.5, min_speech=250 ms, min_silence=100 ms)
  3. faster-whisper large-v3 (beam=5, word timestamps) on VAD speech segments only
  4. align words to shots (>50% overlap rule; else max-overlap shot)
  5. landmark fingerprint: 8 kHz, STFT 2048/512, top-5 peaks/frame, pairs within +64 frames
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from .common import (
    CACHE_DIR, DATA_DIR, FFMPEG_BIN, LOG_DIR, MODEL_DIR, ensure_dirs, ffprobe, now_str,
    read_csv_dicts, read_json, resolve_media_path, run_cmd, set_seed, write_json,
    append_jsonl, SEED,
)

ASR_DIR = CACHE_DIR / "asr"
ASR_NOVAD_DIR = CACHE_DIR / "asr_no_vad"
FP_DIR = CACHE_DIR / "fingerprint"
AUDIO_TMP = CACHE_DIR / "tmp_audio"
PROGRESS = LOG_DIR / "audio_progress.jsonl"
for _d in (ASR_DIR, ASR_NOVAD_DIR, FP_DIR, AUDIO_TMP):
    _d.mkdir(parents=True, exist_ok=True)

SR = 16000
FP_SR = 8000
NFFT = 2048
HOP = 512
PEAKS_PER_FRAME = 5
ANCHOR_EVERY = 3
TARGET_MIN_DT = 1
TARGET_MAX_DT = 64
FANOUT = 2
STFT_FRAMES_PER_SEC = FP_SR / HOP


def extract_wav(rel_path: str, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    src = resolve_media_path(rel_path).resolve()
    cmd = [FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav)]
    run_cmd(cmd, timeout=600)


def read_wav_float(path: Path) -> np.ndarray:
    from scipy.io import wavfile
    sr, x = wavfile.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    else:
        x = x.astype(np.float32)
    return x


# ---------------- fingerprint ----------------
def fingerprint_hashes(x16: np.ndarray) -> np.ndarray:
    """Return int64 array of packed (f1bucket, ratio_bucket, dt) hash codes (one per row)."""
    from scipy.signal import resample_poly, stft

    if len(x16) < NFFT:
        return np.zeros((0,), dtype=np.int64)
    x8 = resample_poly(x16, 1, 2).astype(np.float32)
    f, t, Z = stft(x8, fs=FP_SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP,
                   nfft=NFFT, boundary=None, padded=False)
    mag = np.abs(Z).astype(np.float32)
    n_freq, n_frames = mag.shape
    if n_frames == 0:
        return np.zeros((0,), dtype=np.int64)
    # local maxima along frequency (exclude DC/Nyquist edges), vectorized
    loc = (mag[1:-1, :] >= mag[:-2, :]) & (mag[1:-1, :] > mag[2:, :])
    # top PEAKS_PER_FRAME local maxima per frame
    peaks_by_frame: List[np.ndarray] = []
    peak_mag: List[np.ndarray] = []
    for j in range(n_frames):
        idx = np.where(loc[:, j])[0] + 1
        if len(idx) == 0:
            peaks_by_frame.append(np.zeros((0,), dtype=np.int32))
            peak_mag.append(np.zeros((0,), dtype=np.float32))
            continue
        vals = mag[idx, j]
        k = min(PEAKS_PER_FRAME, len(idx))
        sel = np.argpartition(-vals, k - 1)[:k]
        order = sel[np.argsort(-vals[sel])]
        peaks_by_frame.append(idx[order].astype(np.int32))
        peak_mag.append(vals[order].astype(np.float32))
    hashes: List[int] = []
    # Precompute pooled target candidates for each anchor frame? target window can be large; loop fine
    for j in range(0, n_frames, ANCHOR_EVERY):
        ap = peaks_by_frame[j]
        if len(ap) == 0:
            continue
        # collect target peaks in (j+1 .. j+64)
        t_end = min(n_frames, j + TARGET_MAX_DT + 1)
        cand_frames = []
        cand_freq = []
        cand_mag = []
        for jj in range(j + TARGET_MIN_DT, t_end):
            pp = peaks_by_frame[jj]
            if len(pp):
                cand_frames.extend([jj] * len(pp))
                cand_freq.extend(pp.tolist())
                cand_mag.extend(peak_mag[jj].tolist())
        if not cand_freq:
            continue
        cand_frames = np.asarray(cand_frames, dtype=np.int32)
        cand_freq = np.asarray(cand_freq, dtype=np.int32)
        cand_mag = np.asarray(cand_mag, dtype=np.float32)
        # top FANOUT target peaks by magnitude for this anchor frame (shared across anchor peaks)
        top_t = np.argsort(-cand_mag)[:FANOUT]
        tf = cand_freq[top_t]
        tt = cand_frames[top_t]
        for f1 in ap:
            for f2, jj in zip(tf, tt):
                if f2 <= f1:
                    continue
                ratio = float(f2) / float(f1)
                b1 = int(math.floor(16.0 * math.log2(max(float(f1), 4.0) / 4.0)))
                b1 = max(0, min(255, b1))
                br = int(round(16.0 * math.log2(max(ratio, 1.0))))
                br = max(0, min(63, br))
                dt = int(jj - j)
                if dt < 1 or dt > 127:
                    continue
                h = (b1 << 13) | (br << 7) | dt
                hashes.append(int(h))
    arr = np.unique(np.asarray(hashes, dtype=np.int64)) if hashes else np.zeros((0,), dtype=np.int64)
    return arr


def compute_fingerprint(wav_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return (unique hashes int64, anchor_frame int32 aligned to hash list).

    Duplicate hash occurrences are collapsed to one per video (earliest anchor frame);
    this keeps the inverted index compact while preserving the offset for a match.
    """
    x16 = read_wav_float(wav_path)
    if len(x16) < NFFT:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)
    # Recompute with anchor frames retained (mirrors fingerprint_hashes logic)
    from scipy.signal import resample_poly, stft

    x8 = resample_poly(x16, 1, 2).astype(np.float32)
    f, t, Z = stft(x8, fs=FP_SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP,
                   nfft=NFFT, boundary=None, padded=False)
    mag = np.abs(Z).astype(np.float32)
    n_freq, n_frames = mag.shape
    loc = (mag[1:-1, :] >= mag[:-2, :]) & (mag[1:-1, :] > mag[2:, :])
    peaks_by_frame: List[np.ndarray] = []
    peak_mag: List[np.ndarray] = []
    for j in range(n_frames):
        idx = np.where(loc[:, j])[0] + 1
        if len(idx) == 0:
            peaks_by_frame.append(np.zeros((0,), dtype=np.int32))
            peak_mag.append(np.zeros((0,), dtype=np.float32))
            continue
        vals = mag[idx, j]
        k = min(PEAKS_PER_FRAME, len(idx))
        sel = np.argpartition(-vals, k - 1)[:k]
        order = sel[np.argsort(-vals[sel])]
        peaks_by_frame.append(idx[order].astype(np.int32))
        peak_mag.append(vals[order].astype(np.float32))
    pairs: Dict[int, int] = {}
    for j in range(0, n_frames, ANCHOR_EVERY):
        ap = peaks_by_frame[j]
        if len(ap) == 0:
            continue
        t_end = min(n_frames, j + TARGET_MAX_DT + 1)
        cand_frames = []
        cand_freq = []
        cand_mag = []
        for jj in range(j + TARGET_MIN_DT, t_end):
            pp = peaks_by_frame[jj]
            if len(pp):
                cand_frames.extend([jj] * len(pp))
                cand_freq.extend(pp.tolist())
                cand_mag.extend(peak_mag[jj].tolist())
        if not cand_freq:
            continue
        cand_frames = np.asarray(cand_frames, dtype=np.int32)
        cand_freq = np.asarray(cand_freq, dtype=np.int32)
        cand_mag = np.asarray(cand_mag, dtype=np.float32)
        top_t = np.argsort(-cand_mag)[:FANOUT]
        tf = cand_freq[top_t]
        tt = cand_frames[top_t]
        for f1 in ap:
            for f2, jj in zip(tf, tt):
                if f2 <= f1:
                    continue
                ratio = float(f2) / float(f1)
                b1 = int(math.floor(16.0 * math.log2(max(float(f1), 4.0) / 4.0)))
                b1 = max(0, min(255, b1))
                br = int(round(16.0 * math.log2(max(ratio, 1.0))))
                br = max(0, min(63, br))
                dt = int(jj - j)
                if dt < 1 or dt > 127:
                    continue
                h = int((b1 << 13) | (br << 7) | dt)
                if h not in pairs:
                    pairs[h] = int(j)
    if not pairs:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)
    items = sorted(pairs.items())
    return np.asarray([h for h, _ in items], dtype=np.int64), np.asarray([fr for _, fr in items], dtype=np.int32)


# ---------------- VAD / ASR ----------------
class WhisperRunner:
    def __init__(self, model_name: str = "large-v3", compute_type: str = "float16", device: str = "cuda"):
        from faster_whisper import WhisperModel
        local = MODEL_DIR / "faster-whisper-large-v3"
        if (local / "model.bin").exists():
            model_name = str(local)
        print(f"loading faster-whisper {model_name} ({compute_type}, {device})...", flush=True)
        self.model = WhisperModel(
            model_name, device=device, compute_type=compute_type,
            download_root=str(MODEL_DIR / "whisper"), cpu_threads=4, num_workers=1,
        )
        print("whisper loaded", flush=True)

    def transcribe_array(self, audio: np.ndarray, language: str | None = None) -> List[Dict[str, Any]]:
        if audio is None or len(audio) < int(0.1 * SR):
            return []
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=5, word_timestamps=True,
            vad_filter=False, condition_on_previous_text=False,
            without_timestamps=False,
        )
        words = []
        for seg in segments:
            if not seg.words:
                continue
            for w in seg.words:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                words.append({"w": txt, "start": float(w.start), "end": float(w.end)})
        return words


def vad_segments(wav: np.ndarray, vad_model) -> List[List[float]]:
    import torch
    from silero_vad import get_speech_timestamps
    # process in chunks to avoid memory spikes on long videos
    ts = get_speech_timestamps(
        torch.from_numpy(wav.astype(np.float32)), vad_model, sampling_rate=SR,
        threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=100,
        return_seconds=True, speech_pad_ms=30,
    )
    out = []
    for s in ts:
        a, b = float(s["start"]), float(s["end"])
        if b > a:
            out.append([a, b])
    return out


def transcribe_with_vad(wav: np.ndarray, segs: List[List[float]], runner: WhisperRunner) -> List[Dict[str, Any]]:
    words: List[Dict[str, Any]] = []
    for a, b in segs:
        # split long VAD segments into <=25 s chunks
        cur = a
        while cur < b - 1e-3:
            end = min(b, cur + 25.0)
            if b - end < 1.0:
                end = b
            ia, ib = int(round(cur * SR)), int(round(end * SR))
            chunk = wav[max(0, ia):min(len(wav), ib)]
            ws = runner.transcribe_array(chunk)
            for w in ws:
                w2 = dict(w)
                w2["start"] = float(w["start"] + cur)
                w2["end"] = float(w["end"] + cur)
                words.append(w2)
            cur = end
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def transcribe_no_vad(wav: np.ndarray, runner: WhisperRunner) -> List[Dict[str, Any]]:
    words: List[Dict[str, Any]] = []
    dur = len(wav) / SR
    cur = 0.0
    while cur < dur - 1e-3:
        end = min(dur, cur + 25.0)
        if dur - end < 1.0:
            end = dur
        chunk = wav[int(round(cur * SR)):int(round(end * SR))]
        ws = runner.transcribe_array(chunk)
        for w in ws:
            w2 = dict(w)
            w2["start"] = float(w["start"] + cur)
            w2["end"] = float(w["end"] + cur)
            words.append(w2)
        cur = end
    return words


def align_words_to_shots(words: List[Dict[str, Any]], shots: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    shot_texts = [[] for _ in shots]
    out_words = []
    for w in words:
        a, b = float(w["start"]), float(w["end"])
        best_i = -1
        best_ov = 0.0
        for i, s in enumerate(shots):
            ov = max(0.0, min(b, s["end_time"]) - max(a, s["start_time"]))
            if ov > best_ov:
                best_ov = ov
                best_i = i
        w2 = dict(w)
        w2["shot_id"] = best_i
        out_words.append(w2)
        if best_i >= 0:
            shot_texts[best_i].append(w["w"])
    shot_rows = [{"shot_id": int(s["shot_id"]), "text": " ".join(shot_texts[i]).strip()} for i, s in enumerate(shots)]
    return out_words, shot_rows


def process_one(row: Dict[str, Any], runner, vad_model, no_vad: bool = False, do_asr: bool = True,
                do_fp: bool = True, force: bool = False) -> Dict[str, Any]:
    vid = row["video_id"]
    asr_dir = ASR_NOVAD_DIR if no_vad else ASR_DIR
    asr_path = asr_dir / f"{vid}.json"
    fp_path = FP_DIR / f"{vid}.npz"
    has_audio = str(row.get("has_audio", "0")) == "1"
    if not has_audio:
        if do_asr:
            write_json(asr_path, {"video_id": vid, "has_audio": False, "vad_segments": [], "words": [],
                                  "full_text": "", "shots": [{"shot_id": s["shot_id"], "text": ""}
                                                              for s in read_json(CACHE_DIR / "shots" / f"{vid}.json")["shots"]]})
        return {"video_id": vid, "ok": True, "cached": False, "no_audio": True, "elapsed": 0.0}
    need_asr = do_asr and (force or not asr_path.exists())
    need_fp = do_fp and (force or not fp_path.exists())
    if not need_asr and not need_fp:
        return {"video_id": vid, "ok": True, "cached": True, "elapsed": 0.0}
    t0 = time.time()
    wav_path = AUDIO_TMP / f"{vid}_{'novad' if no_vad else 'vad'}.wav"
    try:
        extract_wav(row["rel_path"], wav_path)
        wav = read_wav_float(wav_path)
        if need_asr:
            if runner is None:
                raise RuntimeError("ASR runner not loaded")
            segs = [] if no_vad else vad_segments(wav, vad_model)
            words = transcribe_no_vad(wav, runner) if no_vad else transcribe_with_vad(wav, segs, runner)
            shots_doc = read_json(CACHE_DIR / "shots" / f"{vid}.json")
            words2, shot_rows = align_words_to_shots(words, shots_doc["shots"])
            write_json(asr_path, {
                "video_id": vid, "has_audio": True, "no_vad": bool(no_vad),
                "vad_segments": segs,
                "speech_duration": round(sum(b - a for a, b in segs), 3) if not no_vad else None,
                "words": words2,
                "full_text": " ".join(w2["w"] for w2 in words2).strip(),
                "shots": shot_rows,
                "n_words": len(words2),
                "elapsed_extract_asr": round(time.time() - t0, 2),
            })
        if need_fp and not no_vad:
            hashes, anchors = compute_fingerprint(wav_path)
            np.savez_compressed(fp_path, hashes=hashes, anchors=anchors)
        return {"video_id": vid, "ok": True, "cached": False, "no_audio": False, "elapsed": round(time.time() - t0, 2)}
    except Exception as e:
        err = {"video_id": vid, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        append_jsonl(PROGRESS, {"time": now_str(), **err})
        return err
    finally:
        try:
            if wav_path.exists():
                wav_path.unlink()
        except Exception:
            pass
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--role", default="")
    ap.add_argument("--video-ids", default="")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--skip-fp", action="store_true")
    ap.add_argument("--no-vad", action="store_true", help="ASR without VAD (ablation), saved to cache/asr_no_vad")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--whisper-compute-type", default="float16")
    ap.add_argument("--whisper-device", default="cuda")
    args = ap.parse_args()
    ensure_dirs()
    set_seed(SEED)
    rows = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    if args.role and args.role != "all":
        rows = [r for r in rows if r["role"] == args.role]
    if args.video_ids:
        ids = set(x.strip() for x in args.video_ids.split(",") if x.strip())
        rows = [r for r in rows if r["video_id"] in ids]
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_index]
    if args.limit:
        rows = rows[: args.limit]
    print(f"audio preprocessing: {len(rows)} videos, shard={args.shard_index}/{args.num_shards}, "
          f"skip_asr={args.skip_asr}, skip_fp={args.skip_fp}, no_vad={args.no_vad}", flush=True)
    runner = None
    if not args.skip_asr:
        runner = WhisperRunner("large-v3", args.whisper_compute_type, args.whisper_device)
    vad_model = None
    if not args.no_vad and not args.skip_asr:
        from silero_vad import load_silero_vad
        print("loading silero vad...", flush=True)
        vad_model = load_silero_vad(onnx=True)
        print("silero vad loaded", flush=True)
    t0 = time.time()
    ok = 0
    fail = []
    for i, r in enumerate(rows, 1):
        res = process_one(r, runner, vad_model, no_vad=args.no_vad, do_asr=not args.skip_asr,
                          do_fp=not args.skip_fp, force=args.force)
        if res["ok"]:
            ok += 1
        else:
            fail.append(res)
        if i % 5 == 0 or i == len(rows) or not res["ok"]:
            print(f"[{i}/{len(rows)}] ok={ok} fail={len(fail)} last={res['video_id']} t={res.get('elapsed')}s total={time.time()-t0:.1f}s", flush=True)
            if not res["ok"]:
                print("  ERROR:", res.get("error"), flush=True)
                print(res.get("trace", "")[-800:], flush=True)
    print(f"audio done: ok={ok} fail={len(fail)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
