"""Stage 1: PySceneDetect shot segmentation for all manifest videos.

Parameters follow Chapter 3: ContentDetector threshold=27, min_scene_len=15 frames,
at most Mmax=60 shots per video (equal-duration merge by nearest original boundary).
Outputs one JSON per video in mtd_vcd/cache/shots/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from .common import CACHE_DIR, DATA_DIR, ROOT, ensure_dirs, ffprobe, read_csv_dicts, read_json, resolve_media_path, write_json

SHOT_DIR = CACHE_DIR / "shots"
SHOT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 27.0
MIN_SCENE_LEN = 15
MMAX = 60


def _cap_shots(boundaries: List[int], total_frames: int, mmax: int = MMAX) -> List[int]:
    m = len(boundaries) - 1
    if m <= mmax:
        return boundaries
    target = [round(k * total_frames / mmax) for k in range(mmax + 1)]
    target[0] = 0
    target[-1] = total_frames
    snapped = [0]
    for t in target[1:-1]:
        b = min(boundaries, key=lambda x: abs(x - t))
        snapped.append(b)
    snapped.append(total_frames)
    ok = all(snapped[i] < snapped[i + 1] for i in range(len(snapped) - 1))
    if not ok:
        snapped = target
    return snapped


def detect_video(rel_path: str) -> Dict:
    from scenedetect import ContentDetector, SceneManager, open_video

    p = resolve_media_path(rel_path).resolve()
    try:
        video = open_video(str(p), backend="pyav")
    except Exception:
        video = open_video(str(p), backend="opencv")
    fps = float(video.frame_rate) if video.frame_rate else 0.0
    total = int(video.duration.frame_num) if video.duration and video.duration.frame_num else 0
    if total <= 0:
        info = ffprobe(p)
        total = info.get("nb_frames") or int(round(info["duration"] * fps)) or 1
        if not fps:
            try:
                num, den = info["fps"].split("/")
                fps = float(num) / float(den or 1)
            except Exception:
                fps = 30.0
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LEN))
    sm.detect_scenes(video=video, show_progress=False)
    scene_list = sm.get_scene_list(start_in_scene=True)
    if scene_list:
        starts = [int(s[0].get_frames()) for s in scene_list]
        end_last = int(scene_list[-1][1].get_frames())
        if end_last <= starts[-1]:
            end_last = total
        starts[0] = 0
        boundaries = starts + [max(end_last, total)]
    else:
        boundaries = [0, total]
    # clean boundaries
    clean = [0]
    for b in boundaries[1:]:
        b = int(min(max(b, 0), total))
        if b > clean[-1]:
            clean.append(b)
    if clean[-1] != total:
        clean.append(total)
    clean = _cap_shots(clean, total, MMAX)
    shots = []
    for i in range(len(clean) - 1):
        sf, ef = int(clean[i]), int(clean[i + 1])
        if ef <= sf:
            continue
        shots.append({
            "shot_id": len(shots),
            "start_frame": sf,
            "end_frame": ef,          # exclusive
            "start_time": sf / fps if fps else 0.0,
            "end_time": ef / fps if fps else 0.0,
            "duration": (ef - sf) / fps if fps else 0.0,
            "n_frames": ef - sf,
        })
    if not shots:
        shots = [{"shot_id": 0, "start_frame": 0, "end_frame": total, "start_time": 0.0,
                  "end_time": total / fps if fps else 0.0, "duration": total / fps if fps else 0.0,
                  "n_frames": total}]
    return {"video_id": "", "fps": fps, "total_frames": total, "n_shots": len(shots),
            "raw_n_scenes": len(scene_list), "threshold": THRESHOLD,
            "min_scene_len": MIN_SCENE_LEN, "mmax": MMAX, "shots": shots}


def process_one(row: Dict[str, str], force: bool = False) -> Dict:
    vid = row["video_id"]
    out_path = SHOT_DIR / f"{vid}.json"
    if out_path.exists() and not force:
        try:
            d = read_json(out_path)
            if d.get("shots"):
                return {"video_id": vid, "ok": True, "cached": True, "n_shots": len(d["shots"]), "elapsed": 0.0}
        except Exception:
            pass
    t0 = time.time()
    try:
        d = detect_video(row["rel_path"])
        d["video_id"] = vid
        d["role"] = row["role"]
        d["variant_type"] = row["variant_type"]
        write_json(out_path, d)
        return {"video_id": vid, "ok": True, "cached": False, "n_shots": d["n_shots"], "elapsed": time.time() - t0}
    except Exception as e:
        return {"video_id": vid, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:], "elapsed": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--role", default="", help="ref/query/all")
    ap.add_argument("--video-ids", default="", help="comma separated")
    args = ap.parse_args()
    ensure_dirs()
    rows = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    if args.role and args.role != "all":
        rows = [r for r in rows if r["role"] == args.role]
    if args.video_ids:
        ids = set(x.strip() for x in args.video_ids.split(",") if x.strip())
        rows = [r for r in rows if r["video_id"] in ids]
    if args.limit:
        rows = rows[: args.limit]
    print(f"scene detection: {len(rows)} videos, workers={args.workers}", flush=True)
    t0 = time.time()
    ok = 0
    fail = []
    shot_counts = []
    # ProcessPoolExecutor avoids GIL contention from HSV feature computation;
    # each worker decodes with PyAV/OpenCV and writes a distinct JSON file.
    pool_cls = ProcessPoolExecutor if args.workers > 1 else ThreadPoolExecutor
    with pool_cls(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, r, args.force): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res["ok"]:
                ok += 1
                shot_counts.append(res["n_shots"])
            else:
                fail.append(res)
            if i % 10 == 0 or i == len(rows) or not res["ok"]:
                avg = sum(shot_counts) / len(shot_counts) if shot_counts else 0
                print(f"[{i}/{len(rows)}] ok={ok} fail={len(fail)} avg_shots={avg:.1f} elapsed={time.time()-t0:.1f}s {res.get('video_id')}", flush=True)
                if not res["ok"]:
                    print("  ERROR:", res.get("error"), flush=True)
                    print(res.get("trace", "")[-600:], flush=True)
    print(f"scene detection done: ok={ok}, fail={len(fail)}, elapsed={time.time()-t0:.1f}s", flush=True)
    if fail:
        write_json(CACHE_DIR / "scene_failures.json", fail)


if __name__ == "__main__":
    main()
