"""Shared constants and utilities for the MTD-VCD implementation."""
from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(os.environ.get("MTD_ROOT", str(Path(__file__).resolve().parent.parent))).resolve()
PKG_DIR = ROOT / "mtd_vcd"
DATA_DIR = PKG_DIR / "data"
CACHE_DIR = PKG_DIR / "cache"
MODEL_DIR = PKG_DIR / "models"
RESULT_DIR = PKG_DIR / "results"
LOG_DIR = PKG_DIR / "logs"

# Active data root: <root>/data/{raw_videos,variants,variants_temporal}
MEDIA_DIR = ROOT / "data"
YOUTUBE_DIR = MEDIA_DIR  # backward-compatible alias for the old code
RAW_DIR = MEDIA_DIR / "raw_videos"
VAR_DIR = MEDIA_DIR / "variants"
TEMP_VAR_DIR = MEDIA_DIR / "variants_temporal"

for _d in (DATA_DIR, CACHE_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _find_tool(name: str, env_key: str) -> str:
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return env_val
    local = ROOT / "tools" / "ffmpeg" / "bin" / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    return name


FFMPEG_BIN = _find_tool("ffmpeg", "MTD_FFMPEG")
FFPROBE_BIN = _find_tool("ffprobe", "MTD_FFPROBE")


def resolve_media_path(rel_path: Any) -> Path:
    """Resolve a manifest rel_path to the real file under <root>/data.

    Old Windows manifests use 'youtube/raw_videos/...'; the current layout uses
    'data/raw_videos/...'. Absolute paths are returned unchanged.
    """
    p = Path(str(rel_path))
    if p.is_absolute():
        return p
    s = str(rel_path).replace("\\", "/")
    if s.startswith("youtube/"):
        s = "data/" + s[len("youtube/"):]
    candidate = ROOT / s
    if candidate.exists():
        return candidate
    # fall back to absolute relative to cwd
    return Path(s)

SEED = 42

FIELD_WEIGHTS = {
    "subject": 1.0,
    "scene": 1.0,
    "action_sequence": 1.0,
    "on_screen_text": 2.0,
    "brand_or_logo": 2.0,
    "composition": 1.0,
    "camera_motion": 1.0,
}
FIELDS = list(FIELD_WEIGHTS.keys())

VARIANT_FAMILY = {
    "h264_crf45": "encoding",
    "bright_p30": "photometric",
    "saturation_50": "photometric",
    "contrast_150": "photometric",
    "blur_sigma5": "spatial_quality",
    "rotate_5": "spatial_geometry",
    "watermark_pip": "overlay",
    "speed_1_5x": "temporal_speed",
    "speed_0_75x": "temporal_speed",
    "trim_70pct": "temporal_trim",
}
FAMILY_LABELS = {
    "encoding": "平台/编码",
    "photometric": "颜色/光度",
    "spatial_quality": "空间/画质",
    "spatial_geometry": "空间/几何",
    "overlay": "叠加/水印",
    "temporal_speed": "时间/变速",
    "temporal_trim": "时间/裁剪",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, CACHE_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def read_text_auto(path: Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    txt = read_text_auto(path)
    return list(csv.DictReader(txt.splitlines()))


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Any]:
    out = []
    if not Path(path).exists():
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def run_cmd(cmd: List[str], timeout: Optional[int] = None, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    ff_dir = str(Path(FFMPEG_BIN).resolve().parent)
    env["PATH"] = ff_dir + os.pathsep + env.get("PATH", "")
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                        timeout=timeout, env=env)
    if check and cp.returncode != 0:
        raise RuntimeError(f"Command failed ({cp.returncode}): {' '.join(map(str, cmd))}\n{cp.stderr[-2000:]}")
    return cp


def ffprobe(path: Path) -> Dict[str, Any]:
    cmd = [
        FFPROBE_BIN, "-v", "error",
        "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,duration,nb_frames",
        "-of", "json", str(path),
    ]
    cp = run_cmd(cmd, timeout=60)
    d = json.loads(cp.stdout)
    streams = d.get("streams", [])
    v = [s for s in streams if s.get("codec_type") == "video"]
    a = [s for s in streams if s.get("codec_type") == "audio"]
    fmt = d.get("format", {})
    return {
        "duration": float(fmt.get("duration") or 0.0),
        "size": int(fmt.get("size") or 0),
        "width": int(v[0].get("width") or 0) if v else 0,
        "height": int(v[0].get("height") or 0) if v else 0,
        "fps": v[0].get("r_frame_rate", "") if v else "",
        "vcodec": v[0].get("codec_name", "") if v else "",
        "nb_frames": int(v[0].get("nb_frames") or 0) if v and str(v[0].get("nb_frames") or "").isdigit() else 0,
        "video_duration": float(v[0].get("duration") or 0.0) if v and v[0].get("duration") else 0.0,
        "has_audio": bool(a),
        "acodec": a[0].get("codec_name", "") if a else "",
        "audio_duration": float(a[0].get("duration") or 0.0) if a and a[0].get("duration") else 0.0,
    }


def normalize_text(text: str) -> str:
    text = (text or "").replace("\\", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_slug(s: str, max_len: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return s[:max_len]


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
