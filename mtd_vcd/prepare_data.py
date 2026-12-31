"""Stage 0: freeze/verify the local dataset manifest under <root>/data.

The 218 original videos, 633 existing variants and 300 temporal variants are already
present under ``<root>/data``.  This stage does not regenerate videos; it:

  1. loads the canonical manifest (or builds a minimal one if absent),
  2. normalizes ``rel_path`` from the old ``youtube/...`` layout to ``data/...``,
  3. verifies every file exists and that roles/counts match the frozen protocol,
  4. rewrites ``canonical_manifest.csv`` and ``dataset_stats.json``.

Run from the repository root:
    python -m mtd_vcd.prepare_data
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path
from typing import Any, Dict, List

from .common import (
    DATA_DIR, MEDIA_DIR, RAW_DIR, TEMP_VAR_DIR, VAR_DIR, FAMILY_LABELS,
    ensure_dirs, ffprobe, now_str, read_csv_dicts, write_csv, write_json,
)

STATIC_TYPES = ["h264_crf45", "bright_p30", "saturation_50", "contrast_150",
                "blur_sigma5", "rotate_5", "watermark_pip"]
TEMPORAL_TYPES = ["speed_1_5x", "speed_0_75x", "trim_70pct"]


def normalize_rel_path(rel: str) -> str:
    s = str(rel or "").replace("\\", "/").strip()
    if s.startswith("youtube/"):
        s = "data/" + s[len("youtube/"):]
    return s


def _probe_if_needed(row: Dict[str, Any], p: Path) -> Dict[str, Any]:
    need = any(str(row.get(k, "") or "").strip() == "" for k in
               ("duration", "width", "height", "fps", "vcodec", "has_audio"))
    if not need:
        return row
    info = ffprobe(p)
    row["duration"] = f"{info.get('duration', 0.0):.3f}"
    row["width"] = str(info.get("width", 0))
    row["height"] = str(info.get("height", 0))
    row["fps"] = info.get("fps", "")
    row["vcodec"] = info.get("vcodec", "")
    row["has_audio"] = str(int(bool(info.get("has_audio"))))
    row["audio_duration"] = f"{info.get('audio_duration', 0.0):.3f}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true",
                    help="only warn instead of failing on missing media")
    args = ap.parse_args()
    ensure_dirs()

    manifest_path = DATA_DIR / "canonical_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Put the frozen canonical_manifest.csv there first."
        )
    rows = read_csv_dicts(manifest_path)
    if not rows:
        raise RuntimeError("canonical_manifest.csv is empty")

    out_rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for r in rows:
        r = dict(r)
        r["rel_path"] = normalize_rel_path(r["rel_path"])
        p = MEDIA_DIR.parent / r["rel_path"]  # <root>/data/...
        if not p.exists():
            missing.append(f"{r.get('video_id')} -> {p}")
            out_rows.append(r)
            continue
        out_rows.append(_probe_if_needed(r, p))

    refs = [r for r in out_rows if r["role"] == "ref"]
    queries = [r for r in out_rows if r["role"] == "query"]
    vc = collections.Counter(r["variant_type"] for r in queries)
    expected_q = {**{t: None for t in STATIC_TYPES}, **{t: 100 for t in TEMPORAL_TYPES}}
    problems: List[str] = []
    if len(refs) != 218:
        problems.append(f"expected 218 refs, got {len(refs)}")
    if len(queries) != 933:
        problems.append(f"expected 933 queries, got {len(queries)}")
    if sum(vc.get(t, 0) for t in STATIC_TYPES) != 633:
        problems.append(f"expected 633 non-temporal queries, got {sum(vc.get(t, 0) for t in STATIC_TYPES)}")
    for t in TEMPORAL_TYPES:
        if vc.get(t, 0) != 100:
            problems.append(f"expected 100 {t}, got {vc.get(t, 0)}")
    ref_ids = {r["video_id"] for r in refs}
    bad_src = [r["video_id"] for r in queries if r["source_id"] not in ref_ids]
    if bad_src:
        problems.append(f"{len(bad_src)} queries have source_id not in refs, e.g. {bad_src[:3]}")
    if missing:
        problems.append(f"{len(missing)} video files missing, e.g. {missing[:3]}")

    # On-disk inventory
    disk = {
        "raw_videos": len(list(RAW_DIR.glob("*.mp4"))) if RAW_DIR.exists() else 0,
        "variants": len(list(VAR_DIR.glob("*.mp4"))) if VAR_DIR.exists() else 0,
        "variants_temporal": len(list(TEMP_VAR_DIR.glob("*.mp4"))) if TEMP_VAR_DIR.exists() else 0,
    }
    print(f"manifest rows={len(out_rows)} refs={len(refs)} queries={len(queries)} disk={disk}", flush=True)
    if missing and not args.allow_missing:
        raise RuntimeError("Missing media files:\n" + "\n".join(missing[:20]))
    if problems and not args.allow_missing:
        raise RuntimeError("Data checks failed:\n" + "\n".join(problems))

    # write normalized manifest (keep column order plus any extra columns)
    fieldnames: List[str] = []
    for r in out_rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    write_csv(manifest_path, out_rows, fieldnames)

    # normalize temporal_plan paths if it exists
    tp = DATA_DIR / "temporal_plan.csv"
    if tp.exists():
        trows = read_csv_dicts(tp)
        for r in trows:
            for k in ("source_path", "output_path"):
                if k in r:
                    r[k] = normalize_rel_path(r[k])
        write_csv(tp, trows)

    by_split = collections.Counter((r["role"], r.get("split", "")) for r in out_rows)
    query_types = {k: int(vc[k]) for k in sorted(vc)}
    family = collections.Counter(r.get("family", "") for r in queries)
    cats = collections.Counter(r.get("category", "") for r in rows if r["role"] == "ref")
    has_audio = collections.Counter((r["role"], str(r.get("has_audio", ""))) for r in out_rows)
    total_dur = sum(float(r.get("duration") or 0) for r in out_rows)
    stats = {
        "n_rows": len(out_rows),
        "n_refs": len(refs),
        "n_queries": len(queries),
        "n_queries_static": sum(vc.get(t, 0) for t in STATIC_TYPES),
        "n_queries_temporal": sum(vc.get(t, 0) for t in TEMPORAL_TYPES),
        "query_types": query_types,
        "query_families": {k: int(v) for k, v in sorted(family.items())},
        "splits": {f"{role}_{split}": int(n) for (role, split), n in sorted(by_split.items())},
        "categories": dict(sorted(cats.items())),
        "has_audio": {f"{role}_{flag}": int(n) for (role, flag), n in sorted(has_audio.items())},
        "no_audio_refs": [r["video_id"] for r in refs if str(r.get("has_audio", "1")) == "0"],
        "no_audio_queries": [r["video_id"] for r in queries if str(r.get("has_audio", "1")) == "0"],
        "total_duration_hours": round(total_dur / 3600.0, 3),
        "disk_inventory": disk,
        "family_labels": FAMILY_LABELS,
        "normalized_at": now_str(),
    }
    write_json(DATA_DIR / "dataset_stats.json", stats)
    print(f"data verified: total {total_dur/3600:.2f}h, queries by split: "
          f"train(cal)=val {by_split.get(('query','val'),0)}, test {by_split.get(('query','test'),0)}", flush=True)
    print(f"query types: {query_types}", flush=True)


if __name__ == "__main__":
    main()
