"""Aggregate prompt-design ablation runs into results/ablation_prompt_styles.csv.

Expected result dirs for the main run and for the three alternative styles:
    results/                    (seven-field, main)
    results_style_free/
    results_style_decomposed/
    results_style_cot/
Each style run is produced by:
    MTD_CAPTION_DIR=.../cache/captions_{style}
    MTD_FEAT_DIR=.../cache/features_{style}
    MTD_RESULT_DIR=.../results_style_{style}
    python -m mtd_vcd.features --weight-grid
    python -m mtd_vcd.evaluate
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

from .common import CACHE_DIR, RESULT_DIR, read_json, write_csv

STYLE_META = {
    "free": ("自由描述", None),
    "decomposed": ("分解式描述", None),
    "cot": ("思维链式描述", None),
}


def _caption_stats(cap_dir: Path):
    shots = 0
    parse_fail = 0
    trunc = 0
    tok_sum = 0
    files = 0
    for p in cap_dir.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        files += 1
        for s in d.get("shots", []):
            shots += 1
            tok_sum += int(s.get("output_tokens", 0))
            parse_fail += int(not s.get("parse_ok", True))
            trunc += int(bool(s.get("truncated")))
    return {"caption_files": files, "shots": shots,
            "avg_output_tokens": round(tok_sum / shots, 2) if shots else 0.0,
            "parse_fail_rate": round(parse_fail / shots, 6) if shots else 0.0,
            "trunc_rate": round(trunc / shots, 6) if shots else 0.0}


def main() -> None:
    rows = []
    specs = [("seven", "七字段式描述（本文）", RESULT_DIR, CACHE_DIR / "captions")]
    for st, (label, _) in STYLE_META.items():
        specs.append((st, label, RESULT_DIR.parent / f"results_style_{st}", CACHE_DIR / f"captions_{st}"))
    for key, label, rdir, cdir in specs:
        sp = rdir / "summary.json"
        if not sp.exists():
            print("missing summary:", sp, flush=True)
            continue
        summ = read_json(sp)
        main = [r for r in summ.get("main_results", []) if r.get("scope") == "all" and r.get("group") == "ALL"]
        if not main:
            continue
        m = main[0]
        val = summ.get("val_overall", {})
        cs = _caption_stats(cdir)
        rows.append({
            "style": key, "style_label": label,
            "val_mAP": round(float(val.get("mAP", 0.0)), 6),
            "test_mAP": m["mAP"], "test_Top1": m["Top1"], "test_Top3": m["Top3"], "test_Top10": m["Top10"],
            "candidate_recall": m["candidate_recall"], "avg_candidates": m["avg_candidates"],
            "alpha_audio": summ.get("params", {}).get("alpha_audio"),
            "delta_fp": summ.get("params", {}).get("delta_fp"),
            **cs,
        })
    order = {"seven": 0, "free": 1, "decomposed": 2, "cot": 3}
    rows.sort(key=lambda r: order.get(r["style"], 9))
    write_csv(RESULT_DIR / "ablation_prompt_styles.csv", rows)
    print("wrote", RESULT_DIR / "ablation_prompt_styles.csv", "rows", len(rows), flush=True)
    for r in rows:
        print(r["style_label"], "test mAP", r["test_mAP"], "Top1", r["test_Top1"], "avg_tok", r["avg_output_tokens"])


if __name__ == "__main__":
    main()
