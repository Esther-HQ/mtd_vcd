"""Field-design ablation: alternative shot-level prompts (free / decomposed / CoT).

Outputs are written to ``cache/captions_{style}/`` in the same schema as the main
seven-field captions; the single generated description is stored in fields["subject"]
so the downstream BM25/dense feature code can be reused unchanged via:
    MTD_CAPTION_DIR=.../captions_free MTD_FEAT_DIR=.../features_free
    MTD_RESULT_DIR=.../results_free python -m mtd_vcd.features / evaluate

Run:
    python -m mtd_vcd.caption_styles --style free --num-shards 3 --shard-index 0
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from .common import (
    CACHE_DIR, DATA_DIR, FIELDS, LOG_DIR, MODEL_DIR, SEED, append_jsonl, ensure_dirs,
    now_str, read_csv_dicts, read_json, set_seed, write_json,
)
from .caption_qwen import (
    _clean_keywords, _load_qwen, allocate_frames, extract_frames, sample_frame_indices,
)

STYLE_PROMPTS: Dict[str, str] = {
    "free": """You are analyzing chronological frames sampled from ONE shot of a video. Return ONLY one valid single-line compact JSON object with exactly two keys:
{"description":"...","keywords":["..."]}
Rules: English. Describe the shot naturally in 15 to 30 words: main subject, setting, action, visible text or logo, framing and camera motion. keywords: 4 to 6 lowercase retrieval keywords/phrases of 1 to 3 words, including distinctive names, visible text, brands, objects and actions. Do not use markdown, newlines or explanation. Complete JSON under 105 tokens. Never infer speech, personal identity, or facts not visible in the frames. Return the JSON now.""",
    "decomposed": """You are analyzing chronological frames sampled from ONE shot of a video. Decompose the shot into separate facts: (1) subject (2) setting (3) actions (4) visible on-screen text (5) brand or logo (6) framing and camera motion. Then combine those facts into one concise English description. Return ONLY one valid single-line compact JSON object with exactly two keys:
{"description":"...","keywords":["..."]}
Rules: description 18 to 35 words; each fact should appear only as far as visible. keywords: 4 to 6 lowercase retrieval keywords/phrases of 1 to 3 words. No markdown, no newlines, no explanation. Complete JSON under 115 tokens. Never infer speech, personal identity, or invisible facts. Return the JSON now.""",
    "cot": """You are analyzing chronological frames sampled from ONE shot of a video. Think briefly step by step: identify the subject, setting, action, visible on-screen text, brand/logo, framing and camera motion; then state the final description. Return ONLY one valid single-line compact JSON object with exactly three keys:
{"reasoning":"...","description":"...","keywords":["..."]}
Rules: reasoning is at most 14 words; description is 12 to 24 words; keywords: 4 to 6 lowercase retrieval keywords/phrases of 1 to 2 words. No markdown, no newlines, no explanation. Complete JSON under 115 tokens. Never infer speech, personal identity, or invisible facts. Return the JSON now.""",
}
STYLE_SHORT_PROMPTS: Dict[str, str] = {
    "free": """Return ONLY one valid single-line JSON object {"description":"...","keywords":["..."]} for these video frames. English. description at most 16 words covering subject, setting, action, visible text/logo and framing. keywords: exactly 3 short items. No markdown, no newlines, under 55 tokens. Never infer speech or identity. JSON:""",
    "decomposed": """Return ONLY one valid single-line JSON object {"description":"...","keywords":["..."]} for these video frames. English. description at most 22 words combining subject, setting, action, visible text/logo, framing and camera motion in that order. keywords: exactly 3 short items. No markdown, no newlines, under 65 tokens. Never infer speech or identity. JSON:""",
    "cot": """Return ONLY one valid single-line JSON object {"reasoning":"...","description":"...","keywords":["..."]} for these video frames. reasoning at most 8 words; description at most 15 words; keywords: exactly 3 short items. English, no markdown, no newlines, under 60 tokens. Never infer speech or identity. JSON:""",
}


def parse_style_caption(raw: str, style: str) -> Tuple[Dict[str, Any], bool, str, str, str]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    parse_ok = isinstance(obj, dict)
    if not isinstance(obj, dict):
        obj = {}
        m = re.search(r'"description"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if m:
            try:
                obj["description"] = json.loads('"' + m.group(1) + '"')
            except Exception:
                obj["description"] = m.group(1)
        m = re.search(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if m:
            try:
                obj["reasoning"] = json.loads('"' + m.group(1) + '"')
            except Exception:
                obj["reasoning"] = m.group(1)
        mk = re.search(r'"keywords"\s*:\s*\[(.*?)(?:\]|$)', text, flags=re.S)
        if mk:
            obj["keywords"] = re.findall(r'"([^"]+)"', mk.group(1))
    desc = re.sub(r"\s+", " ", str(obj.get("description", "") or "")).strip()
    reasoning = re.sub(r"\s+", " ", str(obj.get("reasoning", "") or "")).strip()
    kws = _clean_keywords(obj.get("keywords", []))
    fields: Dict[str, Any] = {f: "" for f in FIELDS}
    fields["subject"] = desc
    fields["keywords"] = kws
    return fields, parse_ok, text, reasoning, desc


def _generate_style_shot(frame_files: List[Path], prompt_text: str, model, processor,
                         max_new_tokens: int, style: str) -> Dict[str, Any]:
    import torch
    from qwen_vl_utils import process_vision_info

    content = []
    for fp in frame_files:
        content.append({"type": "image", "image": os.path.abspath(str(fp)),
                        "max_pixels": 151200, "min_pixels": 4 * 28 * 28})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        image_inputs, video_inputs = process_vision_info(messages)
    except ValueError:
        image_inputs, video_inputs, _ = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to(model.device)
    ip = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    trimmed = [out[ip:] for out in gen][0]
    raw = processor.batch_decode([trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    eos = getattr(processor.tokenizer, "eos_token_id", None)
    last_id = int(trimmed[-1].item()) if len(trimmed) else -1
    truncated = bool(eos is not None and last_id != eos and len(trimmed) >= max_new_tokens)
    fields, parse_ok, cleaned_raw, reasoning, desc = parse_style_caption(raw, style)
    out = {"fields": fields, "raw": raw, "parse_ok": parse_ok, "truncated": truncated,
           "reasoning": reasoning, "description": desc,
           "input_tokens": ip, "output_tokens": int(len(trimmed))}
    del inputs, gen, trimmed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _generate_style_batch(frame_lists: List[List[Path]], prompt_text: str, model, processor,
                          max_new_tokens: int, style: str) -> List[Dict[str, Any]]:
    import torch
    from qwen_vl_utils import process_vision_info

    conversations = []
    for frame_files in frame_lists:
        content = []
        for fp in frame_files:
            content.append({"type": "image", "image": os.path.abspath(str(fp)),
                            "max_pixels": 151200, "min_pixels": 4 * 28 * 28})
        content.append({"type": "text", "text": prompt_text})
        conversations.append([{"role": "user", "content": content}])
    texts = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    try:
        image_inputs, video_inputs = process_vision_info(conversations)
    except ValueError:
        image_inputs, video_inputs, _ = process_vision_info(conversations, return_video_kwargs=True)
    inputs = processor(text=texts, images=image_inputs, padding=True, return_tensors="pt").to(model.device)
    ip = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    eos = getattr(processor.tokenizer, "eos_token_id", None)
    pad = processor.tokenizer.pad_token_id
    results = []
    for j in range(len(frame_lists)):
        in_ids = inputs["input_ids"][j]
        in_nonpad = int((in_ids != (pad if pad is not None else -1)).sum().item()) if pad is not None else int(len(in_ids))
        ids = gen[j][ip:].detach().cpu().tolist()
        eos_pos = None
        if eos is not None:
            for k, tid in enumerate(ids):
                if tid == eos:
                    eos_pos = k; break
        if eos_pos is not None:
            actual = ids[:eos_pos + 1]; truncated = False
        else:
            actual = list(ids)
            if pad is not None:
                while actual and actual[-1] == pad:
                    actual.pop()
            truncated = bool(len(actual) >= max_new_tokens)
        raw = processor.batch_decode([[int(x) for x in actual]], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0]
        fields, parse_ok, _, reasoning, desc = parse_style_caption(raw, style)
        results.append({"fields": fields, "raw": raw, "parse_ok": parse_ok, "truncated": truncated,
                        "reasoning": reasoning, "description": desc,
                        "input_tokens": in_nonpad, "output_tokens": int(len(actual))})
    del inputs, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _style_quality(a: Dict[str, Any]):
    return (int(a["parse_ok"]), int(not a["truncated"]), int(bool(a.get("description", ""))),
            len(a["fields"].get("keywords", [])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True, choices=["free", "decomposed", "cot"])
    ap.add_argument("--model", default=str(MODEL_DIR / "Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--role", default="")
    ap.add_argument("--video-ids", default="")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--max-images-per-batch", type=int, default=48)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    set_seed(SEED)
    style = args.style
    cap_dir = CACHE_DIR / f"captions_{style}"
    frame_tmp = CACHE_DIR / f"tmp_frames_{style}"
    progress = LOG_DIR / f"caption_{style}_progress.jsonl"
    cap_dir.mkdir(parents=True, exist_ok=True)
    frame_tmp.mkdir(parents=True, exist_ok=True)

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
    print(f"style={style} captioning {len(rows)} videos shard={args.shard_index}/{args.num_shards}", flush=True)
    model, processor = _load_qwen(args.model)
    t0 = time.time()
    ok = 0; fail = []
    for i, row in enumerate(rows, 1):
        vid = row["video_id"]
        out_path = cap_dir / f"{vid}.json"
        if out_path.exists() and not args.force:
            try:
                old = read_json(out_path)
                if old.get("shots") and all(("fields" in s) for s in old["shots"]):
                    ok += 1
                    if i % 20 == 0 or i == len(rows):
                        print(f"[{i}/{len(rows)}] ok={ok} fail={len(fail)} cached={vid} total={time.time()-t0:.1f}s", flush=True)
                    continue
            except Exception:
                pass
        t_v = time.time()
        tmp_dir = frame_tmp / vid
        try:
            shot_doc = read_json(CACHE_DIR / "shots" / f"{vid}.json")
            shots = shot_doc["shots"]
            alloc = allocate_frames(shots)
            per_shot = []; all_indices = []
            for s, n in zip(shots, alloc):
                idx = sample_frame_indices(s, n)
                per_shot.append(idx); all_indices.extend(idx)
            files = extract_frames(row["rel_path"], all_indices, tmp_dir)
            shot_file_lists = []; cursor = 0
            for idx in per_shot:
                shot_file_lists.append(files[cursor:cursor + len(idx)]); cursor += len(idx)
            groups: List[List[int]] = []; cur: List[int] = []; cur_imgs = 0
            for i, fl in enumerate(shot_file_lists):
                if cur and (len(cur) >= max(1, args.batch_size) or cur_imgs + len(fl) > max(1, args.max_images_per_batch)):
                    groups.append(cur); cur = []; cur_imgs = 0
                cur.append(i); cur_imgs += len(fl)
            if cur:
                groups.append(cur)
            shot_results: List[Dict[str, Any]] = [None] * len(shots)  # type: ignore
            for group in groups:
                ts_group = time.time()
                firsts = _generate_style_batch([shot_file_lists[i] for i in group], STYLE_PROMPTS[style],
                                               model, processor, args.max_new_tokens, style)
                group_elapsed = time.time() - ts_group
                for i, first in zip(group, firsts):
                    ts_retry = time.time(); attempts = [first]
                    if not (first["parse_ok"] and not first["truncated"] and first["description"]):
                        for _ in range(max(0, int(args.max_retries))):
                            res_try = _generate_style_shot(shot_file_lists[i], STYLE_SHORT_PROMPTS[style], model,
                                                           processor, args.max_new_tokens, style)
                            attempts.append(res_try)
                            if res_try["parse_ok"] and not res_try["truncated"] and res_try["description"]:
                                break
                    best = max(attempts, key=_style_quality)
                    s = shots[i]
                    shot_results[i] = {
                        "shot_id": int(s["shot_id"]), "start_time": float(s["start_time"]), "end_time": float(s["end_time"]),
                        "start_frame": int(s["start_frame"]), "end_frame": int(s["end_frame"]), "n_frames_sent": len(per_shot[i]),
                        "fields": best["fields"], "raw": best["raw"], "reasoning": best.get("reasoning", ""),
                        "parse_ok": best["parse_ok"], "truncated": best["truncated"],
                        "elapsed": round(group_elapsed / len(group) + (time.time() - ts_retry) * int(len(attempts) > 1), 3),
                        "input_tokens": best["input_tokens"], "output_tokens": best["output_tokens"],
                        "n_attempts": len(attempts),
                    }
            doc = {"video_id": vid, "source_id": row["source_id"], "role": row["role"],
                   "variant_type": row["variant_type"], "category": row.get("category", ""),
                   "prompt_style": style, "model": "Qwen2.5-VL-3B-Instruct-bf16", "decoding": "greedy",
                   "max_new_tokens": args.max_new_tokens, "total_frames_sent": len(all_indices),
                   "n_shots": len(shot_results), "elapsed": round(time.time() - t_v, 2), "shots": shot_results}
            tmp = out_path.with_suffix(".tmp"); write_json(tmp, doc); os.replace(tmp, out_path)
            ok += 1
            res = {"video_id": vid, "ok": True, "n_shots": len(shot_results),
                   "n_trunc": sum(1 for s in shot_results if s["truncated"]),
                   "n_parse_fail": sum(1 for s in shot_results if not s["parse_ok"]),
                   "elapsed": round(time.time() - t_v, 2)}
            append_jsonl(progress, {"time": now_str(), "style": style, **res})
            if i % 20 == 0 or i == len(rows):
                print(f"[{i}/{len(rows)}] ok={ok} fail={len(fail)} last={vid} shots={res['n_shots']} t={res['elapsed']}s total={time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            err = {"video_id": vid, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1000:]}
            fail.append(err); append_jsonl(progress, {"time": now_str(), "style": style, **err})
            print("ERROR", vid, err["error"], flush=True)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            gc.collect()
    print(f"style={style} done: ok={ok} fail={len(fail)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
