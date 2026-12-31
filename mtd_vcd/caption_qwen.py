"""Stage 2: shot-level structured visual captioning with Qwen2.5-VL-3B-Instruct (full bf16).

Run from the repository root:
    python -m mtd_vcd.caption_qwen --limit 3
    CUDA_VISIBLE_DEVICES=0 python -m mtd_vcd.caption_qwen --num-shards 1 --shard-index 0
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from .common import (
    CACHE_DIR, DATA_DIR, FFMPEG_BIN, FIELDS, LOG_DIR, MODEL_DIR, ensure_dirs, now_str,
    read_csv_dicts, read_json, resolve_media_path, run_cmd, set_seed, write_json,
    append_jsonl, SEED,
)

CAP_DIR = Path(os.environ.get("MTD_CAPTION_DIR", str(CACHE_DIR / "captions")))
FRAME_TMP = CACHE_DIR / "tmp_frames"
PROGRESS = LOG_DIR / "caption_progress.jsonl"
for _d in (CAP_DIR, FRAME_TMP):
    _d.mkdir(parents=True, exist_ok=True)

TOTAL_FRAME_BUDGET = 128
MIN_FRAMES_PER_SHOT = 2
MAX_FRAMES_PER_SHOT = 16
MAX_PIXELS = 151200

PROMPT = """You are analyzing chronological frames sampled from ONE shot of a video. Return ONLY one valid single-line compact JSON object (no markdown, no line breaks, no indentation, no explanation) with exactly these keys:
{"subject":"...","scene":"...","action_sequence":"...","on_screen_text":"...","brand_or_logo":"...","composition":"...","camera_motion":"...","keywords":["..."]}

Rules:
- All values in English. Be specific but extremely concise.
- subject, scene, composition, camera_motion: 1 to 4 words each.
- action_sequence: 2 to 6 words; never repeat a word. on_screen_text: copy at most the first 6 words of the single clearest visible text; "" if none. Do not transcribe long subtitles or list many text fragments.
- brand_or_logo: visible brand, logo, channel mark or watermark, at most 4 words; "" if none.
- keywords: exactly 4 lowercase keywords or short phrases, 1 to 2 words each; include distinctive names, on-screen text, brands, objects and actions; avoid generic words like video, shot, scene, person.
- The entire JSON must be under 95 tokens: no extra keys, no spaces outside strings, no line breaks.
- Never infer speech, personal identity, or facts not visible in the frames.
Return the single-line JSON now."""

REPAIR_PROMPT = """Your previous reply hit the token limit and was not valid JSON. Analyze the same frames again and return ONLY one valid single-line compact JSON object with exactly these keys:
{"subject":"...","scene":"...","action_sequence":"...","on_screen_text":"...","brand_or_logo":"...","composition":"...","camera_motion":"...","keywords":["..."]}

Hard limits: subject, scene, composition, camera_motion at most 3 words each; action_sequence at most 5 words with no repeated words; on_screen_text at most 5 words (only a short label or number, never a long sentence or subtitle; "" if none); brand_or_logo at most 3 words; keywords exactly 4 short items of 1 to 2 words. No markdown, no newlines, no spaces outside strings. Total under 85 tokens. Never infer speech, personal identity, or invisible facts. Return the JSON now."""

ULTRA_PROMPT = """Return ONLY one valid single-line JSON object for these video frames, with exactly these 8 keys in this order: subject, scene, action_sequence, on_screen_text, brand_or_logo, composition, camera_motion, keywords. Use English. Ultra-short limits: each text field at most 3 words; action_sequence at most 4 words; on_screen_text MUST be at most 4 words (if the visible text is a sentence or subtitle, keep just 2-3 key words, or use ""); keywords is a list of exactly 3 one-word items. No markdown, no newlines, no spaces outside strings. The complete JSON must be under 65 tokens. Do not infer speech, identity, or invisible facts. Output the JSON now:"""

NO_SUBTITLE_PROMPT = """Return ONLY one valid single-line compact JSON object with exactly these 8 keys: subject, scene, action_sequence, on_screen_text, brand_or_logo, composition, camera_motion, keywords. Use English. Do NOT transcribe subtitles, captions, or spoken sentences: set on_screen_text to an empty string unless there is a very short fixed label or logo of 1 to 3 words. Keep subject, scene, composition, camera_motion at most 3 words; action_sequence at most 4 words; brand_or_logo at most 3 words; keywords exactly 3 one-word items. No markdown, no newlines, no spaces outside strings; complete JSON under 65 tokens. Never infer speech or identity. Output the JSON now:"""

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "from", "by",
    "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those",
    "it", "its", "as", "into", "over", "under", "while", "then", "than", "very", "some",
    "video", "shot", "scene", "frame", "image", "person", "people", "man", "woman", "shows",
    "showing", "shown", "appears", "appear", "visible", "background", "foreground", "center",
}


def allocate_frames(shots: List[Dict[str, Any]], budget: int = TOTAL_FRAME_BUDGET) -> List[int]:
    k = len(shots)
    if k == 0:
        return []
    if k * MIN_FRAMES_PER_SHOT > budget:
        min_f = max(1, budget // k)
    else:
        min_f = MIN_FRAMES_PER_SHOT
    alloc = [min_f] * k
    rem = budget - sum(alloc)
    if rem > 0:
        w = [max(float(s.get("duration", 0.0)), 1e-3) for s in shots]
        sw = sum(w)
        raw_extra = [rem * x / sw for x in w]
        extra = [int(x) for x in raw_extra]
        left = rem - sum(extra)
        order = sorted(range(k), key=lambda i: -(raw_extra[i] - extra[i]))
        for i in order[:left]:
            extra[i] += 1
        for i in range(k):
            alloc[i] += extra[i]
        # cap at max frames, redistribute overflow to shots with room
        overflow = 0
        for i in range(k):
            if alloc[i] > MAX_FRAMES_PER_SHOT:
                overflow += alloc[i] - MAX_FRAMES_PER_SHOT
                alloc[i] = MAX_FRAMES_PER_SHOT
        while overflow > 0:
            cand = [i for i in range(k) if alloc[i] < MAX_FRAMES_PER_SHOT]
            if not cand:
                break
            cand.sort(key=lambda i: (-w[i] / (alloc[i] + 1), i))
            for i in cand:
                if overflow <= 0:
                    break
                if alloc[i] < MAX_FRAMES_PER_SHOT:
                    alloc[i] += 1
                    overflow -= 1
    return alloc


def sample_frame_indices(shot: Dict[str, Any], n: int) -> List[int]:
    sf, ef = int(shot["start_frame"]), int(shot["end_frame"])
    if ef <= sf:
        return [sf]
    n = max(1, min(int(n), ef - sf))
    if n == 1:
        return [sf + (ef - sf - 1) // 2]
    idx = []
    for j in range(n):
        pos = sf + (j * (ef - 1 - sf)) / (n - 1) if ef - sf > 1 else sf
        idx.append(int(round(pos)))
    # dedupe, keep ordered
    out = []
    for x in sorted(set(idx)):
        out.append(min(max(x, sf), ef - 1))
    return out


def _balanced_or_expr(uniq: List[int]) -> str:
    """Build a balanced sum of eq(n,idx) terms.

    FFmpeg's expression parser is left-associative; a flat sum of ~128 terms can fail
    with 'Cannot allocate memory', while a balanced tree of the same terms works.
    """
    if len(uniq) == 1:
        return f"eq(n\\,{uniq[0]})"
    mid = len(uniq) // 2
    return "(" + _balanced_or_expr(uniq[:mid]) + "+" + _balanced_or_expr(uniq[mid:]) + ")"


def extract_frames(rel_path: str, indices: List[int], out_dir: Path) -> List[Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(int(x) for x in indices))
    expr = _balanced_or_expr(uniq)
    vf = f"select={expr},scale=448:448:force_original_aspect_ratio=decrease"
    src = resolve_media_path(rel_path).resolve()
    cmd = [
        FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
        "-vf", vf, "-fps_mode", "vfr", "-q:v", "2", str(out_dir / "f_%04d.jpg"),
    ]
    run_cmd(cmd, timeout=600)
    files = sorted(out_dir.glob("f_*.jpg"))
    if len(files) != len(uniq):
        raise RuntimeError(f"ffmpeg extracted {len(files)} frames, expected {len(uniq)} for {rel_path}")
    return files


def _clean_keywords(kws: Any) -> List[str]:
    if isinstance(kws, str):
        kws = [x.strip() for x in re.split(r"[,;/|]+", kws)]
    if not isinstance(kws, list):
        return []
    out = []
    for k in kws:
        k = str(k).lower().strip().strip('"\'`.,:;!?()[]{}')
        k = re.sub(r"\s+", " ", k)
        if len(k) < 2 or len(k) > 40:
            continue
        toks = [t for t in re.split(r"[^a-z0-9]+", k) if t]
        if not toks or all(t in STOPWORDS for t in toks):
            continue
        if k not in out:
            out.append(k)
    return out[:12]


def parse_caption(raw: str) -> Tuple[Dict[str, Any], bool, str]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    obj = None
    # direct
    try:
        obj = json.loads(text)
    except Exception:
        # first {...} block
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    parse_ok = isinstance(obj, dict)
    if not isinstance(obj, dict):
        # regex salvage complete key/value pairs
        obj = {}
        for key in FIELDS:
            m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if m:
                try:
                    obj[key] = json.loads('"' + m.group(1) + '"')
                except Exception:
                    obj[key] = m.group(1)
        mk = re.search(r'"keywords"\s*:\s*\[(.*?)(?:\]|$)', text, flags=re.S)
        if mk:
            obj["keywords"] = re.findall(r'"([^"]+)"', mk.group(1))
    fields = {}
    for key in FIELDS:
        val = obj.get(key, "") if isinstance(obj, dict) else ""
        if val is None:
            val = ""
        if isinstance(val, (list, tuple)):
            val = "; ".join(str(x) for x in val)
        elif isinstance(val, dict):
            val = "; ".join(f"{k}: {v}" for k, v in val.items())
        fields[key] = re.sub(r"\s+", " ", str(val)).strip()
    kws = _clean_keywords(obj.get("keywords", []) if isinstance(obj, dict) else [])
    fields["keywords"] = kws
    return fields, parse_ok, text


def _load_qwen(model_path: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print("loading processor...", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=Path(model_path).exists())
    # left padding is required for batched decoder-only generation
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    print("loading model (full bf16, frozen)...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=Path(model_path).exists(),
    )
    model.eval()
    print("model loaded. cuda allocated GB:", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
    return model, processor


def _generate_shot(frame_files: List[Path], prompt_text: str, model, processor, max_new_tokens: int) -> Dict[str, Any]:
    import torch
    from qwen_vl_utils import process_vision_info

    content = []
    for fp in frame_files:
        content.append({"type": "image", "image": os.path.abspath(str(fp)),
                        "max_pixels": MAX_PIXELS, "min_pixels": 4 * 28 * 28})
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
    fields, parse_ok, cleaned_raw = parse_caption(raw)
    out = {"fields": fields, "raw": raw, "parse_ok": parse_ok, "truncated": truncated,
           "input_tokens": ip, "output_tokens": int(len(trimmed))}
    del inputs, gen, trimmed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _generate_shot_batch(frame_lists: List[List[Path]], prompt_text: str, model, processor,
                         max_new_tokens: int) -> List[Dict[str, Any]]:
    """Batched greedy generation for several shots (same prompt, all images)."""
    import torch
    from qwen_vl_utils import process_vision_info

    conversations = []
    for frame_files in frame_lists:
        content = []
        for fp in frame_files:
            content.append({"type": "image", "image": os.path.abspath(str(fp)),
                            "max_pixels": MAX_PIXELS, "min_pixels": 4 * 28 * 28})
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
        full = gen[j]
        in_ids = inputs["input_ids"][j]
        in_nonpad = int((in_ids != (pad if pad is not None else -1)).sum().item()) if pad is not None else int(len(in_ids))
        ids = full[ip:].detach().cpu().tolist()
        # A row stops at EOS; everything after EOS is padding (possibly equal to EOS id).
        eos_pos = None
        if eos is not None:
            for k, tid in enumerate(ids):
                if tid == eos:
                    eos_pos = k
                    break
        if eos_pos is not None:
            actual = ids[:eos_pos + 1]
            truncated = False
        else:
            actual = list(ids)
            if pad is not None:
                while actual and actual[-1] == pad:
                    actual.pop()
            truncated = bool(len(actual) >= max_new_tokens)
        raw = processor.batch_decode([[int(x) for x in actual]], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0]
        fields, parse_ok, _ = parse_caption(raw)
        results.append({"fields": fields, "raw": raw, "parse_ok": parse_ok, "truncated": truncated,
                        "input_tokens": in_nonpad, "output_tokens": int(len(actual))})
    del inputs, gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _quality(a: Dict[str, Any]):
    return (int(a["parse_ok"]), int(not a["truncated"]),
            sum(1 for f in FIELDS if a["fields"].get(f)),
            len(a["fields"].get("keywords", [])))


def caption_video(row: Dict[str, Any], model, processor, max_new_tokens: int, force: bool = False,
                  max_retries: int = 3, batch_size: int = 6, max_images_per_batch: int = 48) -> Dict[str, Any]:
    import torch
    from qwen_vl_utils import process_vision_info

    vid = row["video_id"]
    out_path = CAP_DIR / f"{vid}.json"
    if out_path.exists() and not force:
        try:
            old = read_json(out_path)
            if old.get("shots") and all(("fields" in s) for s in old["shots"]):
                return {"video_id": vid, "ok": True, "cached": True, "elapsed": 0.0,
                        "n_shots": len(old["shots"]), "n_trunc": sum(1 for s in old["shots"] if s.get("truncated")),
                        "n_parse_fail": sum(1 for s in old["shots"] if not s.get("parse_ok"))}
        except Exception:
            pass
    shot_doc = read_json(CACHE_DIR / "shots" / f"{vid}.json")
    shots = shot_doc["shots"]
    alloc = allocate_frames(shots)
    per_shot_indices = []
    all_indices = []
    for s, n in zip(shots, alloc):
        idx = sample_frame_indices(s, n)
        per_shot_indices.append(idx)
        all_indices.extend(idx)
    t0 = time.time()
    tmp_dir = FRAME_TMP / vid
    try:
        files = extract_frames(row["rel_path"], all_indices, tmp_dir)
        shot_file_lists = []
        cursor = 0
        for idx in per_shot_indices:
            shot_file_lists.append(files[cursor:cursor + len(idx)])
            cursor += len(idx)
        # Group consecutive shots into memory-safe batches (<= batch_size shots, <= max images)
        groups: List[List[int]] = []
        cur: List[int] = []
        cur_imgs = 0
        for i, fl in enumerate(shot_file_lists):
            if cur and (len(cur) >= max(1, batch_size) or cur_imgs + len(fl) > max(1, max_images_per_batch)):
                groups.append(cur); cur = []; cur_imgs = 0
            cur.append(i); cur_imgs += len(fl)
        if cur:
            groups.append(cur)
        shot_results: List[Dict[str, Any]] = [None] * len(shots)  # type: ignore
        for group in groups:
            ts_group = time.time()
            firsts = _generate_shot_batch([shot_file_lists[i] for i in group], PROMPT, model, processor, max_new_tokens)
            group_elapsed = time.time() - ts_group
            for i, first in zip(group, firsts):
                ts_retry = time.time()
                attempts = [first]
                if not (first["parse_ok"] and not first["truncated"]):
                    retry_prompts = ([REPAIR_PROMPT, ULTRA_PROMPT, NO_SUBTITLE_PROMPT] + [NO_SUBTITLE_PROMPT] * 8)[:max(0, int(max_retries))]
                    for prompt_text in retry_prompts:
                        res_try = _generate_shot(shot_file_lists[i], prompt_text, model, processor, max_new_tokens)
                        attempts.append(res_try)
                        if res_try["parse_ok"] and not res_try["truncated"]:
                            break
                best = max(attempts, key=_quality)
                s = shots[i]
                shot_results[i] = {
                    "shot_id": int(s["shot_id"]),
                    "start_time": float(s["start_time"]),
                    "end_time": float(s["end_time"]),
                    "start_frame": int(s["start_frame"]),
                    "end_frame": int(s["end_frame"]),
                    "n_frames_sent": len(per_shot_indices[i]),
                    "fields": best["fields"],
                    "raw": best["raw"],
                    "parse_ok": best["parse_ok"],
                    "truncated": best["truncated"],
                    "elapsed": round(group_elapsed / len(group) + (time.time() - ts_retry) * int(len(attempts) > 1), 3),
                    "input_tokens": best["input_tokens"],
                    "output_tokens": best["output_tokens"],
                    "n_attempts": len(attempts),
                }
        doc = {
            "video_id": vid,
            "source_id": row["source_id"],
            "role": row["role"],
            "variant_type": row["variant_type"],
            "category": row.get("category", ""),
            "model": "Qwen2.5-VL-3B-Instruct-bf16",
            "decoding": "greedy",
            "max_new_tokens": max_new_tokens,
            "max_pixels": MAX_PIXELS,
            "total_frames_sent": len(all_indices),
            "n_shots": len(shot_results),
            "elapsed": round(time.time() - t0, 2),
            "shots": shot_results,
        }
        tmp = out_path.with_suffix(".tmp")
        write_json(tmp, doc)
        os.replace(tmp, out_path)
        res = {"video_id": vid, "ok": True, "cached": False, "elapsed": round(time.time() - t0, 2),
               "n_shots": len(shot_results),
               "n_trunc": sum(1 for s in shot_results if s["truncated"]),
               "n_parse_fail": sum(1 for s in shot_results if not s["parse_ok"])}
        append_jsonl(PROGRESS, {"time": now_str(), **res})
        return res
    except Exception as e:
        err = {"video_id": vid, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        append_jsonl(PROGRESS, {"time": now_str(), **err})
        return err
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DIR / "Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--role", default="")
    ap.add_argument("--video-ids", default="")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--max-images-per-batch", type=int, default=48)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--longest-first", action="store_true")
    ap.add_argument("--shortest-first", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    set_seed(SEED)
    rows = read_csv_dicts(DATA_DIR / "canonical_manifest.csv")
    if args.role and args.role != "all":
        rows = [r for r in rows if r["role"] == args.role]
    if args.video_ids:
        ids = set(x.strip() for x in args.video_ids.split(",") if x.strip())
        rows = [r for r in rows if r["video_id"] in ids]
    if args.shortest_first:
        rows = sorted(rows, key=lambda r: float(r["duration"]))
    elif args.longest_first:
        rows = sorted(rows, key=lambda r: -float(r["duration"]))
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_index]
    if args.limit:
        rows = rows[: args.limit]
    print(f"captioning {len(rows)} videos, shard={args.shard_index}/{args.num_shards}, "
          f"max_new_tokens={args.max_new_tokens}", flush=True)
    model, processor = _load_qwen(args.model)
    t0 = time.time()
    ok = 0
    fail = []
    trunc = 0
    pfail = 0
    for i, r in enumerate(rows, 1):
        res = caption_video(r, model, processor, args.max_new_tokens, args.force, args.max_retries,
                            batch_size=args.batch_size, max_images_per_batch=args.max_images_per_batch)
        if res["ok"]:
            ok += 1
            trunc += res.get("n_trunc", 0)
            pfail += res.get("n_parse_fail", 0)
        else:
            fail.append(res)
        print(f"[{i}/{len(rows)}] ok={ok} fail={len(fail)} trunc={trunc} parse_fail={pfail} "
              f"last={res['video_id']} shots={res.get('n_shots')} t={res.get('elapsed')}s total={time.time()-t0:.1f}s", flush=True)
        if not res["ok"]:
            print("  ERROR:", res.get("error"), flush=True)
            print(res.get("trace", "")[-800:], flush=True)
    print(f"captioning done: ok={ok} fail={len(fail)} trunc={trunc} parse_fail={pfail} elapsed={time.time()-t0:.1f}s", flush=True)
    if fail:
        write_json(CACHE_DIR / "caption_failures.json", fail)


if __name__ == "__main__":
    main()
