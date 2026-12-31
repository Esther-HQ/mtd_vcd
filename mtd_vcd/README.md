# MTD-VCD implementation (Chapter 3) — local dataset

Implementation of the method described in the Chapter 3 method document on the local dataset:

- 218 original reference videos: `data/raw_videos/`
- 633 existing variants: `data/variants/` (7 types)
- 300 temporal variants: `data/variants_temporal/` (speed_1_5x, speed_0_75x, trim_70pct; 100 each)
- Total: 1151 videos (218 references + 933 queries), ~21.68 h
- Source-level 40/60 split (seed 42): 87 val sources / 374 queries; 131 test sources / 559 queries

Raw videos and model weights are not included in the repository. All commands are run from the repository root (`<repo-root>`).

## Data and model layout

```text
<repo-root>/
├── data/
│   ├── raw_videos/video_<source_id>.mp4
│   ├── variants/<variant_id>.mp4
│   └── variants_temporal/<variant_id>.mp4
└── mtd_vcd/
    ├── data/                          # tracked manifests
    ├── models/
    │   ├── Qwen2.5-VL-3B-Instruct/    # full bf16 HF weights (2 safetensors shards)
    │   ├── faster-whisper-large-v3/   # CTranslate2 format
    │   └── all-MiniLM-L6-v2/          # sentence-transformers format
    ├── cache/                         # generated, ignored by git
    ├── results/                       # reported tables/figures/report
    └── logs/                          # generated, ignored by git
```

`mtd_vcd/common.py` resolves the project root as the parent of the `mtd_vcd` package. `MTD_ROOT` can override it; `MTD_FFMPEG` / `MTD_FFPROBE` can point to specific binaries. Legacy manifest paths starting with `youtube/` are mapped to `data/`.

## Environment

```bash
cd <repo-root>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# FFmpeg >= 5 with AV1 decoding (libdav1d) and libx264 must be on PATH, or set MTD_FFMPEG/MTD_FFPROBE
ffmpeg -version && ffprobe -version
```

Tested environment: Python 3.9.21, torch 2.8.0+cu128, torchvision 0.23.0, transformers 4.57.3, one NVIDIA RTX 4090 (24 GB) is sufficient for full bf16 Qwen2.5-VL-3B + Whisper large-v3.

## Full pipeline

```bash
# 0. Verify/freeze manifest (normalizes paths to data/..., checks counts, writes stats)
python -m mtd_vcd.prepare_data

# 1. Shot segmentation (PySceneDetect ContentDetector 27 / 15, Mmax=60; PyAV decode for AV1)
python -u -m mtd_vcd.scene --workers 24

# 2. Shot-level Qwen2.5-VL-3B bf16 captions (7 fields + keywords, <=128 tokens, greedy)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.caption_qwen \
  --num-shards 1 --shard-index 0 --max-new-tokens 128 --max-retries 3 \
  --batch-size 6 --max-images-per-batch 48

# 3. Audio dual channel: Silero VAD + faster-whisper large-v3 (beam 5, word timestamps) + fingerprint
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.audio

# 3b. VAD-off silence-hallucination ablation on the first 30 s of VAD-silent audio-present videos
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.vad_no_vad_30s

# 4. Field-weighted BM25 + MiniLM dense + audio text matrices + field-weight sensitivity matrices
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.features --weight-grid

# 5. Validation calibration, frozen test evaluation, ablations, efficiency/storage/tier stats
python -u -m mtd_vcd.evaluate --force-fp

# 6. Figures + Chinese markdown report
python -u -m mtd_vcd.make_report
```

Equivalent orchestrator: `bash mtd_vcd/run_full.sh` (defaults to GPU 0 only; set `CAP_GPUS="0 1"` to shard captioning over multiple GPUs). For multi-GPU sharding, launch `caption_qwen` separately per GPU with `--num-shards N --shard-index i`; `run_full.sh` does this automatically from `CAP_GPUS`.

### Optional speed-up for feature building

Visual features (BM25 + MiniLM + alignment, weight grid) can be built before all ASR files exist, then audio text matrices merged afterwards:

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.features --weight-grid --skip-audio
# ... after ASR is complete ...
CUDA_VISIBLE_DEVICES=0 python -u -m mtd_vcd.finish_audio_features
```

## Field-design ablation (free / decomposed / CoT)

Prompt variants are implemented in `caption_styles.py`; outputs go to `cache/captions_{style}/` in the same schema (single description stored as `subject`). **This ablation was not run at full scale in the reported results (single-GPU constraint); the code is ready for a later run.**

```bash
# Full single-GPU run: caption three styles sequentially, then features/evaluate/aggregate
MTD_GPU=0 bash mtd_vcd/run_style_ablation.sh

# Or shard caption generation across GPUs manually:
for st in free decomposed cot; do
  for spec in "0 0" "2 1" "3 2"; do
    set -- $spec; gpu=$1; shard=$2
    CUDA_VISIBLE_DEVICES=$gpu python -u -m mtd_vcd.caption_styles --style "$st" \
      --num-shards 3 --shard-index "$shard" --max-retries 2
  done
done
```

`run_style_ablation.sh` uses environment overrides (`MTD_CAPTION_DIR`, `MTD_FEAT_DIR`, `MTD_RESULT_DIR`) and writes `results/ablation_prompt_styles.csv` plus `fig_ablation_prompt_styles.png` after `make_report` is re-run.

## Design notes / deviations

- **Full bf16**: Qwen2.5-VL-3B-Instruct is loaded in full bf16 (no 4-bit quantization); it fits on one 24 GB RTX 4090.
- **Prompt length control**: the main seven-field prompt requests compact single-line JSON under ~95 tokens. If a shot still reaches the 128-token cap or fails JSON parsing, deterministic shorter repair prompts are tried (same model, greedy decoding, same 128-token cap). `n_attempts` is recorded per shot. All 26,805 shots in the final run parsed successfully with zero truncations; 184 shots needed 2–4 attempts.
- **Frame selection**: total ≤128 frames/video, 2–16 frames/shot allocated by shot duration; pixel budget 151,200, long edge ≤448. A balanced boolean expression avoids FFmpeg's long-sum parser failure at 128 frames. Batches contain at most `batch_size` shots and `max_images_per_batch` images (defaults 6 / 48).
- **Sentence model**: `all-MiniLM-L6-v2` (the chapter does not name the sentence model), max sequence length 128, mean pooling, L2 normalization, cosine.
- **Shot alignment**: subsequence DP; every query shot aligns to an ordered subset of reference shots, query gap penalty 0.25, reference skips free, normalized by query shot count (handles `trim_70pct`).
- **Fingerprint**: extracted from the whole audio track; VAD only controls which segments go to ASR. Hash = quantized `(f1, f2/f1, dt)` (anchor every 3 frames, fanout 2, forward 1..64 frames). Hit = peak hits ≥ calibrated threshold and peak/second-peak ratio > 3. Calibration is one-way: `S_final = S_av * (1 + delta * hit)`; miss adds no penalty. The symmetric ablation subtracts `S_av * delta` on misses.
- **Normalization**: BM25 and dense scores are min–max normalized over the candidate list; degenerate constant lists map to 0.
- **Thresholds**: `tau_high` at validation FPR ≤ 1% maximizing recall; `tau_low` (underspecified in the chapter) at validation FPR ≤ 5% maximizing recall, constrained ≤ `tau_high`; `tau_text_high` at validation text-only FPR ≤ 1% for the hallucination flag. On a max-recall plateau the lowest threshold (ROC point closest to the allowed FPR budget) is selected.
- **Hallucination flag**: candidate with `S_av >= tau_text_high`, no significant fingerprint hit, and no distinctive-field (`on_screen_text` + `brand_or_logo`) BM25 overlap. It follows the three conditions in 3.5.3 and does not require the pending tier (requiring pending would make "high text score in pending tier without a fingerprint hit" logically impossible under one-way calibration). The flag does not change ranking or tier; reported at candidate level and Top-1 level.
- **Online latency**: measured on precomputed feature matrices (stage 1 keyword filtering + stage 2 candidate scoring/fusion/fingerprint lookup/ranking); query preprocessing (shot/caption/ASR) is reported separately. Because stage 2 is vectorized over precomputed matrices, the measured latency advantage of keyword filtering is negligible; its measured benefit is candidate compression and ranking quality.
- **VAD-off ablation**: uses the first 30 s of each VAD-silent audio-present video with the same Whisper model; full-track no-VAD decoding can enter repetition loops on music-only material.
- **Data/eval scope**: external public benchmarks and baselines were not run; results cover 218 references + 933 queries and internal ablations.
- **No temporal re-generation**: the 300 temporal videos are used directly from `data/variants_temporal/`.

## Results

See `STATUS.md` and `results/report.md`. Headline test results (559 queries, 218 references): **mAP 0.9715, Top-1 0.9606, Top-3 0.9767, Top-10 0.9946**.
