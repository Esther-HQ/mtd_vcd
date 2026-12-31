#!/usr/bin/env bash
# After full shot/caption/audio preprocessing and the main run:
# evaluate three alternative shot-level prompt styles (free / decomposed / CoT)
# using the same shots, audio, fingerprint and feature/evaluation code.
# Defaults to a single GPU (GPU 0); override with MTD_GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f ".venv/bin/activate" ]; then source .venv/bin/activate; fi
if [ -f "tools/ffmpeg/env.sh" ]; then source tools/ffmpeg/env.sh; fi
export CUDA_VISIBLE_DEVICES="${MTD_GPU:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
mkdir -p mtd_vcd/logs

for st in free decomposed cot; do
  echo "===== style: $st ====="
  # Caption generation skips already cached videos; launch caption_styles.py per GPU
  # externally with --num-shards/--shard-index for multi-GPU sharding.
  python -u -m mtd_vcd.caption_styles --style "$st" --max-retries 2
  MTD_CAPTION_DIR="$ROOT/mtd_vcd/cache/captions_$st" \
  MTD_FEAT_DIR="$ROOT/mtd_vcd/cache/features_$st" \
  MTD_RESULT_DIR="$ROOT/mtd_vcd/results_style_$st" \
    python -u -m mtd_vcd.features
  MTD_CAPTION_DIR="$ROOT/mtd_vcd/cache/captions_$st" \
  MTD_FEAT_DIR="$ROOT/mtd_vcd/cache/features_$st" \
  MTD_RESULT_DIR="$ROOT/mtd_vcd/results_style_$st" \
    python -u -m mtd_vcd.evaluate
done
python -m mtd_vcd.aggregate_prompt_ablation
python -m mtd_vcd.make_report
