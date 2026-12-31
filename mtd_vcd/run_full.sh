#!/usr/bin/env bash
# End-to-end reproduction of the main MTD-VCD experiment.
# Defaults to one GPU (GPU 0). Set CAP_GPUS="0 1" to shard captioning over several GPUs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Optional local environment hooks (ignored if absent)
if [ -f ".venv/bin/activate" ]; then source .venv/bin/activate; fi
if [ -f "tools/ffmpeg/env.sh" ]; then source tools/ffmpeg/env.sh; fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
mkdir -p mtd_vcd/logs

# 0. data verification (expects <repo-root>/data with 218 refs + 633 variants + 300 temporal videos)
python -m mtd_vcd.prepare_data

# 1. shot segmentation (multi-process; PyAV decodes AV1)
python -u -m mtd_vcd.scene --workers "${SCENE_WORKERS:-24}"

# 2. shot-level Qwen2.5-VL-3B bf16 captions, sharded over CAP_GPUS
GPUS=(${CAP_GPUS:-0})
N=${#GPUS[@]}
pids=()
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python -u -m mtd_vcd.caption_qwen \
    --num-shards "$N" --shard-index "$i" --max-new-tokens 128 --max-retries 3 \
    --batch-size "${CAP_BATCH:-6}" --max-images-per-batch "${CAP_MAX_IMAGES:-48}" \
    > "mtd_vcd/logs/full_caption_gpu${GPUS[$i]}.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "caption shard failed; see mtd_vcd/logs"; exit 1; }

# 3. audio dual channel (Silero VAD + faster-whisper large-v3 + fingerprint)
CUDA_VISIBLE_DEVICES="${AUDIO_GPU:-0}" python -u -m mtd_vcd.audio

# 3b. VAD-off silence-hallucination ablation (30 s windows of VAD-silent audio-present videos)
CUDA_VISIBLE_DEVICES="${AUDIO_GPU:-0}" python -u -m mtd_vcd.vad_no_vad_30s

# 4. features (BM25 + dense + audio text + field-weight sensitivity matrices)
CUDA_VISIBLE_DEVICES="${FEAT_GPU:-0}" python -u -m mtd_vcd.features --weight-grid

# 5. calibration/evaluation/ablations/efficiency/storage
python -u -m mtd_vcd.evaluate --force-fp

# 6. report + figures
python -u -m mtd_vcd.make_report
