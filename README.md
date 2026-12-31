# MTD-VCD — Multi-modal Text-Description driven Video Copy Detection

Reference implementation of the Chapter 3 method **MTD-VCD** on our own video-copy dataset:

- 218 original reference videos + 933 queries = **1151 videos** (~21.68 h)
  - 633 non-temporal variants: `watermark_pip` 109, `saturation_50` 98, `bright_p30` 96, `blur_sigma5` 88, `rotate_5` 86, `contrast_150` 82, `h264_crf45` 74
  - 300 temporal variants: `speed_1_5x`, `speed_0_75x`, `trim_70pct` × 100
- Source-level stratified split (seed 42): 87 val sources / 374 queries; 131 test sources / 559 queries
- Full-gallery retrieval: every query is ranked against all 218 references

## Method overview

1. **Shot segmentation** — PySceneDetect `ContentDetector` (threshold 27, min 15 frames, max 60 shots).
2. **Shot-level visual text** — frozen `Qwen2.5-VL-3B-Instruct` (bf16, greedy, ≤128 output tokens); frames ≤128/video, 2–16 frames/shot, pixel budget 151,200; seven structured fields + keywords in one call.
3. **Audio dual channel** — Silero VAD → `faster-whisper large-v3` (beam 5, word timestamps) → shot-aligned speech text; 8 kHz STFT peak-pair fingerprint `(f1, f2/f1, Δt)` in a separate hash index.
4. **Retrieval** — keyword inverted-index candidate filtering → field-weighted BM25 (distinctive fields ×2) + `all-MiniLM-L6-v2` dense cosine + subsequence shot alignment + speech text fusion.
5. **One-way fingerprint calibration** — `S_final = S_av · (1 + δ·I[H])`; fingerprint miss adds no penalty.
6. **Three tiers & hallucination suspicion flag** — validation-selected thresholds; flag = high text score + no fingerprint hit + no distinctive-field support.

See [`mtd_vcd/README.md`](mtd_vcd/README.md) for the full pipeline and design notes.

## Reported results (test split: 559 queries, 218 references)

| Metric | Value |
|---|---:|
| mAP (AP = 1/rank, single ground truth) | **0.9715** |
| Top-1 / Top-3 / Top-10 | **0.9606 / 0.9767 / 0.9946** |
| Candidate recall / avg candidates | 0.9946 / 4.91 |
| 633 non-temporal group mAP (test 384) | 0.9762 |
| 300 temporal group mAP (test 175) | 0.9612 |

Full tables, ablations, figures and limitations: [`mtd_vcd/results/report.md`](mtd_vcd/results/report.md), [`mtd_vcd/STATUS.md`](mtd_vcd/STATUS.md).

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── .gitignore
└── mtd_vcd/
    ├── common.py / prepare_data.py / scene.py
    ├── caption_qwen.py / audio.py / vad_no_vad_30s.py
    ├── features.py / finish_audio_features.py
    ├── evaluate.py / make_report.py
    ├── caption_styles.py / aggregate_prompt_ablation.py
    ├── run_full.sh / run_style_ablation.sh
    ├── README.md / STATUS.md
    ├── data/        # canonical manifest, split, temporal plan, stats
    └── results/     # report, CSV/JSON tables, calibration grids, figures
```

## What is NOT in this repository

Raw videos, model weights, caches, virtual environments and FFmpeg binaries are intentionally excluded (see `.gitignore`). To run the pipeline, supply them locally:

```text
<repo-root>/
├── data/
│   ├── raw_videos/video_<source_id>.mp4                 # 218 originals
│   ├── variants/<variant_id>.mp4                        # 633 variants
│   └── variants_temporal/<variant_id>.mp4               # 300 temporal variants
└── mtd_vcd/models/
    ├── Qwen2.5-VL-3B-Instruct/                          # full bf16 HF-format weights
    ├── faster-whisper-large-v3/                         # CTranslate2 model.bin etc.
    └── all-MiniLM-L6-v2/                                # sentence-transformers model
```

Raw videos are third-party YouTube material and are not redistributed here; the manifest (`mtd_vcd/data/canonical_manifest.csv`) records IDs, variant types, categories and metadata needed to reconstruct the dataset.

## Quick start

```bash
# 1. Environment (Python 3.9+; CUDA GPU required for Qwen/Whisper/MiniLM)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # install a CUDA build of PyTorch matching your driver
# 2. FFmpeg with AV1 decode (libdav1d) and libx264 must be on PATH, or set MTD_FFMPEG/MTD_FFPROBE
ffmpeg -version && ffprobe -version
# 3. Place data/ and mtd_vcd/models/ as shown above (or see mtd_vcd/README.md for env overrides)
# 4. Run the stages (single GPU 0 by default)
CAP_GPUS=0 bash mtd_vcd/run_full.sh
# 5. Optional field-prompt ablation (3 extra Qwen passes; not included in the reported main run)
MTD_GPU=0 bash mtd_vcd/run_style_ablation.sh
```

Detailed single-stage commands and design notes are in [`mtd_vcd/README.md`](mtd_vcd/README.md).

## Notes and limitations

- The test mAP is computed as `mean(1/rank)` because each query has one ground-truth source (equivalent to MRR).
- Empirical ablations show V+S and one-way V+S+F did **not** exceed visual-only V on the held-out test set; separately calibrated symmetric fingerprint calibration was higher. These results are reported as measured, not adjusted to match the chapter's predicted numbers.
- Field prompt-design ablation (free / decomposed / CoT / seven-field) was not run at full scale due to the single-GPU constraint; its code is included.
- External baselines and public benchmarks (SVD, CC_WEB_VIDEO, FIVR-200K) were not re-run.
- Add a `LICENSE` and `CITATION.cff` before making this repository public.
