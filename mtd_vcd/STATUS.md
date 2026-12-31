# MTD-VCD implementation status — completed main run (2026-12-29)

## Data
- 218 references + 933 queries (633 existing variants + 300 temporal variants), 1151 videos, ~21.68 h
- Source-level 40/60 split (seed 42): 87 val sources / 374 queries; 131 test sources / 559 queries
- Full gallery at eval: all 218 references

## Environment used for the reported run
- Python 3.9.21, torch 2.8.0+cu128, torchvision 0.23.0, transformers 4.57.3
- Extra packages: qwen-vl-utils 0.0.14, accelerate 1.10.1, sentence-transformers 5.1.2, faster-whisper 1.2.1, ctranslate2 4.9.5, silero-vad 6.3, onnxruntime 1.19.2, scenedetect 0.6.7.1, rank-bm25 0.2.2, snowballstemmer 3.2.1, soundfile 0.13.1, av 15.1.0
- FFmpeg N-130956 (libdav1d AV1 decode, libx264)
- Models: Qwen2.5-VL-3B-Instruct (full bf16, 2 shards, 7.1 GB), faster-whisper-large-v3 (2.9 GB), all-MiniLM-L6-v2 (88 MB); Silero VAD ONNX from the silero-vad package
- The main captioning stage was run in parallel on available GPUs; after the single-GPU constraint was imposed, all later ASR, VAD ablation, feature merge and evaluation used **one GPU only**.

## Completed stages
1. Data verification/normalization: `prepare_data` — 1151 rows, all files present
2. Shot segmentation: 1151/1151 ok, 0 fail, **26,805 shots** (mean 23.29, median 20, max 60; 69 videos at cap 60); PySceneDetect ContentDetector 27/15, PyAV backend for AV1
3. Shot-level visual captions: 1151/1151 videos, 26,805/26,805 shots, **0 parse failures, 0 truncations**; avg 89.9 output tokens; 26,621 shots first attempt, 121 second, 26 third, 37 fourth; Qwen bf16 greedy, max 128 tokens, 7 fields + keywords
4. Audio:
   - VAD/ASR: 1151 ASR JSON files (10 no-audio videos empty; 1027 audio-present with VAD speech; 114 audio-present VAD-silent), faster-whisper large-v3 beam 5, word timestamps, VAD params 0.5/250ms/100ms
   - Fingerprint: 1141 npz (all audio-present), 8 kHz / 2048 / 512, top-5 peaks, forward 1..64 frames, triple (f1, f2/f1, dt), offset histogram; ref index 313,481 postings / 130,897 unique hashes
   - VAD-off ablation: 114 VAD-silent audio-present videos, no-VAD faster-whisper on a fixed first 30 s window → **86/114 non-empty (75.44%)**; VAD-on produces 0 non-empty on those. Full-audio no-VAD was stopped because music-only material caused repetition loops (>4 min/video).
5. Features: `vis_lex`, `vis_dense`, `vis_distinct`, `vis_lex_w1`, `vis_lex_w3`, `aud_lex`, `aud_dense`, `has_speech` flags (artifacts in `cache/features/video_scores.npz`, not tracked in git)
6. Calibration/evaluation

## Final calibrated parameters (`results/params.json`)
- keyword: rho=0.05, theta=0.15 → val candidate recall 99.20%, avg candidates 4.49 (max 26)
- min_hits=15 (val TPR 76.2%, FPR 0.074%, F1 0.865)
- alpha_audio=0.6, delta_fp=0.05 (val mAP 0.9881)
- V+S alpha=0.6; symmetric ablation alpha=0.3, delta=0.2 (separately calibrated on val)
- tau_high=0.1631 (val FPR 0.999%, recall 99.20%); tau_low=0.0000976 (val FPR 1.44%, recall 99.20%); tau_text_high=0.1624. Max-recall plateau tie-break = lowest threshold within FPR budget.

## Main test results (559 queries, 218 references, full gallery ranking)
- **ALL: mAP 0.9715, Top-1 0.9606, Top-3 0.9767, Top-10 0.9946; candidate recall 0.9946; avg candidates 4.905**
- Bootstrap 95% CI: mAP [0.9589, 0.9825], Top-1 [0.9445, 0.9750]
- 633 non-temporal group (test 384): mAP 0.9762, Top-1 0.9661, Top-3 0.9818, Top-10 0.9974
- 300 temporal group (test 175): mAP 0.9612, Top-1 0.9486, Top-3 0.9657, Top-10 0.9886
- Worst type: contrast_150 mAP 0.9294; trim_70pct 0.9483; speed_1_5x 0.9626; speed_0_75x 0.9738; best saturation_50 0.9922, rotate_5 0.9896, h264_crf45 0.9881
- Worst category: music live mAP 0.8382 / Top-1 0.8056; all others 0.957–1.000

## Ablations / analyses
- Evidence channels (test mAP / Top-1): V 0.9771/0.9696; V+S 0.9700/0.9589; V+S+F one-way 0.9715/0.9606; V+S+F symmetric (α=.3,δ=.2) 0.9835/0.9785. At fixed α=.6, δ=.05: symmetric 0.9717 vs one-way 0.9715. **Contrary to chapter prediction, V+S and one-way full did not beat V on test; symmetric separate calibration is highest.** Reported transparently.
- Progressive: keyword filter mAP 0.9715 / Top-10 0.9946 / avg cand 4.905 / recall 0.9946; no filter mAP 0.9574 / Top-10 0.9678 / 218 candidates. Online micro-benchmark (precomputed matrices): filter median 0.12 ms vs no-filter 0.08 ms — filter improves candidate compression and ranking quality, not measured retrieval latency here. Query preprocessing mean: Qwen+frames 46.8 s, ASR 8.5 s per query.
- Field weight sensitivity: w=1 mAP 0.9696; w=2 0.9715; w=3 0.9783.
- Delta sensitivity: mAP rises 0.9700 (δ=0) → 0.9755 (δ=0.3); validation mAP tie plateau picks smallest δ=0.05.
- Fingerprint true-pair hit rate: ALL 77.1%; static 98.4%; temporal 30.3%; speed_1_5x 3.5%, speed_0_75x 3.5%, trim 80.3% (expected from dt/f1 scaling; diagnostic only, formula unchanged).
- Tiers/hallucination flag: true source same_source 556 / non_source 3; FPR@tau_high 1.16%; candidate pending 587 (flagged pending 3); top-1 flag 22/559 (3.94%), top-1 errors covered 15/22 (68.2%), top-1 flag error precision 68.2%; all flagged candidates 949/2742 (34.6%), 940/949 non-source (99.05%).
- Storage: avg 47.17 KB/video (refs 52.13, queries 46.02; compact definition in `results/storage_stats.json`).
- VAD no-VAD: 86/114 (75.44%) non-empty on 30 s windows; VAD-on 0/114.

## Not done / caveats
- Field prompt-design ablation (free / decomposed / CoT) NOT run at full scale: requires 3 extra full-library Qwen passes (~26,805 shots × 3); under the single-GPU-only constraint this was not feasible. `caption_styles.py`, `run_style_ablation.sh`, `aggregate_prompt_ablation.py` are implemented and tested on pilot data.
- External baselines/public datasets not run (own dataset only, per user).
- Report: `results/report.md`; tables/figures all in `results/`.
