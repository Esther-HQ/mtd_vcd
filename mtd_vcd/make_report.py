"""Generate figures and a Chinese markdown report from evaluation outputs."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .common import DATA_DIR, RESULT_DIR, ensure_dirs, read_json

TYPE_LABELS = {
    "h264_crf45": "平台/编码：H.264 CRF45",
    "bright_p30": "亮度 +30%",
    "saturation_50": "饱和度 50%",
    "contrast_150": "对比度 150%",
    "blur_sigma5": "高斯模糊 σ=5",
    "rotate_5": "旋转 5°",
    "watermark_pip": "水印/画中画",
    "speed_1_5x": "时间：1.5× 加速",
    "speed_0_75x": "时间：0.75× 减速",
    "trim_70pct": "时间：裁剪 70%",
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
GROUP_LABELS = {
    "ALL": "全部测试查询",
    "platform_encoding": "平台/编码类",
    "spatial_visual_all": "空间/视觉类（6 类合计）",
    "photometric_quality": "光度/画质（4 类合计）",
    "geometry_overlay": "几何/叠加（2 类合计）",
    "temporal": "时间类（3 类合计）",
    "original_633": "非时间变体（633 组）",
    "temporal_300": "时间变体（300 组）",
}
FIG_TYPE_LABELS = {
    "h264_crf45": "h264_crf45", "bright_p30": "bright +30%", "saturation_50": "saturation 50%",
    "contrast_150": "contrast 150%", "blur_sigma5": "blur sigma5", "rotate_5": "rotate 5deg",
    "watermark_pip": "watermark/pip", "speed_1_5x": "speed 1.5x", "speed_0_75x": "speed 0.75x",
    "trim_70pct": "trim 70%",
}
STATIC_TYPES = ("h264_crf45", "bright_p30", "saturation_50", "contrast_150", "blur_sigma5", "rotate_5", "watermark_pip")
TEMPORAL_TYPES = ("speed_1_5x", "speed_0_75x", "trim_70pct")
GROUPS = ["ALL", "platform_encoding", "spatial_visual_all", "photometric_quality", "geometry_overlay", "temporal",
          "original_633", "temporal_300"]


def read_csv_plain(path: Path):
    txt = Path(path).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(txt.splitlines()))


def fmt_pct(x):
    try:
        return f"{float(x) * 100:.2f}"
    except Exception:
        return str(x)


def fmt_num(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main():
    ensure_dirs()
    manifest = read_csv_plain(DATA_DIR / "canonical_manifest.csv")
    stats = read_json(DATA_DIR / "dataset_stats.json") if (DATA_DIR / "dataset_stats.json").exists() else {}
    main_rows = read_csv_plain(RESULT_DIR / "main_results.csv")
    params = read_json(RESULT_DIR / "params.json")
    tier = read_json(RESULT_DIR / "tier_stats.json")
    ci = read_csv_plain(RESULT_DIR / "main_results_bootstrap_ci.csv") if (RESULT_DIR / "main_results_bootstrap_ci.csv").exists() else []
    abl_ev = read_csv_plain(RESULT_DIR / "ablation_evidence.csv") if (RESULT_DIR / "ablation_evidence.csv").exists() else []
    abl_prog = read_csv_plain(RESULT_DIR / "ablation_progressive.csv") if (RESULT_DIR / "ablation_progressive.csv").exists() else []
    sens = read_csv_plain(RESULT_DIR / "sensitivity_delta.csv") if (RESULT_DIR / "sensitivity_delta.csv").exists() else []
    sens_w = read_csv_plain(RESULT_DIR / "sensitivity_field_weight.csv") if (RESULT_DIR / "sensitivity_field_weight.csv").exists() else []
    prompt_rows = read_csv_plain(RESULT_DIR / "ablation_prompt_styles.csv") if (RESULT_DIR / "ablation_prompt_styles.csv").exists() else []
    eff = read_csv_plain(RESULT_DIR / "efficiency_retrieval.csv") if (RESULT_DIR / "efficiency_retrieval.csv").exists() else []
    prep = read_json(RESULT_DIR / "efficiency_query_preprocessing.json") if (RESULT_DIR / "efficiency_query_preprocessing.json").exists() else {}
    storage = read_json(RESULT_DIR / "storage_stats.json") if (RESULT_DIR / "storage_stats.json").exists() else {}
    vad = read_json(RESULT_DIR / "vad_stats.json") if (RESULT_DIR / "vad_stats.json").exists() else {}
    fp_diag = read_csv_plain(RESULT_DIR / "temporal_fingerprint_diagnostics.csv") if (RESULT_DIR / "temporal_fingerprint_diagnostics.csv").exists() else []

    # ---------------- figures ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        type_rows = [r for r in main_rows if r["scope"] == "all" and r["group"] in TYPE_LABELS]
        if type_rows:
            names = [FIG_TYPE_LABELS.get(r["group"], r["group"]) for r in type_rows]
            maps = [float(r["mAP"]) * 100 for r in type_rows]
            top1 = [float(r["Top1"]) * 100 for r in type_rows]
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(11, 4.8))
            ax.bar(x - 0.2, maps, 0.4, label="mAP (=MRR)")
            ax.bar(x + 0.2, top1, 0.4, label="Top-1")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
            ax.set_ylabel("Percent")
            ax.set_ylim(0, 105)
            ax.set_title("MTD-VCD test performance by variant type")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(RESULT_DIR / "fig_main_by_type.png", dpi=150)
            plt.close(fig)

        if abl_ev:
            names = [r["config"] for r in abl_ev]
            maps = [float(r["test_mAP"]) * 100 for r in abl_ev]
            top1 = [float(r["test_Top1"]) * 100 for r in abl_ev]
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.bar(x - 0.2, maps, 0.4, label="mAP (=MRR)")
            ax.bar(x + 0.2, top1, 0.4, label="Top-1")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Percent")
            ax.set_title("Evidence-channel ablation (test)")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(RESULT_DIR / "fig_ablation_evidence.png", dpi=150)
            plt.close(fig)

        if sens:
            ds = [float(r["delta"]) for r in sens]
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            ax.plot(ds, [float(r["val_mAP"]) * 100 for r in sens], marker="o", label="val mAP")
            ax.plot(ds, [float(r["test_mAP"]) * 100 for r in sens], marker="s", label="test mAP")
            ax.set_xlabel("delta")
            ax.set_ylabel("mAP (%)")
            ax.set_title("Fingerprint calibration strength sensitivity")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(RESULT_DIR / "fig_sensitivity_delta.png", dpi=150)
            plt.close(fig)

        if prompt_rows:
            eng = {"seven": "seven-field", "free": "free-form", "decomposed": "decomposed", "cot": "chain-of-thought"}
            names = [eng.get(r.get("style", ""), r.get("style", "?")) for r in prompt_rows]
            maps = [float(r["test_mAP"]) * 100 for r in prompt_rows]
            top1 = [float(r["test_Top1"]) * 100 for r in prompt_rows]
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            ax.bar(x - 0.2, maps, 0.4, label="mAP (=MRR)")
            ax.bar(x + 0.2, top1, 0.4, label="Top-1")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Percent")
            ax.set_title("Prompt-design ablation (test)")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(RESULT_DIR / "fig_ablation_prompt_styles.png", dpi=150)
            plt.close(fig)
    except Exception as e:
        print("figure generation warning:", e, flush=True)

    # ---------------- markdown ----------------
    L = []
    L.append("# MTD-VCD 自建数据集实验报告（第三章方法实现）\n")
    L.append("本报告由 `mtd_vcd.make_report` 根据实际运行结果自动生成。约定：每个查询只有一个正确源视频，因此单查询 AP = 1/rank，mAP = mean(1/rank)（数值上等于 MRR）；排序在全部 218 条参考视频上计算，初筛漏掉正确源的查询计为排序失败（rank = 218）。\n")

    L.append("## 1. 数据统计与评测协议\n")
    refs = [r for r in manifest if r["role"] == "ref"]
    qs = [r for r in manifest if r["role"] == "query"]
    vc = Counter(r["variant_type"] for r in qs)
    split_q = Counter(r["split"] for r in qs)
    split_r = Counter(r["split"] for r in refs)
    L.append(f"- 参考库：{len(refs)} 条原始视频（验证来源 {split_r.get('val', 0)}，测试来源 {split_r.get('test', 0)}）。")
    L.append(f"- 查询集：{len(qs)} 条 = 633 条已有变体 + 300 条时间变体；其中验证集 {split_q.get('val', 0)} 条、测试集 {split_q.get('test', 0)} 条。")
    L.append("- 变体分布：" + "，".join(f"`{k}` {v}" for k, v in sorted(vc.items())) + "。")
    if stats:
        L.append(f"- 全库总时长约 {stats.get('total_duration_hours', 'N/A')} 小时；无音轨参考 {len(stats.get('no_audio_refs', []))} 条，无音轨查询 {len(stats.get('no_audio_queries', []))} 条。")
    L.append("- 数据按源分层 40/60 划分（seed=42）。参考库在验证与测试阶段均为全部 218 条原视频；参数只在验证集 374 条查询上标定，随后冻结并在测试集 559 条查询上评测一次。\n")

    L.append("## 2. 方法实现与配置\n")
    L.append("| 模块 | 实际配置 |")
    L.append("|---|---|")
    L.append("| 镜头切分 | PySceneDetect ContentDetector，阈值 27，最短镜头 15 帧，每视频最多 60 个镜头，超出按时长合并 |")
    L.append("| 视觉描述 | Qwen2.5-VL-3B-Instruct 完整权重，bf16，权重冻结；三段式提示词，七字段英文 JSON 与 keywords 同次生成；输出上限 128 词元，贪心解码，温度 0；超长时按预设短提示重试 |")
    L.append("| 帧采样 | 每视频总帧数 ≤128，按镜头时长比例分配，每镜头 2–16 帧；像素预算 151,200，长边 ≤448 |")
    L.append("| 语音通道 | Silero VAD（阈值 0.5，最短语音 250 ms，最短静音 100 ms）→ faster-whisper large-v3（beam=5，词级时间戳）→ 按时间重叠归属镜头 |")
    L.append("| 声学指纹 | 8 kHz 单声道，STFT 窗长 2048、帧移 512；每帧前 5 个谱峰；±64 帧配对；编码 `(f1, f2/f1, Δt)`；哈希倒排 + 时间偏移直方图 |")
    L.append("| 文本打分 | 按字段 BM25（k1=1.5，b=0.75；on_screen_text、brand_or_logo 权重 2.0，其余 1.0）；稠密分支 all-MiniLM-L6-v2（截断 128 词元、均值池化、L2 归一化、余弦）；镜头级序列对齐；两分支在候选集上最小—最大归一化后 0.5/0.5 融合 |")
    L.append("| 音频与校准 | 语音文本同法打分，按验证集权重 α 融合；指纹显著命中（峰值/次峰 >3 且命中数超阈值）时 `S_final = S_av·(1+δ)`，未命中不惩罚 |")
    L.append("| 判定与标记 | τ_high 在验证集 FPR≤1% 下最大化召回选点；τ_low 默认 FPR≤5% 下最大化召回；待复核候选中“文本高分 + 指纹未命中 + 辨识性字段不一致”标为幻觉嫌疑 |")
    L.append("| 句向量模型 | `all-MiniLM-L6-v2`（论文未指定名称，沿用工程默认） |")
    L.append("")

    L.append("## 3. 验证集标定结果\n")
    L.append("```json")
    L.append(json.dumps(params, ensure_ascii=False, indent=2))
    L.append("```\n")

    def main_table(title, rows):
        L.append(title + "\n")
        L.append("| 分组 | 查询数 | mAP | Top-1 | Top-3 | Top-10 | 候选召回 | 平均候选数 | 空候选率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["group"] == "ALL" and r.get("scope") in ("original_633", "temporal_300"):
                g = GROUP_LABELS.get(r["scope"], r["scope"])
            else:
                g = GROUP_LABELS.get(r["group"], TYPE_LABELS.get(r["group"], FAMILY_LABELS.get(r["group"], r["group"])))
            L.append(f"| {g} | {r['n_queries']} | {fmt_pct(r['mAP'])} | {fmt_pct(r['Top1'])} | {fmt_pct(r['Top3'])} | {fmt_pct(r['Top10'])} | {fmt_pct(r['candidate_recall'])} | {r['avg_candidates']} | {fmt_pct(r['empty_candidate_rate'])} |")
        L.append("")

    L.append("## 4. 主实验结果（测试集，559 条查询，218 条参考）\n")
    ov = []
    for r in main_rows:
        g = r["group"]
        if g == "ALL" and r["scope"] in ("all", "original_633", "temporal_300"):
            ov.append(r)
        elif r["scope"] == "paper_group" and g in ("platform_encoding", "spatial_visual_all", "photometric_quality", "geometry_overlay", "temporal"):
            ov.append(r)
    # present overall scopes first, then paper groups
    order = {"all": 0, "original_633": 1, "temporal_300": 2, "paper_group": 3}
    ov.sort(key=lambda r: (order.get(r["scope"], 9), r["group"] != "ALL"))
    main_table("### 4.1 总体与分组结果（百分比）", ov)

    type_rows = [r for r in main_rows if r["scope"] == "all" and r["group"] in TYPE_LABELS]
    main_table("### 4.2 按 10 种变体类型（百分比）", type_rows)
    fam_rows = [r for r in main_rows if r["scope"] == "all" and r["group"] in FAMILY_LABELS]
    main_table("### 4.3 按 7 个变体族（百分比）", fam_rows)
    cat_rows = [r for r in main_rows if r["scope"] == "category"]
    main_table("### 4.4 按 12 个内容类别（百分比）", cat_rows)

    if ci:
        L.append("### 4.5 Bootstrap 95% 置信区间\n")
        L.append("| 分组 | 查询数 | mAP | mAP 95%CI | Top-1 | Top-1 95%CI |")
        L.append("|---|---:|---:|---|---:|---|")
        type_ci = [r for r in ci if r["group"] in TYPE_LABELS]
        rest_ci = [r for r in ci if r["group"] not in TYPE_LABELS]
        for r in rest_ci + type_ci:
            L.append(f"| {GROUP_LABELS.get(r['group'], TYPE_LABELS.get(r['group'], r['group']))} | {r['n_queries']} | {fmt_pct(r['mAP'])} | [{fmt_pct(r['mAP_ci_low'])}, {fmt_pct(r['mAP_ci_high'])}] | {fmt_pct(r['Top1'])} | [{fmt_pct(r['Top1_ci_low'])}, {fmt_pct(r['Top1_ci_high'])}] |")
        L.append("")

    L.append("## 5. 检索效率与存储\n")
    if eff:
        L.append("| 检索配置 | 查询数 | 一阶段耗时中位数 (ms) | 二阶段耗时中位数 (ms) | 总耗时中位数 (ms) | 总耗时 P95 (ms) | 平均候选数 | 候选数中位数 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in eff:
            L.append(f"| {r['config']} | {r['n_queries']} | {r['stage1_ms_median']} | {r['stage2_ms_median']} | {r['total_ms_median']} | {r['total_ms_p95']} | {r['avg_candidates']} | {r['median_candidates']} |")
        L.append("")
        L.append("说明：上表为在线检索耗时（查询特征已提取），一阶段为关键字倒排筛选，二阶段为候选集分数融合、指纹命中查询与排序；不包含查询视频的切镜、Qwen 描述、VAD/ASR 与指纹提取。\n")
    if prep:
        L.append("- 查询预处理耗时（单条视频）：镜头切分与 Qwen 描述 " + json.dumps(prep.get("caption_frame_extract_and_qwen", {}), ensure_ascii=False) + "；音频提取/VAD/ASR " + json.dumps(prep.get("audio_extract_vad_asr", {}), ensure_ascii=False) + "。")
        L.append("- 上述为离线逐条处理实测值，受 3 卡并行与共享 CPU 影响；端到端单查询总耗时 = 预处理 + 在线检索。\n")
    if storage:
        L.append("| 角色 | 视频数 | 平均单视频存储 (KB) | 中位数 (KB) | 合计 (GB) |")
        L.append("|---|---:|---:|---:|---:|")
        for role, v in storage.get("by_role", {}).items():
            L.append(f"| {role} | {v['n']} | {v['avg_kb']} | {v['median_kb']} | {v['total_gb']} |")
        L.append("")
        L.append("存储口径：" + storage.get("per_video_definition", "") + "。\n")

    L.append("## 6. 三档判定与幻觉嫌疑标记（测试集）\n")
    L.append("```json")
    L.append(json.dumps(tier, ensure_ascii=False, indent=2))
    L.append("```\n")
    L.append("说明：幻觉嫌疑标记按 3.5.3 的三条同时成立条件（文本得分 ≥ τ_text_high、指纹未显著命中、辨识性字段无词法支持）作用于候选，不要求候选必须落在待复核档，也不改变排序和分档。`top1_fp_flag_coverage` 为 Top-1 错误中被标记覆盖的比例，`top1_flag_precision_as_error` 为被标记 Top-1 中实际错误的比例，`flag_rate_among_pending_candidates` 仍单独报告待复核候选中的标记比例。\n")

    if abl_ev:
        L.append("## 7. 证据通道消融（测试集）\n")
        L.append("| 配置 | α | δ | mAP | Top-1 | Top-3 | Top-10 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in abl_ev:
            L.append(f"| {r['config']} | {r['alpha']} | {r['delta']} | {fmt_pct(r['test_mAP'])} | {fmt_pct(r['test_Top1'])} | {fmt_pct(r['test_Top3'])} | {fmt_pct(r['test_Top10'])} |")
        L.append("")
        by_cfg = {r["config"]: r for r in abl_ev}
        v_row = by_cfg.get("V (visual text only)")
        vs_row = by_cfg.get("V+S (visual + speech text)")
        full_row = by_cfg.get("V+S+F one-way (full)")
        sym_row = by_cfg.get("V+S+F symmetric")
        if v_row and vs_row and full_row and sym_row:
            L.append("实测说明：")
            L.append(f"- 与论文预期不同，本轮在独立测试集上 V+S（{fmt_pct(vs_row['test_mAP'])}）与完整单向 V+S+F（{fmt_pct(full_row['test_mAP'])}）并未超过仅视觉文本 V（{fmt_pct(v_row['test_mAP'])}）；V 在验证集 mAP 也低于 V+S（见标定网格），说明语音文本权重在验证集上带来的提升未能泛化到测试集。")
            L.append(f"- 对称校准按同一标定流程单独在验证集选择 α={sym_row['alpha']}, δ={sym_row['delta']}，测试 mAP 为 {fmt_pct(sym_row['test_mAP'])}，高于单向主配置；固定同一 α=0.6、δ=0.05 时两者分别为 97.17% 与 97.15%（仅差 0.02 个百分点）。因此本数据上不能支持“单向校准优于对称校准”的结论，差异主要来自验证集标定的 (α, δ) 组合。")
            L.append("")
    if vad:
        L.append("### 7.1 VAD 与静音幻觉统计\n")
        L.append("```json")
        L.append(json.dumps(vad, ensure_ascii=False, indent=2))
        L.append("```\n")
    if abl_prog:
        L.append("## 8. 渐进式结构消融（测试集）\n")
        L.append("| 配置 | mAP | Top-1 | Top-3 | Top-10 | 平均候选数 | 候选数中位数 | 候选召回 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in abl_prog:
            L.append(f"| {r['config']} | {fmt_pct(r['test_mAP'])} | {fmt_pct(r['test_Top1'])} | {fmt_pct(r['test_Top3'])} | {fmt_pct(r['test_Top10'])} | {r['test_avg_candidates']} | {r['test_median_candidates']} | {fmt_pct(r['test_candidate_recall'])} |")
        L.append("")
        L.append("实测说明：关键字筛选将平均候选数由 218 压缩到 4.91（候选召回 99.46%），测试 mAP 由 95.74% 升至 97.15%、Top-10 由 96.78% 升至 99.46%（候选内最小—最大归一化与少候选排序改变了分数）。在线检索微基准中全库重排反而略快，因为本实现第二级基于离线预计算结果矩阵、候选打分向量化，关键字筛选的阶段一哈希查找成为额外开销；因此本数据上的渐进式收益主要体现在候选压缩和排序质量，而非毫秒级检索延迟。")
        L.append("")
    if sens_w:
        L.append("## 9. 辨识字段权重敏感性\n")
        L.append("| 辨识字段权重 | α | δ | 验证 mAP | 测试 mAP | 测试 Top-1 | 测试 Top-3 | 测试 Top-10 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sens_w:
            L.append(f"| {r['distinct_weight']} | {r['alpha']} | {r['delta']} | {fmt_pct(r['val_mAP'])} | {fmt_pct(r['test_mAP'])} | {fmt_pct(r['test_Top1'])} | {fmt_pct(r['test_Top3'])} | {fmt_pct(r['test_Top10'])} |")
        L.append("")
    if sens:
        L.append("## 10. 指纹校准强度 δ 敏感性\n")
        L.append("| δ | 验证 mAP | 验证 Top-1 | 测试 mAP | 测试 Top-1 |")
        L.append("|---:|---:|---:|---:|---:|")
        for r in sens:
            L.append(f"| {r['delta']} | {fmt_pct(r['val_mAP'])} | {fmt_pct(r['val_Top1'])} | {fmt_pct(r['test_mAP'])} | {fmt_pct(r['test_Top1'])} |")
        L.append("")
    if prompt_rows:
        L.append("## 11. 字段提示设计消融（测试集）\n")
        L.append("| 提示设计 | 验证 mAP | 测试 mAP | 测试 Top-1 | 测试 Top-3 | 测试 Top-10 | 平均输出词元 | 解析失败率 | 截断率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in prompt_rows:
            L.append(f"| {r['style_label']} | {fmt_pct(r.get('val_mAP', ''))} | {fmt_pct(r['test_mAP'])} | {fmt_pct(r['test_Top1'])} | {fmt_pct(r['test_Top3'])} | {fmt_pct(r['test_Top10'])} | {r.get('avg_output_tokens', '')} | {fmt_pct(r.get('parse_fail_rate', ''))} | {fmt_pct(r.get('trunc_rate', ''))} |")
        L.append("")
    if fp_diag:
        L.append("## 12. 时间变体与声学指纹诊断（测试集真实源对）\n")
        L.append("| 分组 | 查询数 | 指纹命中率 | 峰值中位数 | 峰值≥阈值比例 | 峰值/次峰>3 比例 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in fp_diag:
            L.append(f"| {TYPE_LABELS.get(r['group'], r['group'])} | {r['n_queries']} | {fmt_pct(r['fp_hit_rate_true_pair'])} | {r['peak_median']} | {fmt_pct(r['peak_ge_min_hits_rate'])} | {fmt_pct(r['ratio_gt3_rate'])} |")
        L.append("")

    L.append("## 13. 实现说明与局限\n")
    L.append("- 视觉描述模型按论文使用 Qwen2.5-VL-3B-Instruct 完整 bf16 权重，冻结参数；旧 Windows 骨架中的 4-bit 配置已弃用。")
    L.append("- 句向量模型论文未点名，采用 `all-MiniLM-L6-v2`（最大长度 128）；更换句向量模型可能改变稠密分支结果。")
    L.append("- 镜头切分使用 PySceneDetect ContentDetector；AV1 参考视频经 PyAV/libdav1d 解码。")
    L.append("- 指纹对整条音轨提取，非语音段不生成转写文本；论文的 `(f1, f2/f1, Δt)` 编码中 f1 与 Δt 未做变速尺度归一化，因此均匀变速下指纹可能失配，具体见第 12 节及 `speed_*` 分组。")
    L.append("- 在线耗时基于离线预计算的查询×参考特征矩阵再做候选打分；查询视频的切镜、Qwen 描述与 ASR 耗时另列，未计入在线检索延迟。")
    L.append("- 外部对比方法（SVD、CC_WEB_VIDEO、FIVR-200K 及 14 个文献方法）未在本地重跑；本报告只覆盖自有 218 参考 + 933 查询数据上的 MTD-VCD 主结果与内部消融。")
    if not prompt_rows:
        L.append("- 字段提示设计消融（自由描述/分解式/思维链式）需要额外 3 轮全库 Qwen 视觉描述生成（约 26805 镜头 × 3）；受后续“仅限一张 GPU”的资源约束未在本轮完成，代码与运行脚本（`caption_styles.py`、`run_style_ablation.sh`）已提供。")
    L.append("- 三档阈值中 τ_high 按论文 FPR≤1% 最大化召回；τ_low 论文未给准则，采用验证集 FPR≤5% 最大化召回；在最大召回平台上取满足 FPR 约束的最低阈值（最接近给定 FPR 预算的 ROC 点），详见 `params.json`。")
    L.append("- VAD 关闭消融中，对 VAD 判定为无语音的有音轨视频，使用相同 faster-whisper large-v3 权重在**前 30 秒固定窗口**且不启用 VAD 的条件下识别；采用固定窗口是为在单 GPU 约束下避免纯音乐视频上的重复解码循环，指标仍为识别输出非空的比例。")
    L.append("- 实验后半程按用户要求仅使用一张 GPU（GPU 0）运行。")
    (RESULT_DIR / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", RESULT_DIR / "report.md", flush=True)


if __name__ == "__main__":
    main()
