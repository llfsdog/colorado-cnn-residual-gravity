#!/usr/bin/env python3
"""Write the experiment review and report from verified complete outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from settings import ROOT, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF


def main():
    assert (ROOT / 'audit/POSTPROCESS_SUCCESS').exists()
    s = json.loads((ROOT / 'outputs/summary.json').read_text())
    c = json.loads((ROOT / 'audit/computation_checks.json').read_text())
    d = pd.read_csv(ROOT / 'outputs/paired_results_2000.csv')
    corr = pd.read_csv(ROOT / 'outputs/correlations.csv')
    overlap_n = sum(x['n'] for x in c['cached_native_production_overlap'])
    overlap_error = max((x['max_error_all_columns'] for x in c['cached_native_production_overlap']), default=None)
    bg = max(x['ggm_baseline']['max_abs'] for x in c['reproduction_checks'])
    br = max(x['rtm_baseline']['max_abs'] for x in c['reproduction_checks'])
    review = {
        'status': 'complete; both conditional scenarios reviewed',
        'n_fixed_paired_stations': len(d),
        'no_result_based_exclusions': True,
        'ggm_baseline_max_error_mGal': bg,
        'rtm_baseline_max_error_mGal': br,
        'native_cached_overlap_rows': overlap_n,
        'native_cached_overlap_max_error_all_columns': overlap_error,
        'original_sources_unchanged': all(c['original_files_unchanged'].values()),
        'scenarios': {},
        'limitations': [
            'Source vertical datum, horizontal frame and epoch remain unconfirmed.',
            'These are conditional sensitivity scenarios, not proven corrections or exhaustive error bounds.',
            'NAVD88 scenario declares an ITRF2008/2010.0 global frame convention.',
            'No CNN/LSC retraining, prediction-error comparison or full-grid restoration was performed.',
            'Spatially structured label changes do not establish whether model rankings change.'
        ]
    }
    rows = []
    parts = []
    for key, name in [('egm96', '假定原始 H 为 EGM96 正高'), ('navd88', '假定原始 H 为 NAVD88 正高')]:
        z = s[key]['delta_residual']
        r = corr.loc[(corr.scenario == key) & (corr.feature == 'H_original'), 'pearson'].item()
        review['scenarios'][key] = dict(
            residual_change=z,
            correlation_with_height=r,
            repeat_same_numerical_computation_needed=False,
            reason='Paired baseline reproduction, row alignment, finite outputs and signed residual identity passed.'
        )
        rows.append(f"| {name} | {z['mean']:+.6f} | {z['sd']:.6f} | {z['rms']:.6f} | {z['p95_abs']:.6f} | {z['max_abs']:.6f} |")
        parts.append(f"| {name} | {s[key]['delta_ggm']['mean']:+.6f} | {s[key]['delta_rtm']['mean']:+.6f} | {z['mean']:+.6f} | {r:+.3f} |")
    (ROOT / 'audit/experiment_review.json').write_text(json.dumps(review, indent=2))
    (ROOT / 'audit/review_navd88.json').write_text(json.dumps({
        'scenario': 'NAVD88 conditional', **review['scenarios']['navd88'],
        'verification': {k:v for k,v in review.items() if k not in ['scenarios','status']}
    }, indent=2))
    paper_diff = c['recomputed_minus_paper_residual_subset']
    text = f"""# 测站高度解释的条件性敏感性对照

状态：**两种情景均已完成，配对计算和复现校验通过。**

本实验沿用既有固定随机子集 2,000 点，没有按新结果剔除测站。原始测站文件只说明高度为平均海面以上正高，不能据此确认它属于 EGM96 或 NAVD88；下列结果均为明确假设下的敏感性检验。原始观测、训练样本、稿件和既有模型结果未被本实验改写。计算设置与来源见 [README](README.md)。

## 完整配对结果

“变化”定义为情景结果减去基准结果，单位为 mGal。基准采用当前存储的 `H + zeta_EIGEN` 作为 GGM 输入、原始 `H` 作为 RTM 输入。严格按 `Δ残差 = −ΔGGM −ΔRTM` 合并，未直接相加两个 RMS。

| 条件性情景 | 残差变化均值 | 标准差 | RMS | 绝对变化的 95% 分位数 | 最大绝对变化 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

标准差描述 2,000 个测站之间的变化幅度，不是置信区间。RMS 包含共同偏移，不能解释为 CNN 或 LSC 测试误差增加量。

| 条件性情景 | ΔGGM 均值 | ΔRTM 均值 | Δ残差均值 | Δ残差与原始 H 的 Pearson r |
|---|---:|---:|---:|---:|
{chr(10).join(parts)}

EGM96 情景以 `H + N_EGM96` 替代原 GGM 高度；RTM 高度不变，其变化严格为零。NAVD88 情景经 GEOID18 得到 NAD83(2011) 椭球高，再转换至明确约定的 ITRF2008、2010.0 历元全球框架，并在全球端采用 WGS84 椭球；RTM 高度同步转换至 MERIT 的 EGM96 高度参考。原始水平坐标保持不变，以隔离高度效应。原始测站的框架和历元并未因此得到确认。

## 对论文问题的含义

1. 原先的 0.18 mGal 仅对应 `N−zeta` 近似的估计，不能作为全部高度基准问题的影响上限。本次明确假设下的直接数值计算给出了更完整的 GGM 与 RTM 联合变化。
2. 变化以整体偏移为主，同时具有空间和高程相关结构；不能仅因为去均值后的幅度较小，就断言 DEM 增益或模型排名不受影响。
3. 本次没有重新训练 CNN/LSC。残差分布的改变、去掉子集训练均值后的 RMS，都不是模型预测精度的验证。若要确认论文关键结论是否稳定，需要固定样本与划分，对关键配置另做成对训练。
4. 当前可确定的写作处理是明确“源文件仅声明 MSL 正高，具体垂直基准未确认”，如实说明实际高度用法，并将本次结果标记为条件性敏感性分析。不能直接把原始高度重新认定为 EGM96 或 NAVD88。

## 核验与实验复盘

- GGM 使用原 GrafLab 程序及 EIGEN-6C4 的 0–2159 阶完整综合。2,000 点基准 GGM 最大复现差为 {bg:.9g} mGal。
- 64 个原高度 RTM 检查点的最大复现差为 {br:.9g} mGal。
- 隔离的 RTM 加速副本仅复用不变插值对象并避免重复扫描整幅网格。8 点试算全部输出列与原程序一致；生产结果另与原程序已完成的 {overlap_n} 行交叉核对，最大逐列差为 {overlap_error}。原程序文件未修改。
- 两种情景均通过行号、高度、有限值、带符号配对恒等式和源文件哈希核验。已经分别复盘，无需重复同一数值计算；需要模型结论验证时，应开展新的成对训练，而不是重复本次积分。
- 原稿实际训练采用 `sample_v2_oldorthoRTM.csv`（MD5 `4c2ff5639965e7c11efacf4c18b365a4`）。本次纯高度效应使用后续可直接复现的 RTM 基准，另记录相对原稿标签的 `delta_vs_paper_*`。两套原有基准在本子集上的残差差异为 SD {paper_diff['sd']:.6f}、最大绝对值 {paper_diff['max_abs']:.6f} mGal，未混入主表的高度效应。
- 原稿固定清洗规则保留本子集中的 {c['n_subset_retained_by_original_paper_cleaning']} 点，其结果另存；主表仍包含完整 2,000 点。既有划分下的诊断仅用于描述标签变化，不构成模型误差比较。

## 结果文件

- [逐点配对数据](outputs/paired_results_2000.csv) 与 [完整数值汇总](outputs/summary.json)。
- [空间和高程诊断图](outputs/height_sensitivity_diagnostic.png)；所有点均展示，共用颜色和坐标范围，无平滑或结果筛选。
- [原稿清洗掩码下的汇总](outputs/summary_original_cleaning.json) 与 [固定划分诊断](outputs/fixed_split_diagnostics.csv)。
- [计算核验](audit/computation_checks.json) 与 [两情景实验复盘](audit/experiment_review.json)。
"""
    (ROOT / 'RESULTS.md').write_text(text)
    (ROOT / 'audit/progress.json').write_text(json.dumps(dict(
        status='complete', n_paired_stations=len(d), scenarios=['egm96','navd88'],
        analysis_passed=True, diagnostic_figure_complete=True,
        experiment_reviews_complete=True, manuscript_modified=False, models_retrained=False
    ), indent=2))
    print('Final report and both experiment reviews written.')


if __name__ == '__main__':
    main()
