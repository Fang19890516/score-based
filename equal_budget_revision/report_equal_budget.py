#!/usr/bin/env python3
"""Write result-driven notes after the complete equal-budget SIPF study.

This reporter consumes executed metrics only. It neither selects a different
allocation nor produces additional figures. All percentage changes are derived
from the predeclared case aggregation, and negative changes mean lower error.

Usage::

    python report_equal_budget.py --results ../results --out ../report
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ('ou1d', 'ou2d', 'rayleigh', 'bouc_wen')
MODEL_NAMES = {'ou1d': '1D OU', 'ou2d': '2D OU', 'rayleigh': 'Rayleigh', 'bouc_wen': 'Bouc–Wen'}
METHODS = ('conventional', 'peak_tail', 'sipf')
METHOD_NAMES = {'conventional': 'PF', 'peak_tail': 'PT', 'sipf': 'SIPF'}
ERRORS = ('E_p', 'E_logp')
BUDGETS = (30000, 50000, 100000)
FRACTIONS = (.2, .5, .8)
DEFAULT_GITHUB = 'https://github.com/Fang19890516/score-based/tree/codex/sipf-numerical-results-20261208/equal_budget_revision'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gm(values):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('Geometric means require finite positive executed errors')
    return float(np.exp(np.log(a).mean()))


def change(before, after):
    return float(100 * (float(after) / float(before) - 1))


def fmt(value):
    return f'{float(value):.4g}'


def pct(value):
    return f'{float(value):+.1f}%'


def texnum(value):
    mantissa, exponent = f'{float(value):.3e}'.split('e')
    return rf'\({mantissa}\times 10^{{{int(exponent)}}}\)'


def texpct(value):
    return f'{float(value):+.1f}' + r'\%'


def zh_direction(value):
    if abs(value) < .05:
        return '基本不变（变化小于 0.05%）'
    return ('降低 ' if value < 0 else '增加 ') + f'{abs(value):.1f}%'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def validate_inputs(results):
    results = Path(results)
    paths = {name: results / name for name in ('metrics.csv', 'case_means.csv', 'selection.json', 'summary.json')}
    selection = json.loads(paths['selection.json'].read_text())
    summary = json.loads(paths['summary.json'].read_text())
    if not selection.get('production_selection_eligible') or not summary.get('production_selection_eligible'):
        raise ValueError('Reports require the complete production sweep')
    if not summary.get('complete_for_declared_scope'):
        raise ValueError('Study summary does not certify completeness')
    raw = pd.read_csv(paths['metrics.csv'])
    means = pd.read_csv(paths['case_means.csv'])
    if len(raw) != 2160 or len(means) != 720:
        raise ValueError('Expected 2160 run errors and 720 repeated-case means')
    run_keys = ['model', 'case', 'repeat', 'method', 'budget', 'is_fraction']
    case_keys = ['model', 'case', 'method', 'budget', 'is_fraction']
    if raw.duplicated(run_keys).any() or means.duplicated(case_keys).any():
        raise ValueError('Duplicate executed observations')
    if set(raw.model) != set(MODELS) or set(raw.method) != set(METHODS):
        raise ValueError('Unexpected model or comparator')
    if not (raw.Npf + raw.Nis == raw.budget).all() or not (raw.Ntotal == raw.budget).all():
        raise ValueError('Unequal used-sample budgets')
    if not np.isfinite(raw[list(ERRORS)].to_numpy()).all() or (raw[list(ERRORS)] <= 0).any().any():
        raise ValueError('Invalid numerical errors')
    regrouped = raw.groupby(case_keys, as_index=False).agg(
        E_p=('E_p', 'mean'), E_logp=('E_logp', 'mean'), repeats=('repeat', 'nunique'))
    paired = means.merge(regrouped, on=case_keys, suffixes=('_saved', '_recomputed'), validate='one_to_one')
    if len(paired) != 720 or not paired.repeats.eq(3).all():
        raise ValueError('Every case must have three repeats')
    for error in ERRORS:
        if not np.allclose(paired[error + '_saved'], paired[error + '_recomputed'], rtol=1e-12, atol=1e-15):
            raise ValueError('Saved case means do not reproduce executed run errors')
    for model in MODELS:
        if set(means.loc[means.model == model, 'case']) != set(range(12)):
            raise ValueError('Missing parameter case')
        for budget in BUDGETS:
            for method in METHODS:
                for fraction in FRACTIONS if method == 'sipf' else (0.,):
                    block = raw[(raw.model == model) & (raw.budget == budget)
                                & (raw.method == method) & np.isclose(raw.is_fraction, fraction)]
                    if len(block) != 36 or not block.groupby('case')['repeat'].apply(lambda v: set(v) == {0, 1, 2}).all():
                        raise ValueError('Incomplete method/budget/allocation block')
                    nis = int(round(budget * fraction)) if method == 'sipf' else 0
                    if not block.Nis.eq(nis).all() or not block.Npf.eq(budget - nis).all():
                        raise ValueError('Invalid PF/IS allocation')
    configs = []
    for budget in BUDGETS:
        for fraction in FRACTIONS:
            part = means[(means.method == 'sipf') & (means.budget == budget)
                         & np.isclose(means.is_fraction, fraction)]
            if len(part) != 48:
                raise ValueError('Incomplete SIPF allocation')
            configs.append(dict(budget=budget, is_fraction=fraction,
                Npf=budget-int(round(budget*fraction)), Nis=int(round(budget*fraction)),
                score=gm(part[list(ERRORS)].to_numpy()), geomean_E_p=gm(part.E_p),
                geomean_E_logp=gm(part.E_logp)))
    configs.sort(key=lambda v: (v['score'], v['budget'], v['is_fraction']))
    best = selection['best_configuration']
    reconstructed = configs[0]
    if best['budget'] != reconstructed['budget'] or not np.isclose(best['is_fraction'], reconstructed['is_fraction']):
        raise ValueError('Reporter refuses to alter the globally selected configuration')
    for item in configs:
        match = next((v for v in selection['ranked_configurations']
                      if v['budget'] == item['budget'] and np.isclose(v['is_fraction'], item['is_fraction'])), None)
        if match is None or not np.isclose(match['score'], item['score'], rtol=1e-10, atol=0):
            raise ValueError('Selection score is inconsistent with executed case means')
    if not np.isclose(summary['best_configuration']['score'], best['score'], rtol=1e-10, atol=0):
        raise ValueError('Summary and selection disagree')
    return raw, means, configs, best, {name: file_hash(path) for name, path in paths.items()}


def effect_rows(configs, dimension):
    lookup = {(v['budget'], v['is_fraction']): v for v in configs}
    rows = []
    if dimension == 'fraction':
        transitions = [(b, a, z) for b in BUDGETS for a, z in ((.2, .5), (.5, .8), (.2, .8))]
        for budget, before, after in transitions:
            a, z = lookup[(budget, before)], lookup[(budget, after)]
            row = dict(budget=budget, before_is_fraction=before, after_is_fraction=after)
            row.update({key + '_change_percent': change(a[key], z[key])
                        for key in ('score', 'geomean_E_p', 'geomean_E_logp')})
            rows.append(row)
    elif dimension == 'budget':
        transitions = [(r, a, z) for r in FRACTIONS for a, z in ((30000, 50000), (50000, 100000), (30000, 100000))]
        for fraction, before, after in transitions:
            a, z = lookup[(before, fraction)], lookup[(after, fraction)]
            row = dict(is_fraction=fraction, before_budget=before, after_budget=after)
            row.update({key + '_change_percent': change(a[key], z[key])
                        for key in ('score', 'geomean_E_p', 'geomean_E_logp')})
            rows.append(row)
    else:
        raise ValueError(dimension)
    return rows


def selected_statistics(raw, means, best):
    budget, fraction = best['budget'], best['is_fraction']
    selected = means[(means.budget == budget) & ((means.method != 'sipf') | np.isclose(means.is_fraction, fraction))]
    medians, comparisons = [], []
    for model in MODELS:
        part = selected[selected.model == model]
        for method in METHODS:
            sub = part[part.method == method]
            medians.append(dict(model=model, method=method, cases=len(sub),
                median_E_p=float(sub.E_p.median()), median_E_logp=float(sub.E_logp.median())))
        for baseline in ('conventional', 'peak_tail'):
            pair = part[part.method == 'sipf'].merge(part[part.method == baseline], on=['model', 'case'], suffixes=('_sipf', '_baseline'))
            for error in ERRORS:
                relative = 1 - pair[error + '_sipf'] / pair[error + '_baseline']
                comparisons.append(dict(model=model, baseline=baseline, metric=error, cases=len(pair),
                    median_paired_reduction_percent=float(100*np.median(relative)),
                    wins=int((relative > 0).sum()), ties=int((relative == 0).sum())))
    ess = []
    for budget in BUDGETS:
        for fraction in FRACTIONS:
            part = raw[(raw.method == 'sipf') & (raw.budget == budget) & np.isclose(raw.is_fraction, fraction)]
            ess.append(dict(budget=budget, is_fraction=fraction, nominal_IS_count=int(round(budget*fraction)),
                median_ESS=float(part.ESS.median()), median_ESS_ratio=float(part.ESS_ratio.median()),
                min_ESS_ratio=float(part.ESS_ratio.min()), max_ESS_ratio=float(part.ESS_ratio.max())))
    return selected, medians, comparisons, ess


def write_notes(results, out, github_url=DEFAULT_GITHUB):
    raw, means, configs, best, source_hashes = validate_inputs(results)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fraction_effects = effect_rows(configs, 'fraction')
    budget_effects = effect_rows(configs, 'budget')
    selected, medians, comparisons, ess = selected_statistics(raw, means, best)
    config_sorted = sorted(configs, key=lambda x: (x['budget'], x['is_fraction']))
    B, r = int(best['budget']), float(best['is_fraction'])
    Npf, Nis = B-int(round(B*r)), int(round(B*r))
    config_rows = [[f"{v['budget']:,}", f"{v['is_fraction']:.0%}", fmt(v['score']),
                    fmt(v['geomean_E_p']), fmt(v['geomean_E_logp'])] for v in config_sorted]
    fraction_rows = [[f"{v['budget']:,}", f"{v['before_is_fraction']:.0%}→{v['after_is_fraction']:.0%}",
                      pct(v['score_change_percent']), pct(v['geomean_E_p_change_percent']),
                      pct(v['geomean_E_logp_change_percent'])] for v in fraction_effects]
    budget_rows = [[f"{v['is_fraction']:.0%}", f"{v['before_budget']:,}→{v['after_budget']:,}",
                   pct(v['score_change_percent']), pct(v['geomean_E_p_change_percent']),
                   pct(v['geomean_E_logp_change_percent'])] for v in budget_effects if v['before_budget'] == 30000 and v['after_budget'] == 100000]
    median_lookup = {(v['model'], v['method']): v for v in medians}
    median_rows = [[MODEL_NAMES[m]] + [fmt(median_lookup[(m, method)][key])
                   for key in ('median_E_p', 'median_E_logp') for method in METHODS] for m in MODELS]
    comparison_lookup = {(v['model'], v['baseline'], v['metric']): v for v in comparisons}
    compare_rows = []
    for model in MODELS:
        for baseline in ('conventional', 'peak_tail'):
            ep = comparison_lookup[(model, baseline, 'E_p')]
            el = comparison_lookup[(model, baseline, 'E_logp')]
            compare_rows.append([MODEL_NAMES[model], METHOD_NAMES[baseline],
                pct(ep['median_paired_reduction_percent']), f"{ep['wins']}/12",
                pct(el['median_paired_reduction_percent']), f"{el['wins']}/12"])
    paragraphs = []
    for budget in BUDGETS:
        v = next(x for x in fraction_effects if x['budget'] == budget and x['before_is_fraction'] == .2 and x['after_is_fraction'] == .8)
        paragraphs.append(f"在总点数 {budget:,} 下，IS 占比从 20% 提高至 80% 时，几何平均 PDF 误差{zh_direction(v['geomean_E_p_change_percent'])}，"
                          f"几何平均 log-PDF 误差{zh_direction(v['geomean_E_logp_change_percent'])}，综合指标 J {zh_direction(v['score_change_percent'])}。")
    zh = [
        '# 等点数比较与 IS 占比分析', '',
        f'完整的九组扫描选择总点数 **{B:,}**、IS 占比 **{r:.0%}**，其 SIPF 综合指标 J={fmt(best["score"])} 为已测配置中的最小值。'
        f'PF 和 PT 各使用 {B:,} 个物理粒子；SIPF 使用 {Npf:,} 个 PT 物理粒子和 {Nis:,} 条 IS 路径。'
        '该配置统一用于四个算例和两个误差指标的最终箱线图。', '',
        '每个箱体包含 12 个参数工况的误差均值，每个工况先对三次重复取平均。选择指标为全部 48 个工况的 PDF 与 log-PDF 误差均值的等权几何平均。'
        '它选择 SIPF 的全局分配方案，不保证 SIPF 在每个工况或每个指标上均优于 PF 或 PT。', '',
        '## 九组配置', '',
        '表中 E_p 和 E_logp 均为 48 个工况均值的几何平均；数值越小越好。', '',
        table(['总点数 B', 'IS 占比', 'J', '几何平均 E_p', '几何平均 E_logp'], config_rows), '',
        '## IS 占比的影响', '', *[p + '\n' for p in paragraphs],
        '下表为相邻占比及 20%→80% 的相对变化，负值表示误差降低。', '',
        table(['总点数 B', 'IS 变化', 'J 变化', 'E_p 变化', 'E_logp 变化'], fraction_rows), '',
        '提高 IS 比例同时减少了物理 PF 粒子数，因此需要结合两个误差指标判断分配效果。'
        '重要性权重的有效样本量与名义 IS 点数不同；代码保留每次运行的 ESS，ESS 仅用于诊断，没有增加 IS-only 比较方法。', '',
        '## 总点数的影响', '',
        '以下变化固定 IS 占比，将总点数从 30,000 增加至 100,000。', '',
        table(['IS 占比', '总点数变化', 'J 变化', 'E_p 变化', 'E_logp 变化'], budget_rows), '',
        '## 最终配置下的方法比较', '',
        '下表为每个算例 12 个工况均值的中位数；该表与图中箱体的黑色中位线一致。', '',
        table(['算例', 'PF E_p', 'PT E_p', 'SIPF E_p', 'PF E_logp', 'PT E_logp', 'SIPF E_logp'], median_rows), '',
        '配对降幅定义为每个工况 100×(1−SIPF 误差/基线误差)，再对 12 个工况取中位数。正值表示 SIPF 误差更低；胜出数为严格误差更低的工况数。', '',
        table(['算例', '基线', 'E_p 配对降幅中位数', 'E_p 胜出数', 'E_logp 配对降幅中位数', 'E_logp 胜出数'], compare_rows), '',
        'OU 两个算例使用解析高斯密度作参考；Rayleigh 和 Bouc–Wen 各工况使用独立的 1,000,000 条 MCS 轨迹 KDE 作参考。'
        '参考密度没有列为比较方法。Bouc–Wen 的误差由完整三维联合密度计算。', '',
        '最终仅展示 fig_equal_budget_best.pdf。以上最优分配限于本次九组配置、固定模型参数工况和评价定义，不能外推为任意问题的最优比例。'
        '相同点数预算表示每个估计器使用的样本数相同，不代表计算时间或内存相同。', '',
        f'[完整参数、实现与复现步骤]({github_url})。完整数据同时保留所有配置，不只保留最终选中的结果。', ''
    ]
    (out/'result-analysis.md').write_text('\n'.join(zh), encoding='utf-8')

    tex = [
        r'\section{Equal-budget numerical comparison}', r'\label{sec:equal-budget-results}', '',
        'We compare conventional probability flow (PF), peak--tail probability flow (PT), and SIPF under a common sample budget. '
        'The complete study contains four models, twelve parameter cases per model, and three repeats per case. '
        'The OU examples use analytical transient Gaussian densities as references; the Rayleigh and Bouc--Wen examples '
        'use independent KDE reconstructions from one million MCS trajectories per parameter case. References are not included as compared estimators. '
        'The Bouc--Wen errors are computed from the full three-dimensional joint density.', '',
        r'For each total budget $B\in\{30{,}000,50{,}000,100{,}000\}$, PF and PT each use $B$ physical particles. '
        r'SIPF allocates $(1-r)B$ particles to its physical branch and $rB$ independent trajectories to its importance-sampled branch, '
        r'with $r\in\{0.2,0.5,0.8\}$. The three run-level errors are first averaged within each parameter case. '
        r'One common allocation is then selected by minimizing',
        r'\begin{equation}',
        r'J(B,r)=\exp\!\left[\frac{1}{96}\sum_{c=1}^{48}\left(\log\overline E_{p,c}^{\mathrm{SIPF}}+\log\overline E_{\log p,c}^{\mathrm{SIPF}}\right)\right].',
        r'\end{equation}',
        'Thus, models, parameter cases, and the two error metrics receive equal weights. All nine allocations were completed before selection.', '',
        r'\begin{table}[t]', r'\centering', r'\caption{Complete SIPF allocation scan. Geometric means are computed over the 48 repeated-case means. Lower values indicate smaller errors.}',
        r'\label{tab:allocation-scan}', r'\begin{tabular}{rrrrr}', r'\hline',
        r'$B$ & $r$ & $J$ & $\operatorname{GM}(\overline E_p)$ & $\operatorname{GM}(\overline E_{\log p})$ \\', r'\hline'
    ]
    for v in config_sorted:
        tex.append(f"{v['budget']:,} & {v['is_fraction']:.0%}".replace('%', r'\%')
                   + ' & ' + ' & '.join(texnum(v[k]) for k in ('score', 'geomean_E_p', 'geomean_E_logp')) + r' \\')
    tex += [r'\hline', r'\end{tabular}', r'\end{table}', '',
        f"The selected allocation is $B={B:,}$ and $r={r:g}$, with $J={best['score']:.5g}$. "
        f'PF and PT each use {B:,} particles, while SIPF uses {Npf:,} physical particles and {Nis:,} importance-sampled trajectories. '
        r'Figure~\ref{fig:equal-budget-best} uses this same allocation in every panel; each box summarizes the twelve case means rather than individual repeats.', '']
    for budget in BUDGETS:
        v = next(x for x in fraction_effects if x['budget'] == budget and x['before_is_fraction'] == .2 and x['after_is_fraction'] == .8)
        tex.append(f"At $B={budget:,}$, increasing the IS fraction from $0.2$ to $0.8$ changes the geometric-mean PDF and log-PDF errors by "
                   + texpct(v['geomean_E_p_change_percent']) + ' and ' + texpct(v['geomean_E_logp_change_percent'])
                   + ', respectively, and changes $J$ by ' + texpct(v['score_change_percent']) + '. '
                   'Negative changes denote error reductions.')
    tex += ['',
        'The allocation affects both branches: increasing the IS fraction adds weighted auxiliary trajectories while reducing the physical ensemble. '
        'Consequently, the observed PDF and log-PDF changes must be assessed jointly. The selected fraction is optimal only within the tested grid and fixed evaluation protocol.', '',
        r'\begin{table*}[t]', r'\centering', r'\caption{Median errors across the twelve parameter-case means at the selected allocation. Each case mean averages three repeats.}',
        r'\label{tab:equal-budget-medians}', r'\begin{tabular}{lrrrrrr}', r'\hline',
        r'Model & PF $E_p$ & PT $E_p$ & SIPF $E_p$ & PF $E_{\log p}$ & PT $E_{\log p}$ & SIPF $E_{\log p}$ \\', r'\hline'
    ]
    for model in MODELS:
        label = MODEL_NAMES[model].replace('–', '--')
        tex.append(label + ' & ' + ' & '.join(texnum(median_lookup[(model, method)][key])
                   for key in ('median_E_p', 'median_E_logp') for method in METHODS) + r' \\')
    tex += [r'\hline', r'\end{tabular}', r'\end{table*}', '',
        'The comparisons retain any trade-offs between central PDF accuracy and log-density accuracy. '
        'For each model and metric, paired improvements are evaluated case by case rather than inferred from the ratio of displayed medians. ', '']
    for model in MODELS:
        label = MODEL_NAMES[model].replace('–', '--')
        for baseline in ('conventional', 'peak_tail'):
            ep = comparison_lookup[(model, baseline, 'E_p')]
            el = comparison_lookup[(model, baseline, 'E_logp')]
            tex.append(f"For {label}, SIPF has lower PDF and log-PDF errors than {METHOD_NAMES[baseline]} in {ep['wins']}/12 and {el['wins']}/12 cases, respectively. "
                       'The corresponding median paired reductions are ' + texpct(ep['median_paired_reduction_percent']) + ' and '
                       + texpct(el['median_paired_reduction_percent']) + '.')
    tex += ['', r'\begin{figure*}[t]', r'\centering',
        r'\includegraphics[width=\textwidth]{fig_equal_budget_best.pdf}',
        r'\caption{Equal-budget errors at the single globally selected allocation. Rows show 1D OU, 2D OU, Rayleigh, and Bouc--Wen; columns show the relative PDF error and global log-PDF RMSE. '
        r'Boxes span the first and third quartiles of twelve case means, black lines mark medians, whiskers follow the 1.5-IQR rule, and hollow circles indicate outliers. '
        r'Each case mean averages three repeats. Panel-specific linear scales preserve the actual quartiles and include every case.}',
        r'\label{fig:equal-budget-best}', r'\end{figure*}', '',
        'Equal sample counts do not imply equal computational cost. The reported comparison concerns the number of samples used by each density estimator; '
        'it does not establish an equal-runtime advantage. Full parameter arrays, implementation settings, seeds, all nine allocation results, and reproduction instructions are provided in the accompanying code: ',
        r'\url{' + github_url + '}.', ''
    ]
    (out/'result_notes.tex').write_text('\n'.join(tex), encoding='utf-8')
    pd.DataFrame(config_sorted).to_csv(out/'all_configurations.csv', index=False)
    pd.DataFrame(fraction_effects).to_csv(out/'fraction_effects.csv', index=False)
    pd.DataFrame(budget_effects).to_csv(out/'budget_effects.csv', index=False)
    pd.DataFrame(medians).to_csv(out/'selected_medians.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out/'selected_paired_comparisons.csv', index=False)
    pd.DataFrame(ess).to_csv(out/'IS_ESS_diagnostics.csv', index=False)
    report = dict(best_configuration=best, source_sha256=source_hashes,
        observed_rows=dict(run_errors=len(raw), repeated_case_means=len(means), configurations=len(configs)),
        selection_preserved=True, selected_global_B=B, selected_global_IS_fraction=r,
        PF_and_PT_count=B, SIPF_physical_count=Npf, SIPF_IS_count=Nis,
        figure='fig_equal_budget_best.pdf', additional_figures_generated=0,
        percentage_convention='100*(after/before-1); negative means error reduction',
        paired_reduction_convention='median across cases of 100*(1-SIPF/baseline); positive means SIPF improvement',
        configurations=config_sorted, fraction_effects=fraction_effects, budget_effects=budget_effects,
        selected_medians=medians, selected_paired_comparisons=comparisons,
        auxiliary_diagnostics=ess, github_url=github_url)
    (out/'report_summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(output_dir=str(out), best_configuration=best,
        report='result-analysis.md', tex='result_notes.tex', additional_figures_generated=0), ensure_ascii=False))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--github-url', default=DEFAULT_GITHUB)
    args = parser.parse_args(argv)
    write_notes(args.results, args.out, args.github_url)


if __name__ == '__main__':
    main()
