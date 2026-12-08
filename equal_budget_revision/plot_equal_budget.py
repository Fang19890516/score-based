#!/usr/bin/env python3
"""Render the one globally selected equal-budget comparison.

The plot consumes executed run-level errors, never generates numerical data,
and never selects a configuration from a single model or repeat. The selection
JSON must certify the complete 3 x 3 sweep; each box contains twelve parameter
case means, each averaged over three repeated runs.

Usage::

    python plot_equal_budget.py --metrics ../results/metrics.csv \
        --selection ../results/selection.json --out ../figures

Only the selected total sample budget and IS allocation are drawn. The two
baseline methods each use the full budget. SIPF splits that same budget into
physical PF particles and importance-sampled auxiliary trajectories.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd


MODELS = ('ou1d', 'ou2d', 'rayleigh', 'bouc_wen')
MODEL_LABELS = {'ou1d': '1D OU', 'ou2d': '2D OU',
                'rayleigh': 'Rayleigh', 'bouc_wen': 'Bouc–Wen'}
TERMINAL_TIMES = {'ou1d': 10., 'ou2d': 8., 'rayleigh': 3., 'bouc_wen': 2.}
METHODS = ('conventional', 'peak_tail', 'sipf')
METHOD_LABELS = {'conventional': 'Conventional PF',
                 'peak_tail': 'Peak–tail PF', 'sipf': 'SIPF'}
COLOURS = {'conventional': '#0072B2', 'peak_tail': '#E69F00', 'sipf': '#009E73'}
ERRORS = ('E_p', 'E_logp')
FIGURE_MM = (183., 166.)
FIGURE_NAME = 'fig_equal_budget_best'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def choose_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in ('Arial', 'Liberation Sans', 'DejaVu Sans')
                 if name in available), 'DejaVu Sans')


def load_selected_means(metrics_path, selection_path):
    """Validate complete run-level input and predeclared global selection."""
    selection = json.loads(Path(selection_path).read_text())
    if not selection.get('production_selection_eligible', False):
        raise ValueError('A partial sweep cannot produce the selected publication figure')
    best = selection.get('best_configuration')
    if not isinstance(best, dict): raise ValueError('Missing globally selected configuration')
    B, r = int(best['budget']), float(best['is_fraction'])
    if B not in (30000, 50000, 100000) or not any(np.isclose(r, f) for f in (.2, .5, .8)):
        raise ValueError('Selected configuration is outside the declared 3 x 3 study')
    ranked = selection.get('ranked_configurations', selection.get('configurations', []))
    if len(ranked) != 9: raise ValueError('The global selection must include all nine configurations')
    pairs = {(int(x['budget']), round(float(x['is_fraction']), 8)) for x in ranked}
    if pairs != {(b, f) for b in (30000, 50000, 100000) for f in (.2, .5, .8)}:
        raise ValueError('Incomplete or duplicated allocation selection')
    scores = np.array([x['score'] for x in ranked], float)
    if not np.isfinite(scores).all() or np.any(scores <= 0):
        raise ValueError('Every ranked allocation requires a finite positive score')
    winner = min(ranked, key=lambda x: (x['score'], x['budget'], x['is_fraction']))
    if int(winner['budget']) != B or not np.isclose(winner['is_fraction'], r):
        raise ValueError('Selected configuration is inconsistent with the declared global score')

    raw = pd.read_csv(metrics_path)
    required = {'model', 'case', 'repeat', 'method', 'budget', 'is_fraction',
                'Npf', 'Nis', 'Ntotal', 'propagated_count', 'time', *ERRORS}
    if not required.issubset(raw): raise ValueError(f'Missing metrics columns: {sorted(required-set(raw))}')
    # Baseline rows occur once per budget and have r=0; they are not duplicated
    # across the three SIPF allocation experiments in the archived metrics.
    if len(raw) != 2160: raise ValueError('Expected 2160 unique terminal run-level error records')
    keys = ['model', 'case', 'repeat', 'method', 'budget', 'is_fraction']
    if raw.duplicated(keys).any(): raise ValueError('Duplicate run-level error record')
    if set(raw.model) != set(MODELS) or set(raw.method) != set(METHODS):
        raise ValueError('Unexpected model or compared method')
    if not np.isfinite(raw[list(ERRORS)].to_numpy()).all() or (raw[list(ERRORS)] <= 0).any().any():
        raise ValueError('Nonpositive or nonfinite error values')
    if not (raw.Npf + raw.Nis == raw.budget).all() or not (raw.Ntotal == raw.budget).all():
        raise ValueError('The estimators do not use equal total sample budgets')
    if not (raw.propagated_count == raw.budget).all():
        raise ValueError('Inconsistent sample accounting')
    for model in MODELS:
        group = raw[raw.model == model]
        if set(group['case']) != set(range(12)):
            raise ValueError(f'{model} must contain every declared parameter case')
        if not np.allclose(group.time, TERMINAL_TIMES[model], rtol=0., atol=1e-10):
            raise ValueError('Only fixed terminal-time errors may enter the figure')
        for budget in (30000, 50000, 100000):
            for method in METHODS:
                fractions = (.2, .5, .8) if method == 'sipf' else (0.,)
                for fraction in fractions:
                    part = group[(group.budget == budget) & (group.method == method)
                                 & np.isclose(group.is_fraction, fraction)]
                    if len(part) != 36 or not part.groupby('case')['repeat'].apply(lambda a: set(a) == {0, 1, 2}).all():
                        raise ValueError('Every method/allocation/case requires exactly three repeats')
                    expected_IS = int(round(budget*fraction)) if method == 'sipf' else 0
                    if not (part.Nis == expected_IS).all() or not (part.Npf == budget-expected_IS).all():
                        raise ValueError('Invalid PF/IS allocation')

    selected = raw[(raw.budget == B) & ((raw.method != 'sipf') | np.isclose(raw.is_fraction, r))].copy()
    means = selected.groupby(['model', 'case', 'method'], as_index=False).agg(
        budget=('budget', 'first'), is_fraction=('is_fraction', 'first'),
        Npf=('Npf', 'first'), Nis=('Nis', 'first'), Ntotal=('Ntotal', 'first'),
        repeat_count=('repeat', 'size'), E_p=('E_p', 'mean'), E_logp=('E_logp', 'mean'))
    if len(selected) != 432 or len(means) != 144 or not means.repeat_count.eq(3).all():
        raise ValueError('Selected figure requires 432 runs and 144 repeated-case means')
    sipf = means[means.method == 'sipf']
    reconstructed_score = float(np.exp(np.log(sipf[list(ERRORS)].to_numpy()).mean()))
    if not np.isclose(reconstructed_score, best['score'], rtol=1e-10, atol=0.):
        raise ValueError('Figure input does not reproduce the selected global score')
    means['_model_order'] = means.model.map({m: i for i, m in enumerate(MODELS)})
    means['_method_order'] = means.method.map({m: i for i, m in enumerate(METHODS)})
    means = means.sort_values(['_model_order', 'case', '_method_order']).drop(columns=['_model_order', '_method_order'])
    return means, best, dict(source_rows=len(raw), selected_terminal_run_rows=len(selected),
        parameter_case_method_means=len(means), cases_per_box=12, repeats_per_case=3,
        total_panels=8, boxplots=24, selected_score_reconstructed=reconstructed_score,
        input_metrics_sha256=sha256(metrics_path), input_selection_sha256=sha256(selection_path))


def box_statistics(values):
    values = np.asarray(values, float)
    q1, median, q3 = np.percentile(values, [25., 50., 75.])
    iqr = q3-q1
    inner = values[(values >= q1-1.5*iqr) & (values <= q3+1.5*iqr)]
    return dict(n=len(values), q1=float(q1), median=float(median), q3=float(q3),
                lower_whisker=float(inner.min()), upper_whisker=float(inner.max()),
                minimum=float(values.min()), maximum=float(values.max()))


def panel_limits(values):
    """Include every case mean; adjust axes only, never alter box statistics."""
    low, high = float(np.min(values)), float(np.max(values))
    span = high-low
    pad = .12*span if span > 0 else .12*max(high, 1e-8)
    return [max(0., low-pad), high+pad]


def render(means, best, verification, output_dir, metrics_path, selection_path):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    chosen_font = choose_font()
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [chosen_font],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': .55,
        'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'mathtext.fontset': 'dejavusans', 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(4, 2, figsize=(FIGURE_MM[0]/25.4, FIGURE_MM[1]/25.4),
                             sharex=True, sharey=False, dpi=150)
    fig.subplots_adjust(left=.10, right=.985, bottom=.125, top=.91, wspace=.25, hspace=.43)
    positions = np.arange(1, 4)
    statistics, limits, diagnostics = {}, {}, []
    for row, model in enumerate(MODELS):
        statistics[model] = {}; limits[model] = {}
        for col, error in enumerate(ERRORS):
            ax = axes[row, col]
            part = means[means.model == model]
            y_limits = panel_limits(part[error]); limits[model][error] = y_limits
            ax.set_xlim(.45, 3.55); ax.set_ylim(y_limits)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_minor_locator(NullLocator())
            if error == 'E_p':
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value*1e3:g}'))
            ax.set_xticks(positions, [METHOD_LABELS[m] for m in METHODS])
            ax.tick_params(axis='both', which='major', length=2.2, width=.55, direction='out', pad=2)
            ax.tick_params(axis='x', labelbottom=row == 3)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            ax.text(-.12, 1.035, chr(97+row*2+col), transform=ax.transAxes,
                    fontsize=8, fontweight='bold', ha='left', va='bottom')
            if col == 0:
                ax.text(.015, 1.035, MODEL_LABELS[model], transform=ax.transAxes,
                        fontsize=7, ha='left', va='bottom')
            for position, method in zip(positions, METHODS):
                values = part[part.method == method].sort_values('case')[error].to_numpy()
                if len(values) != 12: raise ValueError('Every box requires twelve case means')
                stats = box_statistics(values); statistics[model].setdefault(method, {})[error] = stats
                colour = COLOURS[method]
                artist = ax.boxplot([values], positions=[position], widths=.56,
                    whis=1.5, showfliers=True, showmeans=False, patch_artist=True,
                    manage_ticks=False, medianprops={'color': 'black', 'linewidth': 1.0},
                    boxprops={'edgecolor': colour, 'facecolor': mcolors.to_rgba(colour, .45), 'linewidth': .85},
                    whiskerprops={'color': colour, 'linewidth': .75},
                    capprops={'color': colour, 'linewidth': .75},
                    flierprops={'marker': 'o', 'markersize': 2.3, 'markerfacecolor': 'white',
                                'markeredgecolor': colour, 'markeredgewidth': .55})
                if not np.allclose(artist['medians'][0].get_ydata(), stats['median'], rtol=1e-12):
                    raise ValueError('Rendered median differs from source data')
                vertices = artist['boxes'][0].get_path().vertices[:, 1]
                if not np.isclose(vertices.min(), stats['q1']) or not np.isclose(vertices.max(), stats['q3']):
                    raise ValueError('Rendered box differs from true interquartile range')
                fliers = np.asarray(artist['fliers'][0].get_ydata())
                expected = values[(values < stats['lower_whisker']) | (values > stats['upper_whisker'])]
                if not np.array_equal(np.sort(fliers), np.sort(expected)):
                    raise ValueError('Outlier markers do not match the 1.5-IQR rule')
                diagnostics.append(dict(model=model, metric=error, method=method,
                    case_means_summarized=12, flier_markers_drawn=len(fliers),
                    iqr=stats['q3']-stats['q1'], y_limits=y_limits))
    B, fraction = int(best['budget']), float(best['is_fraction'])
    fig.text(.54, .988, f'Equal total sample budget: {B:,}; SIPF importance-sampling allocation: {fraction:.0%}',
             ha='center', va='top', fontsize=7)
    for col, title in enumerate((r'Global relative PDF error, $E_p$ ($\times10^{-3}$)',
                                 r'Global log-PDF RMSE, $E_{\log p}$')):
        box = axes[0, col].get_position()
        fig.text((box.x0+box.x1)/2, .955, title, ha='center', va='top', fontsize=7)
    handles = [Patch(facecolor=mcolors.to_rgba(COLOURS[m], .45), edgecolor=COLOURS[m],
                     label=METHOD_LABELS[m], linewidth=.8) for m in METHODS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .043),
               ncol=3, frameon=False, columnspacing=1.7, handlelength=1.5)
    fig.text(.54, .022, 'Boxes: 12 case means (3 repeats each); median and IQR; whiskers: 1.5 IQR; circles: outliers.',
             ha='center', va='bottom', fontsize=5.8)
    fig.text(.54, .008, 'Panel-specific linear scales; each box shows the actual parameter-case variation.',
             ha='center', va='bottom', fontsize=5.8)
    for extension in ('pdf', 'svg', 'png'):
        fig.savefig(output_dir/f'{FIGURE_NAME}.{extension}', dpi=450)
    plt.close(fig)
    means.to_csv(output_dir/'selected_case_means.csv', index=False, float_format='%.17g')
    caption = (
        f'Equal-budget accuracy comparison at the globally selected allocation B={B:,} and r={fraction:.0%}. '
        f'Conventional PF and Peak–tail PF each use {B:,} physical particles; SIPF uses '
        f'{B-int(round(B*fraction)):,} physical particles and {int(round(B*fraction)):,} importance-sampled trajectories. '
        'The configuration minimizes the predeclared geometric mean of PDF and log-PDF errors over all '
        '48 repeated-case means across the complete nine-configuration sweep. Rows show 1D OU, 2D OU, '
        'Rayleigh and Bouc–Wen. Each box contains twelve parameter-case means, each obtained by averaging '
        'three run-level errors. Boxes span Q1–Q3, black lines mark medians, whiskers extend to observations '
        'within 1.5 IQR, and hollow circles mark outliers. The left column reports the relative L2 PDF '
        'error with tick labels in units of 10^-3; the right column reports natural-log PDF RMSE over '
        'the common reference-active domain. Every panel uses its own linear limits and includes every '
        'observation. Thin boxes reflect small variation across parameter cases. OU references are '
        'analytical transient Gaussian densities; nonlinear references are independent million-trajectory '
        'MCS–KDE reconstructions. Bouc–Wen errors use the full three-dimensional joint density. Equal '
        'sample budgets do not imply equal computational cost.')
    manifest = dict(figure=FIGURE_NAME, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        selection=best, source=dict(metrics=str(Path(metrics_path).resolve()),
            selection=str(Path(selection_path).resolve()), metrics_sha256=sha256(metrics_path),
            selection_sha256=sha256(selection_path)), verification=verification,
        group_statistics=statistics, box_diagnostics=diagnostics,
        plotting=dict(width_mm=183, height_mm=166, png_dpi=450, font=chosen_font,
            body_font_points=7, panel_font_points=8, method_order=METHODS, colours=COLOURS,
            row_order=MODELS, y_scales='linear; independent per panel', y_limits=limits,
            E_p_tick_multiplier='displayed tick value times 10^-3 gives actual E_p',
            raw_error_quartiles=True, all_case_scatter=False, minimum_visual_box_height=False,
            box_fill_opacity=.45, outlier_symbols='hollow circles outside 1.5-IQR whiskers'),
        metric_definitions=dict(E_p='relative L2 PDF error on full reporting grid',
            E_logp='natural-log PDF RMSE where reference>=1e-6*reference_peak; floor=1e-12*reference_peak',
            averaging='mean of three run-level errors within each of twelve cases per model'),
        caption=caption, environment=dict(python=platform.python_version(), numpy=np.__version__,
            pandas=pd.__version__, matplotlib=matplotlib.__version__),
        files={name: sha256(output_dir/name) for name in
               [f'{FIGURE_NAME}.{ext}' for ext in ('pdf', 'svg', 'png')]+['selected_case_means.csv']})
    (output_dir/f'{FIGURE_NAME}_manifest.json').write_text(
        json.dumps(manifest, indent=2, default=json_default, ensure_ascii=False)+'\n')
    (output_dir/f'{FIGURE_NAME}_caption.txt').write_text(caption+'\n')
    print(json.dumps(dict(output_dir=str(output_dir), selection=best, verification=verification), indent=2))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    means, best, verification = load_selected_means(args.metrics, args.selection)
    render(means, best, verification, args.out, args.metrics, args.selection)


if __name__ == '__main__': main()
