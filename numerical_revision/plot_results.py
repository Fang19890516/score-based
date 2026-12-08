#!/usr/bin/env python3
"""Generate result figures from the executed SIPF numerical study.

Usage
-----
python numerical_revision/plot_results.py --results results --out figures

No example/synthetic results are created by this script. It requires the runner's
metrics.csv and representative_*.npz files. Density grids use ij ordering:
``(time, axis0, axis1[, axis2])``. All benchmark variables are nondimensional.

The main figures emphasize observable results, not implementation settings:
1. Linear analytical-reference verification, including transient errors.
2. Rayleigh reference/SIPF density surfaces and absolute density errors.
3. Bouc--Wen *marginal* p(x,v), integrating h with cell-width weights.
4. Parameter-case robustness, averaging repeats within each case first.

The PF/PT ablations use Npf particles. SIPF and ordinary MCS use the same
Ntotal=Npf+Nis budget; this is the matched-budget comparison. IS-only uses the
full Ntotal auxiliary ensemble, whereas SIPF uses its Nis prefix for fusion.
The figure captions/manuscript must retain these distinct budgets. Error metrics
come directly from metrics.csv; this plotting script does not recompute them.

Nature artwork guidance followed for sizing, typography, accessibility and export:
https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/
Widths are 183 mm, body text 5--7 pt, panel letters 8 pt, and PDF text uses
TrueType embedding. Liberation Sans is a declared fallback when Arial/Helvetica
are unavailable. This is a visual style, not a claim of journal endorsement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


MODEL_ORDER = ("ou1d", "ou2d", "rayleigh", "bouc_wen")
MODEL_LABELS = {
    "ou1d": "1D OU", "ou2d": "2D OU", "rayleigh": "Rayleigh",
    "bouc_wen": "Bouc–Wen",
}
METHOD_ORDER = ("conventional", "peak_tail", "sipf", "mcs", "is_only")
METHOD_LABELS = {
    "conventional": "PF", "peak_tail": "Peak–tail PF", "sipf": "SIPF",
    "mcs": "MCS", "is_only": "IS only",
}
COLORS = {
    "reference": "#000000", "conventional": "#0072B2",
    "peak_tail": "#E69F00", "sipf": "#009E73", "mcs": "#CC79A7",
    "is_only": "#D55E00",
}
LINESTYLES = {
    "reference": "-", "conventional": "--", "peak_tail": ":",
    "sipf": "-", "mcs": "-.", "is_only": (0, (3, 1, 1, 1)),
}
MM = 1 / 25.4
STYLE_URLS = [
    "https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/",
    "https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/",
]


def configure_style() -> str:
    """Choose an installed sans-serif font and retain editable PDF/SVG text."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    selected = next((name for name in ("Arial", "Helvetica", "Liberation Sans",
                    "DejaVu Sans") if name in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [selected],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": .6, "lines.linewidth": 1., "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 450,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
    })
    return selected


def read_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Executed results are required: {path}")
    numeric = {"case", "repeat", "time", "T", "Npf", "Nis", "Ntotal",
               "propagated_count", "runtime_seconds", "E_p", "E_tail", "E_logp",
               "E_tail_logp", "JS", "mass", "L1"}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"model", "case", "repeat", "method", "time", "T",
                    "E_p", "E_tail_logp"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"metrics.csv is missing columns: {sorted(missing)}")
        rows = []
        for line, row in enumerate(reader, start=2):
            converted: dict[str, Any] = dict(row)
            for key in numeric & row.keys():
                if row[key] not in ("", None):
                    try:
                        converted[key] = float(row[key])
                    except (ValueError, TypeError) as exc:
                        raise ValueError(f"Invalid {key} in {path}:{line}") from exc
            for key in ("case", "repeat"):
                converted[key] = int(converted[key])
            if converted["model"] not in MODEL_ORDER:
                raise ValueError(f"Unknown model in {path}:{line}: {row['model']}")
            for key in ("time", "T", "E_p", "E_tail_logp"):
                if not np.isfinite(converted[key]):
                    raise ValueError(f"Non-finite {key} in {path}:{line}")
            if converted["E_p"] < 0 or converted["E_tail_logp"] < 0:
                raise ValueError(f"Negative error metric in {path}:{line}")
            rows.append(converted)
    if not rows:
        raise ValueError(f"No executed results in {path}")
    for row in rows:
        if row["method"] in ("sipf", "mcs", "is_only"):
            actual = row.get("propagated_count", row.get("Ntotal"))
            if actual is not None and row.get("Ntotal") is not None:
                if not np.isclose(actual, row["Ntotal"]):
                    raise ValueError("Matched-budget figure labels require SIPF, "
                                     "MCS and IS-only to use Ntotal")
    return rows


def read_representative(results: Path, model: str) -> dict[str, np.ndarray]:
    path = results / "representatives" / f"representative_{model}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Representative output is required: {path}")
    with np.load(path, allow_pickle=False) as raw:
        data = {key: np.asarray(raw[key]) for key in raw.files}
    dim = 1 if model == "ou1d" else 3 if model == "bouc_wen" else 2
    required = {"times", "reference", "conventional", "peak_tail", "sipf",
                "mcs"} | {f"axis{k}" for k in range(dim)}
    if missing := required - data.keys():
        raise ValueError(f"{path.name} is missing arrays: {sorted(missing)}")
    times = np.asarray(data["times"], dtype=float)
    if times.ndim != 1 or not len(times) or np.any(~np.isfinite(times)):
        raise ValueError(f"Invalid time vector in {path.name}")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"Times must increase in {path.name}")
    shape = (len(times),)
    for k in range(dim):
        axis = np.asarray(data[f"axis{k}"], dtype=float)
        if (axis.ndim != 1 or len(axis) < 2 or np.any(~np.isfinite(axis))
                or np.any(np.diff(axis) <= 0)):
            raise ValueError(f"Invalid axis{k} in {path.name}")
        shape += (len(axis),)
    for key in ("reference",) + METHOD_ORDER:
        if key not in data:
            continue
        values = data[key]
        if values.shape != shape or np.any(~np.isfinite(values)):
            raise ValueError(f"Invalid density shape/values for {key} in {path.name}; "
                             f"expected {shape}, got {values.shape}")
        if np.min(values) < -1e-12 * max(float(np.max(np.abs(values))), 1.):
            raise ValueError(f"Negative density for {key} in {path.name}")
    return data


def panel_letter(ax, letter: str, *, surface: bool = False) -> None:
    if surface:
        ax.text2D(-.10, 1.02, letter, transform=ax.transAxes,
                  fontweight="bold", fontsize=8, va="bottom")
    else:
        ax.text(-.14, 1.03, letter, transform=ax.transAxes,
                fontweight="bold", fontsize=8, va="bottom")


def save_figure(fig, basename: str, out: Path) -> list[str]:
    width_mm, height_mm = np.array(fig.get_size_inches()) / MM
    if width_mm > 183.01 or height_mm > 170.01:
        raise ValueError(f"{basename} exceeds the selected publication dimensions")
    generated = []
    for extension in ("pdf", "png", "svg"):
        target = out / f"{basename}.{extension}"
        # Do not use bbox_inches='tight': exact publication dimensions matter.
        fig.savefig(target, facecolor="white", dpi=450)
        generated.append(target.name)
    plt.close(fig)
    return generated


def plot_density_lines(ax, x, data, *, it=-1, log=False,
                       methods=("conventional", "peak_tail", "sipf", "mcs")):
    ref = data["reference"][it]
    floor = max(float(ref.max()) * 1e-12, np.finfo(float).tiny)
    for key in ("reference",) + tuple(methods):
        y = np.maximum(data[key][it], floor) if log else data[key][it]
        ax.plot(x, y, color=COLORS[key], ls=LINESTYLES[key],
                label="Reference" if key == "reference" else METHOD_LABELS[key],
                zorder=5 if key == "reference" else 4 if key == "sipf" else 3)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(max(float(ref.max()) * 1e-7, floor), float(ref.max()) * 1.5)


def _surface(ax, x, y, density, *, vmax, title=None, zlabel="p"):
    # Subsample only the rendering mesh, never the stored data or error metrics.
    sx = max(1, math.ceil((len(x) - 1) / 34))
    sy = max(1, math.ceil((len(y) - 1) / 34))
    ix = np.unique(np.r_[np.arange(0, len(x), sx), len(x) - 1])
    iy = np.unique(np.r_[np.arange(0, len(y), sy), len(y) - 1])
    xx, yy = np.meshgrid(x[ix], y[iy], indexing="ij")
    ax.plot_surface(xx, yy, density[np.ix_(ix, iy)], cmap="viridis",
                    vmin=0., vmax=vmax, linewidth=0, antialiased=True,
                    rstride=1, cstride=1, shade=False)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(0, vmax * 1.03))
    ax.set_xlabel("x", labelpad=-3)
    ax.set_ylabel("v", labelpad=-3)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(zlabel, labelpad=-5, fontsize=6, rotation=0)
    ax.view_init(elev=25, azim=-55)
    ax.set_box_aspect((1, 1, .65))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.set_tick_params(labelsize=5.5, pad=-1)
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((.82, .82, .82, .4))
        axis._axinfo["grid"]["linewidth"] = 0
    ax.zaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    if title:
        ax.set_title(title, pad=1)


def _terminal_rows(rows, model):
    return [r for r in rows if r["model"] == model and
            np.isclose(r["time"], r["T"], rtol=1e-9, atol=1e-10)]


def crop_display_2d(data, indices=None, relative_level=1e-6):
    """Use one shared display window containing the resolved reference region.

    The mask uses each reference time's own peak. Cropping affects only figure
    axes and rendering, never the saved densities or scalar error metrics.
    """
    ref = data["reference"] if indices is None else data["reference"][list(indices)]
    peaks = ref.max(axis=(1, 2), keepdims=True)
    active = np.any(ref >= relative_level * peaks, axis=0)
    nonzero_x = np.flatnonzero(np.any(active, axis=1))
    nonzero_y = np.flatnonzero(np.any(active, axis=0))
    if not len(nonzero_x) or not len(nonzero_y):
        raise ValueError("Reference density has no resolved display region")
    sx = slice(max(int(nonzero_x[0]) - 2, 0),
               min(int(nonzero_x[-1]) + 3, len(data["axis0"])))
    sy = slice(max(int(nonzero_y[0]) - 2, 0),
               min(int(nonzero_y[-1]) + 3, len(data["axis1"])))
    cropped = dict(data)
    cropped["axis0"] = data["axis0"][sx]
    cropped["axis1"] = data["axis1"][sy]
    for key in ("reference",) + METHOD_ORDER:
        if key in data:
            cropped[key] = data[key][:, sx, sy]
    return cropped


def _case_means(rows, model, metric, methods):
    grouped: dict[tuple[int, str], list[float]] = {}
    for row in _terminal_rows(rows, model):
        if row["method"] in methods:
            grouped.setdefault((row["case"], row["method"]), []).append(row[metric])
    cases = sorted({case for case, _ in grouped})
    if not cases:
        raise ValueError(f"No terminal metrics available for {model}")
    if any((case, method) not in grouped for case in cases for method in methods):
        raise ValueError(f"Incomplete method/case pairs for {model}, {metric}")
    values = np.array([[np.mean(grouped[(case, method)]) for method in methods]
                       for case in cases])
    return np.asarray(cases), values


def linear_validation(data1, data2, rows, out):
    data2 = crop_display_2d(data2, indices=(-1,))
    fig = plt.figure(figsize=(183 * MM, 139 * MM))
    grid = fig.add_gridspec(2, 3, left=.075, right=.975, bottom=.10, top=.88,
                           wspace=.42, hspace=.55)
    axa = fig.add_subplot(grid[0, 0])
    x = data1["axis0"]
    plot_density_lines(axa, x, data1, log=True)
    axa.set(xlabel="x", ylabel="Density", title="1D OU: terminal PDF")
    panel_letter(axa, "a")

    axb = fig.add_subplot(grid[0, 1])
    ref = data1["reference"][-1]
    active = ref >= ref.max() * 1e-6
    active_x = x[active]
    pad = 2 * (x[1] - x[0])
    axa.set_xlim(active_x[0] - pad, active_x[-1] + pad)
    for key in ("conventional", "peak_tail", "sipf", "mcs"):
        err = np.abs(data1[key][-1] - ref) / np.maximum(ref, ref.max() * 1e-6)
        axb.plot(x[active], np.maximum(err[active], 1e-12), color=COLORS[key],
                 ls=LINESTYLES[key])
    axb.set(xlabel="x", ylabel="Pointwise relative error", title="Resolved-density region")
    axb.set_yscale("log")
    panel_letter(axb, "b")

    axc = fig.add_subplot(grid[0, 2])
    for model, ls, marker in (("ou1d", "-", "o"), ("ou2d", "--", "s")):
        for method in ("conventional", "sipf", "mcs"):
            subset = [r for r in rows if r["model"] == model and r["case"] == 0
                      and r["method"] == method]
            times = sorted({r["time"] for r in subset})
            if len(times) < 2:
                raise ValueError(f"Transient case-0 metrics required for {model}")
            mean = [np.mean([r["E_p"] for r in subset if r["time"] == t]) for t in times]
            horizon = subset[0]["T"]
            axc.plot(np.asarray(times) / horizon, mean, color=COLORS[method], ls=ls,
                     marker=marker, ms=2.8, lw=.9)
    axc.set(xlabel="t / T", ylabel="Relative L² PDF error", title="Transient verification")
    axc.set_yscale("log")
    axc.legend(handles=[Line2D([], [], color="black", ls="-", marker="o", ms=2.5,
                              label="1D OU"),
                        Line2D([], [], color="black", ls="--", marker="s", ms=2.5,
                               label="2D OU")], loc="best", fontsize=5.7)
    panel_letter(axc, "c")

    maxp = max(float(data2["reference"][-1].max()), float(data2["sipf"][-1].max()))
    for position, key, title, letter in ((0, "reference", "2D OU: reference", "d"),
                                        (1, "sipf", "2D OU: SIPF", "e")):
        ax = fig.add_subplot(grid[1, position], projection="3d")
        _surface(ax, data2["axis0"], data2["axis1"], data2[key][-1], vmax=maxp, title=title)
        panel_letter(ax, letter, surface=True)
    axf = fig.add_subplot(grid[1, 2])
    j = int(np.argmin(np.abs(data2["axis1"])))
    for key in ("reference", "conventional", "peak_tail", "sipf", "mcs"):
        axf.plot(data2["axis0"], data2[key][-1, :, j], color=COLORS[key], ls=LINESTYLES[key])
    v0 = data2["axis1"][j]
    if abs(v0) < 1e-12 * max(np.ptp(data2["axis1"]), 1):
        v0 = 0.
    axf.set(xlabel="x", ylabel="Joint density", title=f"2D OU: v = {v0:g} slice")
    panel_letter(axf, "f")
    handles, labels = axa.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .985),
               ncol=5, handlelength=2., columnspacing=1.5)
    return save_figure(fig, "fig1_linear_validation", out)


def cell_widths(axis):
    """Cell-centred quadrature weights, including full uniform-grid end cells."""
    axis = np.asarray(axis, dtype=float)
    edges = np.r_[axis[0] - .5 * (axis[1] - axis[0]),
                  .5 * (axis[:-1] + axis[1:]),
                  axis[-1] + .5 * (axis[-1] - axis[-2])]
    return np.diff(edges)


def marginal_xv(data):
    """Integrate p(x,v,h) over h; this is not an h=0 conditional slice."""
    weights = cell_widths(data["axis2"])
    result = {k: v for k, v in data.items() if k not in ("axis2",)}
    for key in ("reference",) + METHOD_ORDER:
        if key in data:
            result[key] = np.tensordot(data[key], weights, axes=([-1], [0]))
    return result


def nonlinear_density(data, model, out):
    if len(data["times"]) < 3:
        raise ValueError(f"Three representative reporting times required for {model}")
    if model == "bouc_wen":
        data = marginal_xv(data)
    # Choose actual first, middle and last outputs; never interpolate results.
    indices = (0, (len(data["times"]) - 1) // 2, len(data["times"]) - 1)
    if len(set(indices)) != 3:
        raise ValueError("Representative reporting times are not distinct")
    data = crop_display_2d(data, indices=indices)
    ref = data["reference"][list(indices)]
    sipf = data["sipf"][list(indices)]
    vmax = max(float(ref.max()), float(sipf.max()))
    errors = np.abs(sipf - ref)
    emax = float(errors.max())
    if emax <= 0:
        emax = np.finfo(float).eps
    fig = plt.figure(figsize=(183 * MM, 162 * MM))
    grid = fig.add_gridspec(3, 3, left=.04, right=.92, top=.91, bottom=.06,
                           wspace=.21, hspace=.30, width_ratios=(1.05, 1.05, 1.))
    extent = [data["axis0"][0], data["axis0"][-1],
              data["axis1"][0], data["axis1"][-1]]
    last_image = None
    for row, it in enumerate(indices):
        for col, key in enumerate(("reference", "sipf")):
            ax = fig.add_subplot(grid[row, col], projection="3d")
            _surface(ax, data["axis0"], data["axis1"], data[key][it], vmax=vmax,
                     title=("Reference" if key == "reference" else "SIPF") if row == 0 else None,
                     zlabel="p")
            panel_letter(ax, chr(97 + 3 * row + col), surface=True)
            if col == 0:
                ax.text2D(.02, .92, f"t = {data['times'][it]:g}",
                          transform=ax.transAxes, fontsize=6)
        ax = fig.add_subplot(grid[row, 2])
        last_image = ax.imshow(errors[row].T, extent=extent, origin="lower", aspect="auto",
                               cmap="magma", vmin=0, vmax=emax, interpolation="nearest")
        ax.set(xlabel="x", ylabel="v")
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if row == 0:
            ax.set_title("Absolute density error", pad=5)
        panel_letter(ax, chr(99 + 3 * row))
    cax = fig.add_axes([.935, .13, .012, .68])
    cb = fig.colorbar(last_image, cax=cax)
    cb.ax.tick_params(labelsize=5.5, width=.5, length=2)
    cb.set_label("Absolute PDF error", fontsize=5.5, labelpad=2)
    cb.formatter = ScalarFormatter(useMathText=True)
    cb.formatter.set_powerlimits((-2, 2))
    cb.update_ticks()
    subtitle = ("Bouc–Wen: marginal p(x, v), h integrated out" if model == "bouc_wen"
                else "Rayleigh: joint p(x, v)")
    fig.text(.50, .975, subtitle, ha="center", va="top", fontsize=7)
    basename = "fig3_bouc_wen_density" if model == "bouc_wen" else "fig2_rayleigh_density"
    return save_figure(fig, basename, out)


def robustness(rows, out, *, is_ablation=False):
    methods = (("peak_tail", "is_only", "sipf", "mcs") if is_ablation else
               ("conventional", "peak_tail", "sipf", "mcs"))
    short = {"conventional": "PF", "peak_tail": "PT", "sipf": "SIPF",
             "mcs": "MCS", "is_only": "IS"}
    fig, axes = plt.subplots(2, 4, figsize=(183 * MM, 118 * MM), squeeze=False)
    fig.subplots_adjust(left=.085, right=.985, top=.85, bottom=.13, wspace=.42, hspace=.42)
    for col, model in enumerate(MODEL_ORDER):
        for row, metric in enumerate(("E_p", "E_tail_logp")):
            ax = axes[row, col]
            cases, values = _case_means(rows, model, metric, methods)
            positions = np.arange(len(methods))
            # Identical deterministic jitter across methods retains case identities.
            jitter = .12 * np.sin((cases + 1) * 2.399963229728653)
            for a in range(len(methods) - 1):
                for k in range(len(cases)):
                    ax.plot([positions[a] + jitter[k], positions[a + 1] + jitter[k]],
                            values[k, [a, a + 1]], color=".78", alpha=.45, lw=.45, zorder=1)
            artists = ax.boxplot([values[:, j] for j in positions], positions=positions,
                                 widths=.52, showfliers=False, patch_artist=True,
                                 medianprops={"color": "black", "linewidth": .9},
                                 whiskerprops={"color": ".45", "linewidth": .6},
                                 capprops={"color": ".45", "linewidth": .6},
                                 boxprops={"linewidth": .7})
            for j, method in enumerate(methods):
                artists["boxes"][j].set(facecolor=colors.to_rgba(COLORS[method], .13),
                                       edgecolor=COLORS[method])
                ax.scatter(positions[j] + jitter, values[:, j], color=COLORS[method],
                           s=9, edgecolors="white", linewidths=.2, zorder=3)
            if np.all(values > 0):
                ax.set_yscale("log")
            ax.set_xlim(-.5, len(methods) - .5)
            ax.set_xticks(positions, [short[m] for m in methods], fontsize=5.7)
            if row == 0:
                ax.set_title(MODEL_LABELS[model], pad=6)
            if col == 0:
                ax.set_ylabel("Relative L² PDF error" if row == 0 else "Tail log-PDF RMSE")
            panel_letter(ax, chr(97 + 4 * row + col))
    handles = [Line2D([], [], color=COLORS[m], marker="o", ls="none", ms=3,
                      label=METHOD_LABELS[m]) for m in methods]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .985),
               ncol=4, handletextpad=.3, columnspacing=1.5)
    fig.text(.53, .02, "Dots: case means across repeats; boxes: case distributions. "
             "SIPF and MCS share the total sample budget.", ha="center", fontsize=6)
    return save_figure(fig, "figS_is_ablation" if is_ablation else "fig4_robustness", out)


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True,
                        help="Executed study directory containing metrics.csv and representatives/")
    parser.add_argument("--out", type=Path, required=True, help="Publication figure output directory")
    parser.add_argument("--figures", nargs="+", default=["all"],
                        choices=("all", "linear", "rayleigh", "bouc_wen", "robustness", "is_ablation"),
                        help="Optionally render a subset after its genuine data become available")
    args = parser.parse_args(argv)
    font = configure_style()
    rows = read_metrics(args.results / "metrics.csv")
    selected = set(args.figures)
    if "all" in selected:
        selected = {"linear", "rayleigh", "bouc_wen", "robustness"}
        if any(row["method"] == "is_only" for row in rows):
            selected.add("is_ablation")
    # Validate all selected data before creating any output figures.
    data = {}
    needs = ({"ou1d", "ou2d"} if "linear" in selected else set())
    needs |= {model for model in ("rayleigh", "bouc_wen") if model in selected}
    for model in sorted(needs):
        data[model] = read_representative(args.results, model)
    args.out.mkdir(parents=True, exist_ok=True)
    generated = []
    if "linear" in selected:
        generated += linear_validation(data["ou1d"], data["ou2d"], rows, args.out)
    for model in ("rayleigh", "bouc_wen"):
        if model in selected:
            generated += nonlinear_density(data[model], model, args.out)
    if "robustness" in selected:
        generated += robustness(rows, args.out)
    if "is_ablation" in selected:
        generated += robustness(rows, args.out, is_ablation=True)
    inputs = [args.results / "metrics.csv"] + [args.results / "representatives" /
             f"representative_{model}.npz" for model in sorted(needs)]
    manifest = {
        "input_sha256": {str(path.resolve()): file_sha256(path) for path in inputs},
        "generated_files": generated, "font": font,
        "figure_width_mm": 183, "max_figure_height_mm": 170,
        "density_array_order": "time, axis0, axis1[, axis2] (ij)",
        "density_display_window": "shared union of reference regions p >= 1e-6 pmax(t), plus two cells",
        "bouc_wen_marginalization": "sum over h weighted by cell widths; not a conditional slice",
        "robustness_aggregation": "mean repeats within a case, then case distributions",
        "matched_budget_comparison": "SIPF, ordinary MCS and IS-only use Ntotal; PF/PT use Npf",
        "style_guidance": STYLE_URLS,
    }
    (args.out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for filename in generated:
        print(args.out / filename)


if __name__ == "__main__":
    main()
