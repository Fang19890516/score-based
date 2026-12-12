"""Density reconstruction and diagnostics for the two-branch SIPF study.

The reporting estimator is a full-covariance Gaussian KDE. Cloud-in-cell
deposition and Gaussian filtering in whitened coordinates accelerate its
evaluation. All PDF errors are evaluated before domain normalization; only
the Jensen--Shannon divergence and the explicitly fused estimator normalize.
No score, state or density from reporting-time fusion is fed into propagation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any

import numpy as np
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Grid:
    centers: list[np.ndarray]
    edges: list[np.ndarray]
    shape: tuple[int, ...]
    steps: np.ndarray
    _queries: np.ndarray | None = field(default=None, repr=False)

    @property
    def volume(self) -> float:
        return float(np.prod(self.steps))

    @property
    def queries(self) -> np.ndarray:
        if self._queries is None:
            self._queries = np.stack(
                np.meshgrid(*self.centers, indexing="ij"), axis=-1
            ).reshape(-1, len(self.shape))
        return self._queries


def make_grid(model: dict, shape=None) -> Grid:
    """Construct fixed physical cell centres, avoiding ambiguous endpoints."""
    shape = tuple(int(x) for x in (model["evaluation_grid"] if shape is None else shape))
    domain = np.asarray(model["evaluation_domain"], dtype=float)
    if domain.shape != (len(shape), 2) or np.any(domain[:, 1] <= domain[:, 0]):
        raise ValueError("Evaluation domain and grid shape do not agree")
    edges = [np.linspace(a, b, n + 1) for (a, b), n in zip(domain, shape)]
    centers = [(e[:-1] + e[1:]) / 2 for e in edges]
    return Grid(centers, edges, shape,
                np.asarray([e[1] - e[0] for e in edges]))


def _points(points) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    if points.ndim != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("KDE requires at least two finite particle vectors")
    return points


def ordinary_weights(weights, count: int) -> np.ndarray:
    if weights is None:
        return np.full(count, 1.0 / count)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (count,) or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("Invalid nonnegative particle masses")
    return weights / weights.sum()


def normalized_weights(logweights) -> np.ndarray:
    """Normalize trajectory likelihoods without directly exponentiating them."""
    logweights = np.asarray(logweights, dtype=float)
    if logweights.ndim != 1 or not np.isfinite(logweights).all():
        raise ValueError("Likelihood log weights must be a finite vector")
    scaled = np.exp(logweights - np.max(logweights))
    return scaled / scaled.sum()


@dataclass
class KDEFit:
    mean: np.ndarray
    covariance: np.ndarray
    chol: np.ndarray
    inverse_chol: np.ndarray
    determinant: float
    h: float
    lower: np.ndarray
    upper: np.ndarray
    ess: float


def fit_kde(points, weights=None, bandwidth_scale=1.0) -> KDEFit:
    """Fit H=h^2 Sigma using target-weighted covariance and Scott bandwidth.

    ``H`` is a covariance bandwidth, not a standard-deviation matrix. The
    same KDEFit can be passed to every reference block, preserving both H
    and the mesh geometry when estimating reference sampling uncertainty.
    """
    points = _points(points)
    w = ordinary_weights(weights, len(points))
    if bandwidth_scale <= 0:
        raise ValueError("Bandwidth scale must be positive")
    dim = points.shape[1]
    mean = w @ points
    centered = points - mean
    covariance = (centered.T * w) @ centered
    ridge = max(float(np.trace(covariance)) / dim, 1e-12) * 1e-8
    covariance += ridge * np.eye(dim)
    chol = np.linalg.cholesky(covariance)
    inverse_chol = np.linalg.inv(chol)
    ess = float(1.0 / np.dot(w, w))
    h = float(bandwidth_scale * ess ** (-1.0 / (dim + 4)))
    whitened = centered @ inverse_chol.T
    # Six kernel standard deviations avoid a numerically visible tail cut.
    lower = whitened.min(axis=0) - 6.0 * h
    upper = whitened.max(axis=0) + 6.0 * h
    return KDEFit(mean, covariance, chol, inverse_chol,
                  float(np.prod(np.diag(chol))), h, lower, upper, ess)


def _deposit(points, weights, lower, spacing, mesh_size) -> np.ndarray:
    """CIC mass deposition without deletion, reflection or boundary clipping."""
    scaled = (points - lower) / spacing
    left = np.floor(scaled).astype(np.int64)
    fraction = scaled - left
    if np.any(left < 0) or np.any(left >= mesh_size - 1):
        raise ValueError("Fixed KDE geometry does not contain all samples")
    dim = points.shape[1]
    length = mesh_size ** dim
    mass = np.zeros(length)
    # Avoid holding eight integer index matrices in three dimensions.
    for corner in itertools.product((0, 1), repeat=dim):
        flat = np.zeros(len(points), dtype=np.int64)
        ww = weights.copy()
        for axis, bit in enumerate(corner):
            flat = flat * mesh_size + left[:, axis] + bit
            ww *= fraction[:, axis] if bit else (1.0 - fraction[:, axis])
        mass += np.bincount(flat, weights=ww, minlength=length)
    return mass.reshape((mesh_size,) * dim)


def density(points, weights, grid: Grid, fit: KDEFit | None = None,
            mesh_size=193) -> np.ndarray:
    """Evaluate the raw full-covariance KDE on a fixed physical grid.

    The accelerated mesh is dynamically fitted to the samples, including
    the full Gaussian truncation margin. Values outside this numerical
    support are zero; the returned integral is intentionally not adjusted.
    """
    points = _points(points)
    if points.shape[1] != len(grid.shape):
        raise ValueError("Sample and evaluation dimensions do not agree")
    weights = ordinary_weights(weights, len(points))
    fit = fit_kde(points, weights) if fit is None else fit
    dim = points.shape[1]
    minimum = 2049 if dim == 1 else 257 if dim == 2 else 193
    mesh_size = max(int(mesh_size), minimum)
    spacing = (fit.upper - fit.lower) / (mesh_size - 1)
    white = (points - fit.mean) @ fit.inverse_chol.T
    mass = _deposit(white, weights, fit.lower, spacing, mesh_size)
    smooth = gaussian_filter(mass, fit.h / spacing, mode="constant",
                             cval=0.0, truncate=6.0)
    smooth /= float(np.prod(spacing))
    values = np.empty(len(grid.queries))
    # Chunked coordinate transforms limit extra temporary memory for 3D grids.
    for start in range(0, len(values), 200_000):
        queries = grid.queries[start:start + 200_000]
        coords = (((queries - fit.mean) @ fit.inverse_chol.T - fit.lower)
                  / spacing)
        values[start:start + len(queries)] = map_coordinates(
            smooth, coords.T, order=1, mode="constant", cval=0.0,
            prefilter=False
        ) / fit.determinant
    return np.maximum(values.reshape(grid.shape), 0.0)


def exact_moments(model: dict, t: float):
    """Exact Gaussian transient moments for either linear OU benchmark."""
    key = model["id"]
    if key not in ("ou1d", "ou2d"):
        return None
    p = model["params"]
    initial_mean = np.asarray(model.get("initial_mean", [0.] * model["dim"]))
    initial_cov = np.diag(np.asarray(model["initial_std"], dtype=float) ** 2)
    if key == "ou1d":
        lam = float(p.get("lambda", p.get("lam", 0.0)))
        sigma = float(p["sigma"] if "sigma" in p else math.sqrt(2.0 * p["D"]))
        decay = math.exp(-lam * t)
        variance = initial_cov[0, 0] * decay ** 2
        variance += (sigma * sigma * t if abs(lam) < 1e-14 else
                     sigma * sigma * (-math.expm1(-2.0 * lam * t)) / (2.0 * lam))
        return initial_mean * decay, np.asarray([[variance]])
    A = np.asarray([[0., 1.], [-float(p["K"]), -float(p["C"])]])
    sigma = float(p["sigma"])
    Q = np.asarray([[0., 0.], [0., sigma * sigma]])
    # Van Loan block exponential: upper-right block times Phi^T is the
    # finite-time controllability Gramian, including degenerate diffusion.
    block = np.block([[A, Q], [np.zeros_like(A), -A.T]])
    transition = expm(block * float(t))
    Phi = transition[:2, :2]
    covariance = Phi @ initial_cov @ Phi.T + transition[:2, 2:] @ Phi.T
    covariance = 0.5 * (covariance + covariance.T)
    np.linalg.cholesky(covariance)
    return Phi @ initial_mean, covariance


def exact_density(model: dict, grid: Grid, t: float):
    moments = exact_moments(model, t)
    if moments is None:
        return None
    mean, covariance = moments
    delta = grid.queries - mean
    inverse = np.linalg.inv(covariance)
    exponent = np.einsum("ni,ij,nj->n", delta, inverse, delta)
    scale = (2.0 * np.pi) ** (len(mean) / 2.0) * np.sqrt(np.linalg.det(covariance))
    return (np.exp(-0.5 * exponent) / scale).reshape(grid.shape)


def exact_score(model: dict, queries, t: float):
    moments = exact_moments(model, t)
    if moments is None:
        return None
    mean, covariance = moments
    q = np.asarray(queries, dtype=float)
    if q.ndim == 1 and len(mean) == 1:
        q = q[:, None]
    return -(q - mean) @ np.linalg.inv(covariance).T


def reference_bundle(points, grid: Grid, blocks=8, mesh_size=193) -> dict:
    """Reference KDE plus blockwise sampling uncertainty at common bandwidth.

    The standard error is the sample standard deviation of independent
    block estimates divided by sqrt(number of blocks). Conditional on the
    fitted bandwidth/geometry, the block average equals the full KDE up to
    roundoff for equal-size blocks. Unequal remainders are avoided by using
    an exactly divisible reference prefix and recording its size.
    """
    points = _points(points)
    blocks = int(blocks)
    if blocks < 2 or len(points) < 2 * blocks:
        raise ValueError("Reference uncertainty requires at least two nontrivial blocks")
    original_count = len(points)
    usable = (original_count // blocks) * blocks
    points = points[:usable]
    fit = fit_kde(points)
    mean = np.zeros(grid.shape)
    m2 = np.zeros(grid.shape)
    block_n = usable // blocks
    for k in range(blocks):
        estimate = density(points[k * block_n:(k + 1) * block_n], None,
                           grid, fit=fit, mesh_size=mesh_size)
        delta = estimate - mean
        mean += delta / (k + 1)
        m2 += delta * (estimate - mean)
    standard_error = np.sqrt(np.maximum(m2 / (blocks - 1), 0.0) / blocks)
    rse = np.divide(standard_error, mean,
                    out=np.full(grid.shape, np.inf), where=mean > 0)
    peak = float(mean.max())
    density_tail = (mean >= 1e-4 * peak) & (mean <= 1e-2 * peak)
    tail = density_tail & (rse <= 0.25)
    diagnostics = {
        "reference_N": usable, "discarded_reference_remainder": original_count - usable,
        "reference_blocks": blocks, "reference_block_N": block_n,
        "reference_mass": float(mean.sum() * grid.volume),
        "candidate_tail_cells": int(density_tail.sum()),
        "resolved_tail_cells": int(tail.sum()),
        "resolved_tail_fraction": float(tail.sum() / max(density_tail.sum(), 1)),
        "reference_bandwidth_h": fit.h,
        "minimum_kernel_width_in_mesh_cells": float(
            np.min(fit.h / ((fit.upper - fit.lower) /
                           (max(int(mesh_size), 2049 if len(grid.shape) == 1 else
                                257 if len(grid.shape) == 2 else 193) - 1))))
    }
    return {"density": mean, "relative_se": rse, "tail_mask": tail,
            "diagnostics": diagnostics, "fit": fit}


def metrics(rho, ref, grid: Grid, tail_mask=None) -> dict:
    rho, ref = np.asarray(rho, float), np.asarray(ref, float)
    if rho.shape != grid.shape or ref.shape != grid.shape:
        raise ValueError("Density metric shape mismatch")
    if (not np.isfinite(rho).all() or not np.isfinite(ref).all()
            or np.any(rho < 0) or np.any(ref < 0)):
        raise ValueError("Density metrics require finite nonnegative fields")
    peak = float(ref.max())
    if peak <= 0 or rho.sum() <= 0:
        raise ValueError("Cannot compare a zero-mass density")
    active = ref >= 1e-6 * peak
    if tail_mask is None:
        tail_mask = (ref >= 1e-4 * peak) & (ref <= 1e-2 * peak)
    tail_mask = np.asarray(tail_mask, bool)
    if tail_mask.shape != grid.shape:
        raise ValueError("Tail mask does not agree with evaluation grid")
    delta = rho - ref
    floor = 1e-12 * peak
    log_delta = np.log(np.maximum(rho, floor)) - np.log(np.maximum(ref, floor))
    tail_den = float(np.sum(ref[tail_mask] ** 2))
    normalized_p = rho / rho.sum()
    normalized_q = ref / ref.sum()
    midpoint = 0.5 * (normalized_p + normalized_q)
    pmask, qmask = normalized_p > 0, normalized_q > 0
    js = 0.5 * np.sum(normalized_p[pmask] * np.log(normalized_p[pmask] / midpoint[pmask]))
    js += 0.5 * np.sum(normalized_q[qmask] * np.log(normalized_q[qmask] / midpoint[qmask]))
    return {
        "E_p": float(np.sqrt(np.sum(delta * delta) / np.sum(ref * ref))),
        "E_tail": float(np.sqrt(np.sum(delta[tail_mask] ** 2) / tail_den))
                    if tail_den > 0 else float("nan"),
        "E_logp": float(np.sqrt(np.mean(log_delta[active] ** 2))),
        "E_tail_logp": float(np.sqrt(np.mean(log_delta[tail_mask] ** 2)))
                         if tail_mask.any() else float("nan"),
        "JS": float(max(js, 0.0)),
        "L1": float(np.sum(np.abs(delta)) * grid.volume),
        "mass": float(np.sum(rho) * grid.volume),
        "reference_mass": float(np.sum(ref) * grid.volume),
        "tail_cells": int(tail_mask.sum()), "active_cells": int(active.sum()),
    }


def fuse(core, tail, grid: Grid, thresholds):
    """Overlap-calibrated output reconstruction, as specified in Section 2.

    The explicit overlap averaging weights are chi*(1-chi). They depend
    only on the estimated physical core density and are fixed before
    calibration. This is an empirical reconstruction operation, not an
    additional likelihood-ratio correction.
    """
    core, tail = np.asarray(core, float), np.asarray(tail, float)
    if core.shape != grid.shape or tail.shape != grid.shape:
        raise ValueError("Fusion shape mismatch")
    if (not np.isfinite(core).all() or not np.isfinite(tail).all()
            or np.any(core < 0) or np.any(tail < 0) or core.max() <= 0):
        raise ValueError("Fusion requires nonnegative finite component densities")
    if isinstance(thresholds, dict):
        gamma_c, gamma_t = thresholds["gamma_c"], thresholds["gamma_t"]
    else:
        gamma_c, gamma_t = thresholds
    if not 0 < gamma_t < gamma_c < 1:
        raise ValueError("Fusion thresholds require 0 < gamma_t < gamma_c < 1")
    peak = float(core.max())
    eps = 1e-12 * peak
    rho_coordinate = -np.log((core + eps) / (peak + eps))
    rc, rt = -math.log(gamma_c), -math.log(gamma_t)
    eta = np.clip((rho_coordinate - rc) / (rt - rc), 0.0, 1.0)
    chi = eta * eta * (3.0 - 2.0 * eta)
    overlap = (rho_coordinate > rc) & (rho_coordinate < rt)
    ratios = np.log((core[overlap] + eps) / (tail[overlap] + eps))
    averaging_weights = (chi * (1.0 - chi))[overlap]
    valid = np.isfinite(ratios) & (averaging_weights > 0)
    ratios, averaging_weights = ratios[valid], averaging_weights[valid]
    overlap_count = len(ratios)
    if overlap_count == 0:
        raise ValueError("Empty overlap: no calibrated SIPF density was produced")
    if overlap_count >= 20:
        lo, hi = np.percentile(ratios, [10.0, 90.0])
        retained = (ratios >= lo) & (ratios <= hi)
        ratios, averaging_weights = ratios[retained], averaging_weights[retained]
    log_alpha = float(np.dot(averaging_weights, ratios) / averaging_weights.sum())
    log_alpha = float(np.clip(log_alpha, -4.0, 4.0))
    alpha = math.exp(log_alpha)
    blend = (1.0 - chi) * core + chi * alpha * tail
    C = float(blend.sum() * grid.volume)
    if not np.isfinite(C) or C <= 0:
        raise ValueError("Fused reconstruction has invalid mass")
    output = blend / C
    diagnostics = {
        "alpha": alpha, "log_alpha": log_alpha, "C": C,
        "core_mass": float(core.sum() * grid.volume),
        "tail_mass": float(tail.sum() * grid.volume),
        "fused_mass": float(output.sum() * grid.volume),
        "overlap_cells": overlap_count, "retained_overlap_cells": len(ratios),
        "core_region_cells": int(np.sum(chi == 0.0)),
        "tail_region_cells": int(np.sum(chi == 1.0)),
        "overlap_rule": "chi*(1-chi); 10th--90th percentile log-ratio trim if >=20 cells",
        "gamma_c": float(gamma_c), "gamma_t": float(gamma_t),
    }
    return output, diagnostics


def sample_moments(points, weights=None):
    points = _points(points)
    w = ordinary_weights(weights, len(points))
    mean = w @ points
    centered = points - mean
    return mean, (centered.T * w) @ centered


