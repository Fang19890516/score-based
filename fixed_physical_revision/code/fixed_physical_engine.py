"""Fixed-physical-count PF/PT/SIPF engine using the unchanged study algorithms.

Only this wrapper is new. Score propagation, terminal KDEs, likelihood
normalization, and calibrated fusion call the versioned solver/analysis modules.
Importing this module does not launch a simulation. Diagnostic checkpoints and
reference/error evaluation are excluded from the five measured cost components.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from analysis_tools import density, fuse, normalized_weights
from reference_data import fingerprint, json_default, save_npz, write_json
from solver import METHOD_SETTINGS, integrate_pf, integrate_sde, warmup

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = (
    "physical_propagation_seconds", "physical_kde_seconds",
    "auxiliary_propagation_seconds", "is_kde_seconds", "fusion_seconds",
)


def engine_hashes():
    return {name: hashlib.sha256((ROOT / "code" / name).read_bytes()).hexdigest()
            for name in ("models.py", "solver.py", "analysis_tools.py",
                         "fixed_physical_engine.py")}


def _timings(**values):
    result = {key: float(values.get(key, 0.0)) for key in COMPONENTS}
    result["total_seconds"] = float(sum(result.values()))
    return result


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _grid_identity(grid):
    return dict(shape=list(grid.shape), steps=np.asarray(grid.steps).tolist(),
                centers_sha256=[_array_hash(axis) for axis in grid.centers])


def _request(model, count, seed, dt, method, grid, **extra):
    steps = int(round(float(model["T"]) / float(dt)))
    if dt <= 0 or steps < 1 or abs(steps * dt - float(model["T"])) > 1e-9:
        raise ValueError("T must be a positive integer multiple of dt")
    return dict(model=model, method=method, N=int(count), seed=int(seed),
                dt=float(dt), actual_steps=steps,
                terminal_positions="float32 after propagation, float64 for KDE",
                reporting_grid=_grid_identity(grid),
                reporting_KDE="unchanged analysis_tools.density; mesh_size=193 with dimension minimums",
                source_hashes=engine_hashes(), **extra)


def _cache_paths(cache_path):
    path = Path(cache_path).resolve()
    if path.suffix != ".npz":
        raise ValueError("cache_path must name an .npz file")
    return path, path.with_suffix(".json")


def _load_cache(cache_path, request):
    path, metadata_path = _cache_paths(cache_path)
    if not path.exists() and not metadata_path.exists():
        return None
    if not path.is_file() or not metadata_path.is_file():
        raise ValueError(f"Incomplete terminal checkpoint: {path}")
    started = time.perf_counter()
    saved = json.loads(metadata_path.read_text())
    request_hash = fingerprint(request)
    if saved["request_hash"] != request_hash:
        raise ValueError(f"Stale terminal checkpoint: {path}")
    with np.load(path, allow_pickle=False) as archive:
        estimate = archive["density"].copy()
        if _array_hash(estimate) != saved["density_sha256"]:
            raise ValueError(f"Changed checkpoint density: {path}")
        points = archive["points"]
        if (points.shape != (request["N"], request["model"]["dim"])
                or points.dtype != np.dtype("float32")
                or _array_hash(points) != saved["points_sha256"]):
            raise ValueError(f"Changed checkpoint terminal particles: {path}")
        if "logweights_sha256" in saved:
            ell = archive["logweights"]
            if ell.shape != (request["N"],) or _array_hash(ell) != saved["logweights_sha256"]:
                raise ValueError(f"Changed checkpoint likelihoods: {path}")
    metadata = saved["metadata"].copy()
    metadata["cache_hit"] = True
    metadata["checkpoint_load_seconds"] = float(time.perf_counter() - started)
    return dict(density=estimate, metadata=metadata, timings=saved["timings"],
                diagnostics=saved["diagnostics"], cache_path=str(path),
                request_hash=request_hash, cache_hit=True)


def _save_result(cache_path, request, points, estimate, metadata, timings,
                 diagnostics, logweights=None):
    path, metadata_path = _cache_paths(cache_path)
    request_hash = fingerprint(request)
    metadata.update(request=request, request_hash=request_hash, cache_hit=False)
    arrays = dict(points=points, density=estimate)
    if logweights is not None:
        arrays["logweights"] = logweights
    started = time.perf_counter()
    save_npz(path, **arrays)
    saved = dict(request_hash=request_hash, metadata=metadata, timings=timings,
                 diagnostics=diagnostics, points_sha256=_array_hash(points),
                 density_sha256=_array_hash(estimate))
    if logweights is not None:
        saved["logweights_sha256"] = _array_hash(logweights)
    saved["checkpoint_npz_write_seconds"] = float(time.perf_counter() - started)
    write_json(metadata_path, saved)
    metadata["checkpoint_npz_write_seconds"] = saved["checkpoint_npz_write_seconds"]
    return dict(density=estimate, metadata=metadata, timings=timings,
                diagnostics=diagnostics, cache_path=str(path),
                request_hash=request_hash, cache_hit=False)


def run_physical(model, N, method, seed, grid, cache_path, dt=.01):
    """Propagate exactly N PF or PT particles and reconstruct their terminal KDE.

    Both methods receive the same initial seed when paired by the orchestrator.
    ``physical_propagation_seconds`` includes the required terminal float32 cast;
    ``physical_kde_seconds`` includes its conversion back to float64 for reporting.
    A cache hit returns the original measured times, not the checkpoint read time.
    """
    if method not in ("conventional", "peak_tail") or int(N) < 2:
        raise ValueError("Choose conventional/peak_tail and N >= 2")
    request = _request(model, N, seed, dt, method, grid,
                       score_grid=int(model["score_grid"]),
                       score_settings=METHOD_SETTINGS.copy())
    previous = _load_cache(cache_path, request)
    if previous is not None:
        return previous
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        result = integrate_pf(model, int(N), method, int(seed), dt=float(dt),
                              grid=int(model["score_grid"]), times=[float(model["T"])])
        points = result["snapshots"][-1].astype(np.float32)
        propagation_seconds = time.perf_counter() - started
        solver_metadata = result["metadata"]
        del result
        started = time.perf_counter()
        estimate = density(points.astype(np.float64), None, grid)
        kde_seconds = time.perf_counter() - started
    timings = _timings(physical_propagation_seconds=propagation_seconds,
                       physical_kde_seconds=kde_seconds)
    metadata = dict(model=model["id"], case=int(model.get("case", 0)),
                    N=int(N), Nphysical=int(N), M=0, Nis=0, seed=int(seed),
                    method=method, dt=float(dt), actual_steps=request["actual_steps"],
                    score_grid=int(model["score_grid"]), solver=solver_metadata,
                    terminal_positions_cast=request["terminal_positions"],
                    numerical_library_threads=1,
                    timing_definition="measured physical propagation including float32 cast + terminal KDE including float64 conversion; checkpoint/error evaluation excluded",
                    reporting_density_normalized=False)
    diagnostics = dict(ESS=float(N), ESS_fraction=1.0,
                       weighted_density_mass=float(estimate.sum() * grid.volume),
                       state_clipping=False, likelihood_clipping=False,
                       nonfinite_terminal_states=0,
                       numerical_failure_bound=solver_metadata["numerical_failure_bound"])
    return _save_result(cache_path, request, points, estimate, metadata,
                        timings, diagnostics)


def _finite_exp(value):
    if value > math.log(np.finfo(float).max):
        return None
    return float(math.exp(value))


def run_auxiliary(model, M, seed, grid, cache_path, dt=.01, kappa=1.2, vs=.25):
    """Directly simulate an independent controlled SDE at its actual count M.

    No trajectory prefix, shared larger realization, or scaled runtime is used.
    The seed must be selected explicitly by the caller for each allocation.
    Likelihood normalization and reporting conversion are inside IS-KDE timing.
    """
    if int(M) < 2:
        raise ValueError("Weighted terminal KDE needs M >= 2")
    request = _request(model, M, seed, dt, "controlled_IS", grid,
                       proposal=dict(kappa=float(kappa), v_s=float(vs)),
                       fresh_count_simulation=True)
    previous = _load_cache(cache_path, request)
    if previous is not None:
        return previous
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        result = integrate_sde(model, int(M), int(seed), dt=float(dt),
                               controlled=True, times=[float(model["T"])],
                               kappa=float(kappa), vs=float(vs))
        points = result["snapshots"][-1].astype(np.float32)
        logweights = result["logweights"][-1]
        propagation_seconds = time.perf_counter() - started
        solver_metadata = result["metadata"]
        del result
        started = time.perf_counter()
        weights = normalized_weights(logweights)
        estimate = density(points.astype(np.float64), weights, grid)
        kde_seconds = time.perf_counter() - started
    timings = _timings(auxiliary_propagation_seconds=propagation_seconds,
                       is_kde_seconds=kde_seconds)
    # These additional reporting diagnostics are outside the algorithm timings;
    # the solver's intrinsic likelihood checks remain in its propagation timer.
    log_mean = float(logsumexp(logweights) - math.log(int(M)))
    ess = float(1. / np.dot(weights, weights))
    mean_se_factor_squared = max(float(M) / ess - 1., 0.) / (int(M) - 1)
    log_mean_se = (log_mean + .5 * math.log(mean_se_factor_squared)
                   if mean_se_factor_squared > 0 else None)
    mean_se = _finite_exp(log_mean_se) if log_mean_se is not None else 0.
    diagnostics = dict(ESS=float(1. / np.dot(weights, weights)),
                       ESS_fraction=float(1. / (int(M) * np.dot(weights, weights))),
                       ess=float(1. / np.dot(weights, weights)),
                       ess_fraction=float(1. / (int(M) * np.dot(weights, weights))),
                       raw_weight_mean=_finite_exp(log_mean), log_mean_weight=log_mean,
                       raw_weight_mean_se=mean_se,
                       log_raw_weight_mean_se=log_mean_se,
                       raw_weight_min=_finite_exp(float(logweights.min())),
                       raw_weight_max=_finite_exp(float(logweights.max())),
                       min_logweight=float(logweights.min()),
                       max_logweight=float(logweights.max()),
                       max_logweight_shift=float(logweights.max()),
                       normalized_weight_sum=float(weights.sum()),
                       max_normalized_weight=float(weights.max()),
                       weighted_density_mass=float(estimate.sum() * grid.volume),
                       likelihood_clipping=False, state_clipping=False,
                       nonfinite_logweights=int(np.count_nonzero(~np.isfinite(logweights))),
                       nonfinite_terminal_states=0,
                       numerical_failure_bound=solver_metadata["numerical_failure_bound"])
    metadata = dict(model=model["id"], case=int(model.get("case", 0)),
                    N=int(M), M=int(M), Nis=int(M), Nphysical=0, seed=int(seed),
                    method="controlled_IS", dt=float(dt), actual_steps=request["actual_steps"],
                    solver=solver_metadata, proposal=request["proposal"],
                    terminal_positions_cast=request["terminal_positions"],
                    numerical_library_threads=1, fresh_count_simulation=True,
                    timing_definition="measured actual-M controlled propagation including float32 cast + weighted KDE including float64 conversion and likelihood normalization; checkpoint/additional diagnostics/errors excluded",
                    reporting_density_normalized=False)
    return _save_result(cache_path, request, points, estimate, metadata,
                        timings, diagnostics, logweights=logweights)


def reconstruct_sipf(core_result, auxiliary_result, model, grid):
    """Fuse the fixed PT core with one separately simulated auxiliary density.

    The unchanged fusion function explicitly normalizes the final blend.
    The returned cost charges the full measured PT propagation/KDE at every M;
    it is a sum of observed components, not an isolated simultaneous fresh run.
    """
    if core_result["metadata"]["method"] != "peak_tail":
        raise ValueError("SIPF requires the peak-tail PF physical core")
    if auxiliary_result["metadata"]["method"] != "controlled_IS":
        raise ValueError("SIPF requires a controlled-SDE density")
    if core_result["metadata"]["model"] != model["id"] or auxiliary_result["metadata"]["model"] != model["id"]:
        raise ValueError("SIPF components belong to different models")
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        estimate, fusion_diagnostics = fuse(core_result["density"],
                                            auxiliary_result["density"], grid,
                                            model["fusion_thresholds"])
        fusion_seconds = time.perf_counter() - started
    timings = _timings(**{key: core_result["timings"][key]
                         + auxiliary_result["timings"][key]
                         + (fusion_seconds if key == "fusion_seconds" else 0.)
                         for key in COMPONENTS})
    N = int(core_result["metadata"]["N"])
    M = int(auxiliary_result["metadata"]["M"])
    request = dict(model=model["id"], case=int(model.get("case", 0)),
                   physical_request_hash=core_result["request_hash"],
                   auxiliary_request_hash=auxiliary_result["request_hash"],
                   fusion_thresholds=model["fusion_thresholds"],
                   source_hashes=engine_hashes())
    request_hash = fingerprint(request)
    metadata = dict(method="sipf", model=model["id"], case=int(model.get("case", 0)),
                    N=N, Nphysical=N, M=M, Nis=M, Ntotal=N + M, r=M / (N + M),
                    physical_seed=core_result["metadata"]["seed"],
                    auxiliary_seed=auxiliary_result["metadata"]["seed"],
                    dt=core_result["metadata"]["dt"],
                    auxiliary_dt=auxiliary_result["metadata"]["dt"],
                    actual_steps=core_result["metadata"]["actual_steps"],
                    shared_physical_core_hash=core_result["request_hash"],
                    auxiliary_request_hash=auxiliary_result["request_hash"],
                    core_timings=core_result["timings"].copy(),
                    auxiliary_timings=auxiliary_result["timings"].copy(),
                    request=request, request_hash=request_hash,
                    reporting_density_normalized=True,
                    timing_definition="sum of directly measured full PT propagation/core KDE, actual-M controlled propagation/weighted KDE, and fusion; no cost amortization or count scaling; component reuse is explicit")
    diagnostics = dict(auxiliary_result["diagnostics"], fusion=fusion_diagnostics,
                       fusion_calibration_bound_active=bool(abs(fusion_diagnostics["log_alpha"]) >= 4. - 1e-12),
                       fusion_log_alpha_bound=4.)
    return dict(density=estimate, metadata=metadata, timings=timings,
                diagnostics=diagnostics, request_hash=request_hash,
                cache_path=None, cache_hit=False)


def warmup_engine():
    """Compile Numba kernels and exercise reporting paths outside production timers."""
    from analysis_tools import make_grid
    from models import get_case
    with threadpool_limits(limits=1):
        warmup()
        model = get_case("ou1d", 0)
        grid = make_grid(model, shape=[81])
        points = np.linspace(-.5, .5, 32)[:, None]
        core = density(points, None, grid)
        tail = density(points * 1.5, normalized_weights(np.zeros(32)), grid)
        fuse(core, tail, grid, model["fusion_thresholds"])
