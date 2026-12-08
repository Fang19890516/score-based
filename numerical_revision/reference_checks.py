"""Coupled nonlinear reference-step and PF-mesh sensitivity measurements.

Examples (execute after the production code/configuration has been frozen)::

    python reference_checks.py --reference --primary-results results \
        --output results/reference_checks.json
    python reference_checks.py --mesh --output results/mesh_checks.json

The coarse reference step receives exactly the sum of two fine Brownian
increments, and both paths start from the same unmodified initial vector.
Coarse/fine densities use one Gaussian KDE bandwidth and one evaluation grid.
The reported differences are measurements, not pass thresholds or convergence
orders. A blockwise sampling-error indicator is conditional on that shared
bandwidth and geometry, and does not quantify KDE smoothing bias.

The mesh check reruns its interacting PF ensemble independently at each mesh,
with the same initial points. Its smaller N is explicitly reported and must not
be interpreted as a spatial-error bound for every production ensemble.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
from numba import njit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import get_case
    from solver import _parameter_array, initial_samples, integrate_pf
    from analysis_tools import density, fit_kde, make_grid
else:
    from .models import get_case
    from .solver import _parameter_array, initial_samples, integrate_pf
    from .analysis_tools import density, fit_kde, make_grid

ROOT = Path(__file__).resolve().parent


@njit(cache=True)
def _advance_nonlinear(points, index, p, dt, dW):
    """One simultaneous-old-state EM update using solver.py's parameter order."""
    kind = int(p[0])
    x, v = points[index, 0], points[index, 1]
    if kind == 2:
        omega, zeta, epsilon, diffusivity = p[5], p[6], p[7], p[8]
        points[index, 0] = x + v*dt
        points[index, 1] = (v + (-2*zeta*omega*v-omega*omega*x
                                + epsilon*(1-v*v)*v)*dt
                             + math.sqrt(2*diffusivity)*dW)
    elif kind == 3:
        h = points[index, 2]
        mass, damping, stiffness, alpha = p[9], p[10], p[11], p[12]
        A, beta, gamma, power, diffusivity = p[13], p[14], p[15], p[16], p[17]
        points[index, 0] = x + v*dt
        points[index, 1] = (v + (-damping*v-stiffness*x-alpha*h)*dt/mass
                             + math.sqrt(2*diffusivity)*dW)
        points[index, 2] = (h + (A*v-beta*abs(v)*abs(h)**(power-1)*h
                                - gamma*v*abs(h)**power)*dt)
    else:
        raise ValueError("Coupled nonlinear check expects Rayleigh or Bouc-Wen")


@njit(cache=True)
def _coupled_reference(initial, parameters, dt_coarse, coarse_steps, rng_seed):
    """Return paired terminal states with exact Brownian-increment aggregation."""
    np.random.seed(rng_seed)
    coarse, fine = initial.copy(), initial.copy()
    half = .5*dt_coarse
    scale = math.sqrt(half)
    for step in range(coarse_steps):
        for i in range(len(initial)):
            dW1 = scale*np.random.standard_normal()
            dW2 = scale*np.random.standard_normal()
            _advance_nonlinear(fine, i, parameters, half, dW1)
            _advance_nonlinear(fine, i, parameters, half, dW2)
            _advance_nonlinear(coarse, i, parameters, dt_coarse, dW1+dW2)
    return coarse, fine


def _moments(points):
    mean = np.mean(points, axis=0)
    centered = points-mean
    return mean, centered.T @ centered / len(points)


def _relative_norm(delta, reference):
    return float(np.linalg.norm(delta)/max(float(np.linalg.norm(reference)), 1e-15))


def _paired_state_diagnostics(coarse, fine):
    mean_c, covariance_c = _moments(coarse)
    mean_f, covariance_f = _moments(fine)
    delta = coarse-fine
    return {
        "coarse_mean": mean_c,
        "fine_mean": mean_f,
        "paired_mean_difference": np.mean(delta, axis=0),
        "paired_mean_difference_standard_error": np.std(delta, axis=0, ddof=1)/math.sqrt(len(delta)),
        "coarse_covariance": covariance_c,
        "fine_covariance": covariance_f,
        "covariance_difference": covariance_c-covariance_f,
        "relative_covariance_difference": _relative_norm(covariance_c-covariance_f, covariance_f),
        "rms_state_difference": float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))),
        "rms_coordinate_differences": np.sqrt(np.mean(delta*delta, axis=0)),
        "relative_rms_state_difference": float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))
                                                  /max(np.sqrt(np.mean(np.sum(fine*fine, axis=1))), 1e-15)),
        "coarse_maximum_abs_state": np.max(np.abs(coarse), axis=0),
        "fine_maximum_abs_state": np.max(np.abs(fine), axis=0),
    }


def _finite(points):
    if not np.isfinite(points).all() or np.max(np.abs(points)) > 1e6:
        raise FloatingPointError("Nonfinite state or declared 1e6 numerical failure bound reached")


def _reference_points(primary_results, model):
    if primary_results is None:
        return None, None
    path = Path(primary_results)/"references"/f"{model['name']}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Primary reference cache is unavailable: {path}")
    with np.load(path, allow_pickle=False) as data:
        times = data["times"]
        indices = np.flatnonzero(np.isclose(times, model["T"], rtol=0, atol=1e-9))
        if len(indices) != 1:
            raise ValueError("Primary cache does not contain exactly one terminal snapshot")
        points = np.asarray(data["snapshots"][int(indices[0])], dtype=float)
        metadata = json.loads(str(data["meta"])) if "meta" in data else {}
    _finite(points)
    return points, {"file": str(path), "N": len(points), "metadata": metadata}


def _common_density_check(coarse, fine, model, sampling_reference=None,
                          blocks=8, mesh_size=193):
    """Compare paired densities and a conditional blockwise sampling indicator."""
    grid = make_grid(model)
    source = fine if sampling_reference is None else sampling_reference
    fit = fit_kde(source)
    # Preserve the same H while expanding its numerical mesh if either paired
    # sample extends beyond the source sample's Gaussian truncation margin.
    combined_white = np.vstack(((coarse-fit.mean) @ fit.inverse_chol.T,
                                (fine-fit.mean) @ fit.inverse_chol.T))
    lower = np.minimum(fit.lower, combined_white.min(axis=0)-6*fit.h)
    upper = np.maximum(fit.upper, combined_white.max(axis=0)+6*fit.h)
    fit = replace(fit, lower=lower, upper=upper)
    rho_coarse = density(coarse, None, grid, fit=fit, mesh_size=mesh_size)
    rho_fine = density(fine, None, grid, fit=fit, mesh_size=mesh_size)
    delta = rho_coarse-rho_fine
    result = {
        "evaluation_grid": list(grid.shape),
        "evaluation_domain": model["evaluation_domain"],
        "reporting_mesh_size_requested": int(mesh_size),
        "common_bandwidth_h": float(fit.h),
        "common_covariance": fit.covariance,
        "coarse_captured_mass": float(rho_coarse.sum()*grid.volume),
        "fine_captured_mass": float(rho_fine.sum()*grid.volume),
        "relative_L2_coarse_fine_density_difference": _relative_norm(delta, rho_fine),
        "L1_coarse_fine_density_difference": float(np.abs(delta).sum()*grid.volume),
        "maximum_absolute_density_difference": float(np.max(np.abs(delta))),
        "normalization_applied": False,
    }
    if blocks >= 2:
        usable = len(source)//blocks*blocks
        if usable < 2*blocks:
            raise ValueError("Sampling uncertainty needs at least two samples per block")
        block_count = usable//blocks
        block_mean, block_m2 = np.zeros(grid.shape), np.zeros(grid.shape)
        for b in range(blocks):
            estimate = density(source[b*block_count:(b+1)*block_count], None,
                               grid, fit=fit, mesh_size=mesh_size)
            difference = estimate-block_mean
            block_mean += difference/(b+1)
            block_m2 += difference*(estimate-block_mean)
        stderr = np.sqrt(np.maximum(block_m2/(blocks-1), 0.)/blocks)
        stderr_norm = float(np.linalg.norm(stderr))
        result["sampling_reference"] = {
            "N": int(usable), "blocks": int(blocks), "block_N": int(block_count),
            "discarded_remainder": int(len(source)-usable),
            "source": "paired fine-step ensemble" if sampling_reference is None else "independent production reference",
            "captured_mass": float(block_mean.sum()*grid.volume),
            "relative_L2_pointwise_standard_error_indicator": _relative_norm(stderr, block_mean),
            "density_step_difference_over_pointwise_SE_norm": float(np.linalg.norm(delta)/max(stderr_norm, 1e-15)),
            "interpretation": "Integrated pointwise sampling-SE indicator conditional on common H and mesh; excludes bandwidth bias.",
        }
    return result


def reference_step_check(model_id, n=100000, dt=.0025, seed=2026120899,
                         primary_results=None, blocks=8, mesh_size=193):
    model = get_case(model_id, 0)
    if model_id not in ("rayleigh", "bouc_wen"):
        raise ValueError("Reference refinement covers the nonlinear baseline cases")
    n, steps = int(n), int(round(model["T"]/dt))
    if n < 2 or dt <= 0 or abs(steps*dt-model["T"]) > 1e-9:
        raise ValueError("Invalid count or coarse reference time step")
    started = time.perf_counter()
    initial = initial_samples(model, n, seed)
    rng_seed = int((int(seed)^0x61B8A729)&0xffffffff)
    coarse, fine = _coupled_reference(initial, _parameter_array(model), float(dt), steps, rng_seed)
    _finite(coarse)
    _finite(fine)
    primary, primary_meta = _reference_points(primary_results, model)
    return dict(
        model=model_id, case=0, N=n, T=model["T"], coarse_dt=float(dt), fine_dt=float(dt/2),
        initial_seed=int(seed), wiener_seed=rng_seed,
        coupling="Each coarse increment is the exact sum of its two fine increments; identical initial states.",
        integrator="Euler--Maruyama, simultaneous old-state physical drift",
        paired_terminal=_paired_state_diagnostics(coarse, fine),
        density=_common_density_check(coarse, fine, model, primary, blocks, mesh_size),
        primary_reference_cache=primary_meta,
        runtime_seconds=float(time.perf_counter()-started),
        pass_threshold=None,
        interpretation="Measured representative time-step sensitivity; no convergence order or exact-reference claim.",
    )


def mesh_check(n=3000, dt=.01, grids=(65,97), seed=2026120901,
               method="peak_tail", mesh_size=193):
    model = get_case("bouc_wen", 0)
    if len(grids) != 2 or int(grids[1]) <= int(grids[0]):
        raise ValueError("Specify a coarse and strictly finer PF mesh")
    started = time.perf_counter()
    trajectories = [integrate_pf(model, int(n), method, int(seed), dt=float(dt),
                                 grid=int(g), times=[model["T"]]) for g in grids]
    coarse, fine = [result["snapshots"][-1] for result in trajectories]
    _finite(coarse)
    _finite(fine)
    return dict(
        model="bouc_wen", case=0, N=int(n), T=model["T"], dt=float(dt),
        score_grids=[int(g) for g in grids], seed=int(seed), method=method,
        initial_coupling="The same N initial vectors, independently propagated at each score mesh.",
        paired_terminal=_paired_state_diagnostics(coarse, fine),
        density=_common_density_check(coarse, fine, model, None, blocks=0, mesh_size=mesh_size),
        solver_metadata=[result["metadata"] for result in trajectories],
        runtime_seconds=float(time.perf_counter()-started),
        pass_threshold=None,
        interpretation="Mesh sensitivity at the stated smaller N; not a bound for all production cases or counts.",
    )


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--mesh", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["rayleigh", "bouc_wen"], default=["rayleigh", "bouc_wen"])
    parser.add_argument("--n", type=int, default=100000)
    parser.add_argument("--dt", type=float, default=.0025)
    parser.add_argument("--seed", type=int, default=2026120899)
    parser.add_argument("--primary-results", type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--density-mesh", type=int, default=193)
    parser.add_argument("--mesh-n", type=int, default=3000)
    parser.add_argument("--mesh-grids", type=int, nargs=2, default=[65,97])
    parser.add_argument("--mesh-method", choices=["conventional", "peak_tail"], default="peak_tail")
    parser.add_argument("--output", type=Path, default=ROOT/"results/reference_checks.json")
    args = parser.parse_args(argv)
    if not (args.reference or args.mesh):
        parser.error("Select --reference, --mesh, or both")
    report = {
        "version": "2026-12-08-two-branch-SIPF-sensitivity",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": vars(args),
        "solver_source_sha256": hashlib.sha256((ROOT/"solver.py").read_bytes()).hexdigest(),
        "models_source_sha256": hashlib.sha256((ROOT/"models.py").read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "reference_step_checks": [], "mesh_check": None,
        "interpretation": "Sensitivity measurements with explicit statistical and KDE limitations; no manufactured pass threshold.",
    }
    if args.reference:
        for index, model_id in enumerate(args.models):
            print(f"Coupled reference refinement: {model_id}, N={args.n}", flush=True)
            result = reference_step_check(model_id, args.n, args.dt, args.seed+index,
                                          args.primary_results, args.blocks, args.density_mesh)
            report["reference_step_checks"].append(result)
            print(f"{model_id}: relative density difference = {result['density']['relative_L2_coarse_fine_density_difference']:.6g}", flush=True)
    if args.mesh:
        print(f"PF mesh refinement: Bouc-Wen N={args.mesh_n}, grids={args.mesh_grids}", flush=True)
        report["mesh_check"] = mesh_check(args.mesh_n, grids=args.mesh_grids,
                                          seed=args.seed+100, method=args.mesh_method,
                                          mesh_size=args.density_mesh)
        print(f"Mesh relative density difference = {report['mesh_check']['density']['relative_L2_coarse_fine_density_difference']:.6g}", flush=True)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp.json")
    temp.write_text(json.dumps(report, default=_json_value, indent=2, allow_nan=False)+"\n")
    temp.replace(args.output)
    print(f"Wrote {args.output}", flush=True)
    return report


if __name__ == "__main__":
    main()
