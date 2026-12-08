"""Production-N Bouc-Wen score-mesh sensitivity using frozen primary inputs.

Run from this directory::

    python production_mesh_check.py --results results

Only the 97^3 Peak-tail trajectory is newly simulated. The primary 65^3
trajectory, the 50,000-path auxiliary prefix, likelihoods, reference density,
resolved-tail mask, MCS comparator and IS-only comparator are frozen cached
inputs. Their byte hashes are checked again before writing the validation
report. The original primary files are never overwritten.

This is one paired representative case at the production particle count. It
quantifies sensitivity at that case; it is not a universal convergence claim.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from solver import integrate_pf
    from analysis_tools import density, fuse, make_grid, metrics, normalized_weights, sample_moments
else:
    from .solver import integrate_pf
    from .analysis_tools import density, fuse, make_grid, metrics, normalized_weights, sample_moments

ROOT = Path(__file__).resolve().parent


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _core_hash():
    return hashlib.sha256(b"".join((ROOT/name).read_bytes()
                                  for name in ("models.py", "solver.py"))).hexdigest()


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, default=_json_value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def _moments(points, weights=None):
    mean, covariance = sample_moments(points, weights)
    return {"mean": mean, "covariance": covariance}


def run(results, fine_grid=97, overwrite=False):
    results = Path(results).resolve()
    run_path = results/"runs/bouc_wen_case00_r00.npz"
    representative_path = results/"representatives/representative_bouc_wen.npz"
    inputs = [run_path, representative_path]
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)
    input_hashes = {str(path): _sha(path) for path in inputs}
    core_hash_before = _core_hash()
    with np.load(run_path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["meta"]))
        request = metadata["request"]
        model = request["model"]
        times = np.asarray(saved["times"], dtype=float)
        terminal = np.flatnonzero(np.isclose(times, model["T"], rtol=0, atol=1e-9))
        if len(terminal) != 1:
            raise ValueError("Primary run does not have exactly one terminal snapshot")
        ti = int(terminal[0])
        coarse_points = np.asarray(saved["peak_tail"][ti], dtype=float)
        auxiliary = np.asarray(saved["auxiliary"][ti], dtype=float)
        ell = np.asarray(saved["logweights"][ti], dtype=float)
    if request["core_hash"] != core_hash_before:
        raise ValueError("Production model/solver source hash differs from the cached run")
    seed = int(request["seed"])
    dt = float(request["dt"])
    if (model["id"] != "bouc_wen" or model["case"] != 0 or int(request["repeat"]) != 0
            or int(model["Npf"]) != len(coarse_points)):
        raise ValueError("Validation expects the production baseline Bouc-Wen repeat 0")
    coarse_grid = int(metadata["peak_tail"]["grid"])
    if fine_grid <= coarse_grid:
        raise ValueError("The requested validation mesh must be strictly finer than the primary mesh")
    with np.load(representative_path, allow_pickle=False) as saved:
        ref_model = json.loads(str(saved["model_json"]))
        ref_times = np.asarray(saved["times"], dtype=float)
        terminal = np.flatnonzero(np.isclose(ref_times, model["T"], rtol=0, atol=1e-9))
        if len(terminal) != 1:
            raise ValueError("Representative cache lacks its terminal reference")
        j = int(terminal[0])
        reference = np.asarray(saved["reference"][j], dtype=float)
        tail_mask = np.asarray(saved["tail_mask"][j], dtype=bool)
        frozen_fields = {key: np.asarray(saved[key][j], dtype=float)
                         for key in ("peak_tail", "sipf", "mcs", "is_only")}
        axes = [np.asarray(saved[f"axis{k}"], dtype=float) for k in range(model["dim"])]
    if ref_model != model:
        raise ValueError("Representative and raw-run model settings differ")
    grid = make_grid(model)
    if reference.shape != grid.shape or tail_mask.shape != grid.shape:
        raise ValueError("Reference and resolved-tail mask have inconsistent grid shapes")
    for original, generated in zip(axes, grid.centers):
        if not np.array_equal(original, generated):
            raise ValueError("Reconstructed evaluation grid differs from the primary reference grid")
    N, M = int(model["Npf"]), int(model["Nis"])
    if len(auxiliary) < M or ell.shape != (len(auxiliary),):
        raise ValueError("Cached auxiliary ensemble or likelihoods are inconsistent")
    fine_path = results/"production_mesh_check_fine.npz"
    expected_fine = {
        "model": model, "seed": seed, "dt": dt, "N": N,
        "fine_grid": int(fine_grid), "core_hash": core_hash_before,
        "input_sha256": input_hashes,
    }
    started = time.perf_counter()
    if fine_path.exists() and not overwrite:
        with np.load(fine_path, allow_pickle=False) as saved:
            fine_metadata = json.loads(str(saved["meta"]))
            if fine_metadata["request"] != expected_fine:
                raise ValueError("Existing validation trajectory settings differ; use --overwrite explicitly")
            fine_points = np.asarray(saved["peak_tail"][-1], dtype=float)
            fine_solver_metadata = fine_metadata["solver"]
        resumed = True
    else:
        print(f"Production mesh check: Peak-tail N={N}, grid={fine_grid}^3, seed={seed}, dt={dt}", flush=True)
        result = integrate_pf(model, N, "peak_tail", seed, dt=dt,
                              grid=int(fine_grid), times=[model["T"]])
        fine_points = result["snapshots"][-1]
        fine_solver_metadata = result["metadata"]
        fine_metadata = {"request": expected_fine, "solver": fine_solver_metadata,
                         "snapshot_dtype": "float64"}
        temporary = fine_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, times=result["times"], peak_tail=result["snapshots"],
                            meta=np.asarray(json.dumps(fine_metadata, default=_json_value)))
        temporary.replace(fine_path)
        resumed = False
    print("Reconstructing both score-mesh results with the frozen auxiliary/reference inputs", flush=True)
    prefix_weights = normalized_weights(ell[:M])
    fixed_tail = density(auxiliary[:M], prefix_weights, grid, mesh_size=193)
    coarse_core = density(coarse_points, None, grid, mesh_size=193)
    fine_core = density(fine_points, None, grid, mesh_size=193)
    thresholds = model["fusion_thresholds"]
    coarse_sipf, coarse_fusion = fuse(coarse_core, fixed_tail, grid, thresholds)
    fine_sipf, fine_fusion = fuse(fine_core, fixed_tail, grid, thresholds)
    fields = {
        f"peak_tail_grid{coarse_grid}": coarse_core,
        f"peak_tail_grid{fine_grid}": fine_core,
        f"sipf_grid{coarse_grid}": coarse_sipf,
        f"sipf_grid{fine_grid}": fine_sipf,
        "mcs_unchanged": frozen_fields["mcs"],
        "is_only_unchanged": frozen_fields["is_only"],
    }
    measured = {name: metrics(rho, reference, grid, tail_mask=tail_mask)
                for name, rho in fields.items()}
    delta = fine_points-coarse_points
    moment_delta_mean, moment_delta_cov = sample_moments(delta)
    coarse_moments, fine_moments = _moments(coarse_points), _moments(fine_points)
    report = {
        "version": "2026-12-08-production-Bouc-Wen-score-mesh-check",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model, "repeat": 0, "Npf": N, "Nis": M, "seed": seed, "dt": dt,
        "score_grids": [coarse_grid, int(fine_grid)], "reporting_mesh_size": 193,
        "reporting_bandwidth": "Each PF ensemble's own full-covariance Scott bandwidth at the same N",
        "auxiliary_policy": "Identical cached first Nis independent proposal trajectories and log weights for both fusions",
        "reference_policy": "Identical cached production reference density and resolved-tail mask",
        "fusion_thresholds": thresholds,
        "coarse_primary_solver_metadata": metadata["peak_tail"],
        "fine_validation_solver_metadata": fine_solver_metadata,
        "minimum_kernel_sigma_in_cells": {
            f"grid{coarse_grid}": metadata["peak_tail"]["minimum_kernel_sigma_in_cells"],
            f"grid{fine_grid}": fine_solver_metadata["minimum_kernel_sigma_in_cells"],
        },
        "raw_terminal_moments": {f"grid{coarse_grid}": coarse_moments,
                                 f"grid{fine_grid}": fine_moments},
        "paired_terminal": {
            "RMS_state_difference": float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))),
            "RMS_coordinate_differences": np.sqrt(np.mean(delta*delta, axis=0)),
            "mean_state_difference": moment_delta_mean,
            "covariance_of_state_difference": moment_delta_cov,
            "relative_covariance_difference": float(
                np.linalg.norm(fine_moments["covariance"]-coarse_moments["covariance"])
                /np.linalg.norm(coarse_moments["covariance"])),
        },
        "metrics": measured,
        "fusion_diagnostics": {f"grid{coarse_grid}": coarse_fusion,
                               f"grid{fine_grid}": fine_fusion},
        "density_sensitivity": {
            "relative_L2_core_change": float(np.linalg.norm(fine_core-coarse_core)/np.linalg.norm(coarse_core)),
            "relative_L2_SIPF_change": float(np.linalg.norm(fine_sipf-coarse_sipf)/np.linalg.norm(coarse_sipf)),
            "reconstructed_coarse_vs_cached_core_relative_L2": float(
                np.linalg.norm(coarse_core-frozen_fields["peak_tail"])/np.linalg.norm(frozen_fields["peak_tail"])),
            "reconstructed_coarse_vs_cached_SIPF_relative_L2": float(
                np.linalg.norm(coarse_sipf-frozen_fields["sipf"])/np.linalg.norm(frozen_fields["sipf"])),
        },
        "input_sha256_before": input_hashes,
        "core_hash_before": core_hash_before,
        "validation_trajectory_file": str(fine_path),
        "validation_trajectory_sha256": _sha(fine_path),
        "resumed_validation_trajectory": resumed,
        "runtime_seconds_this_invocation": float(time.perf_counter()-started),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "thread_limits": {name: os.environ[name] for name in
                                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}},
        "interpretation": [
            "One paired representative case at the production particle count; no universal mesh-convergence claim.",
            "Only the fine Peak-tail physical trajectory was resimulated; all stochastic auxiliary/reference/comparator inputs are fixed.",
            "Coarse trajectory coordinates came from the primary float32 snapshot cache; new validation coordinates are retained in float64.",
            "Ep and tail log-density RMSE are computed against the same cached primary reference and mask.",
            "Reporting fusion remains an output-only operation and changes no propagated particle state.",
        ],
    }
    after = {str(path): _sha(path) for path in inputs}
    if after != input_hashes or _core_hash() != core_hash_before:
        raise RuntimeError("A frozen input or production source changed while validation was running")
    report["input_sha256_after"] = after
    report["primary_inputs_and_core_unchanged"] = True
    report_path = results/"production_mesh_check.json"
    _write_json(report_path, report)
    for name, values in measured.items():
        print(f"{name}: Ep={values['E_p']:.8g}, tail-log RMSE={values['E_tail_logp']:.8g}", flush=True)
    print(f"Wrote {report_path}; primary SHA-256 hashes unchanged", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--fine-grid", type=int, default=97)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run(args.results, args.fine_grid, args.overwrite)


if __name__ == "__main__":
    main()
