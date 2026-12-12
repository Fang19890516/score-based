"""Independent references for the no-IS particle/moving-mesh comparison.

OU references are analytical Gaussian densities. Nonlinear references use
exactly 1,000,000 independent Euler--Maruyama trajectories at dt=0.0025,
followed by the versioned study's Gaussian KDE and eight-block diagnostics.
Reference generation is never included in a competing method's runtime.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from analysis_tools import exact_density, make_grid, metrics, reference_bundle
from models import MODEL_ORDER, get_case

ROOT = Path(__file__).resolve().parents[1]
SEED_BASE = 202612080


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def source_hashes():
    return {name: hashlib.sha256((ROOT / "code" / name).read_bytes()).hexdigest()
            for name in ("models.py", "solver.py", "analysis_tools.py")}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    default=json_default).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=json_default,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def reference_request(model, count=1_000_000, dt=.0025, seed=None, blocks=8):
    nonlinear = model["id"] not in ("ou1d", "ou2d")
    seed = (SEED_BASE + 1_000_000 + 10_000 * MODEL_ORDER.index(model["id"])
            + int(model["case"])) if seed is None else int(seed)
    return {
        "model": model,
        "reference": "independent_MCS_KDE" if nonlinear else "analytical_Gaussian",
        "N": int(count) if nonlinear else 0,
        "dt": float(dt) if nonlinear else None,
        "seed": seed if nonlinear else None,
        "blocks": int(blocks) if nonlinear else None,
        "times": [float(model["T"])],
        "terminal_positions_cast": "float32 before KDE, matching production study",
        "KDE_mesh_size": 193,
        "evaluation_grid": list(model["evaluation_grid"]),
        "evaluation_domain": model["evaluation_domain"],
        "source_hashes": source_hashes(),
    }


def prepare_reference(model, reference_dir=None, count=1_000_000, dt=.0025,
                      seed=None, blocks=8, overwrite=False, root=None):
    """Generate or load a hash-checked terminal reference field.

    The returned dictionary contains ``density``, ``tail_mask``, ``grid``,
    ``metadata`` and ``path``. No target-density normalization is performed.
    """
    if root is not None and reference_dir is not None:
        raise ValueError("Use root or reference_dir, not both")
    if root is not None:
        reference_dir = Path(root) / "references"
    reference_dir = ROOT / "data" / "references" if reference_dir is None else Path(reference_dir)
    path = reference_dir / f"{model['name']}_reference.npz"
    request = reference_request(model, count, dt, seed, blocks)
    signature = fingerprint(request)
    if path.exists() and not overwrite:
        loaded = load_reference(model, reference_dir)
        if loaded["metadata"]["request_hash"] != signature:
            raise ValueError(f"Stale or incompatible reference: {path}")
        return loaded

    grid = make_grid(model)
    _ = grid.queries  # Common evaluation setup is not a method runtime.
    began = time.perf_counter()
    with threadpool_limits(limits=1):
        if model["id"] in ("ou1d", "ou2d"):
            rho = exact_density(model, grid, float(model["T"]))
            tail = (rho >= 1e-4 * rho.max()) & (rho <= 1e-2 * rho.max())
            relative_se = np.zeros_like(rho)
            positions = np.empty((0, int(model["dim"])), dtype=np.float32)
            diagnostic = {"reference_mass": float(rho.sum() * grid.volume),
                          "reference_N": 0, "reference": "analytical_Gaussian"}
            sde_metadata = None
            propagation_seconds = 0.0
        else:
            if int(count) != 1_000_000:
                raise ValueError("Production nonlinear reference requires exactly 1,000,000 paths")
            from solver import integrate_sde, warmup
            warmup()  # Numba compilation is outside the reference propagation record.
            propagation_began = time.perf_counter()
            simulation = integrate_sde(model, int(count), int(request["seed"]),
                                       dt=float(dt), controlled=False,
                                       times=[float(model["T"])])
            propagation_seconds = time.perf_counter() - propagation_began
            positions = simulation["snapshots"][-1].astype(np.float32)
            sde_metadata = simulation["metadata"]
            del simulation
            bundle = reference_bundle(positions.astype(float), grid,
                                      blocks=int(blocks), mesh_size=193)
            rho, tail = bundle["density"], bundle["tail_mask"]
            relative_se, diagnostic = bundle["relative_se"], bundle["diagnostics"]

    if not np.isfinite(rho).all() or np.any(rho < 0) or rho.sum() <= 0:
        raise FloatingPointError("Invalid reference density")
    metadata = {
        "request_hash": signature, "request": request,
        "diagnostics": diagnostic, "sde_metadata": sde_metadata,
        "reference_generation_seconds": time.perf_counter() - began,
        "reference_propagation_seconds": propagation_seconds,
        "excluded_from_method_runtime": True,
        "python": platform.python_version(), "numpy": np.__version__,
        "normalization": "raw KDE or exact analytical density; not reporting-domain normalized",
        "main_log_metric": "unweighted spatial RMSE on reference >= 1e-6 peak; floor 1e-12 peak",
        "tail_mask_scope": "block-RSE screen applies to separate tail diagnostics, not main E_logp",
    }
    save_npz(path, density=rho, tail_mask=tail, relative_se=relative_se,
             terminal_positions=positions,
             metadata=np.asarray(json.dumps(metadata, default=json_default)))
    write_json(path.with_suffix(".json"), metadata)
    return load_reference(model, reference_dir)


def load_reference(model, reference_dir=None, root=None):
    if root is not None and reference_dir is not None:
        raise ValueError("Use root or reference_dir, not both")
    if root is not None:
        reference_dir = Path(root) / "references"
    reference_dir = ROOT / "data" / "references" if reference_dir is None else Path(reference_dir)
    path = reference_dir / f"{model['name']}_reference.npz"
    with np.load(path, allow_pickle=False) as stored:
        metadata = json.loads(str(stored["metadata"]))
        rho = stored["density"].copy()
        tail = stored["tail_mask"].copy()
        relative_se = stored["relative_se"].copy()
    if metadata["request"]["model"] != model:
        raise ValueError("Reference model parameters differ from requested model")
    if metadata["request"]["source_hashes"] != source_hashes():
        raise ValueError("Reference was generated using different numerical source files")
    return {"density": rho, "tail_mask": tail, "relative_se": relative_se,
            "metadata": metadata, "grid": make_grid(model), "path": path}


def evaluate_errors(rho, reference):
    """Return the requested production PDF/log-PDF errors and mass checks.

    The legacy helper also computes unrelated JS/tail diagnostics. Its JS
    calculation can underflow in far analytical Gaussian tails; those extra
    diagnostics are neither requested nor returned here. The unchanged
    E_p and E_logp formulas use the prescribed reference-active mask/floor.
    """
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        measured = metrics(rho, reference["density"], reference["grid"],
                           tail_mask=reference["tail_mask"])
    result = {key: measured[key] for key in
              ("E_p", "E_logp", "mass", "reference_mass", "active_cells", "L1")}
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite requested density metric")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--cases", nargs="+", type=int, default=[0])
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data" / "references")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        for case in args.cases:
            result = prepare_reference(get_case(name, case), args.reference_dir,
                                       overwrite=args.overwrite)
            print(json.dumps({"model": name, "case": case, "path": str(result["path"]),
                              "mass": result["metadata"]["diagnostics"]["reference_mass"],
                              "N": result["metadata"]["request"]["N"]}), flush=True)


if __name__ == "__main__":
    main()
