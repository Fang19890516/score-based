"""Check the separable Gaussian prefix reuse against the original PF solver.

The original solver remains the oracle. This is a short equivalence/performance
check, not a numerical-study run. All timing excludes Numba compilation and
uses one numerical-library thread. Output is JSON for reproducibility.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import models
import solver
import solver_fast


def difference(original, optimized):
    original = np.asarray(original)
    optimized = np.asarray(optimized)
    error = float(np.max(np.abs(original - optimized)))
    return {"bitwise_equal": bool(np.array_equal(original, optimized)),
            "max_abs_error": error, "passes": error < 1e-14}


def check_scores():
    rng = np.random.default_rng(202612080)
    checks = []
    for dim in (1, 2, 3):
        grid = {1: 401, 2: 129, 3: 65}[dim]
        for weighted in (False, True):
            # Correlation makes the active derivative involve multiple
            # nonzero inverse-Cholesky coefficients whenever appropriate.
            matrix = rng.normal(size=(dim, dim)) + 2 * np.eye(dim)
            points = rng.normal(size=(4096, dim)) @ matrix.T
            weights = np.exp(rng.normal(size=len(points))) if weighted else None
            for active in range(dim):
                for method in solver.METHODS:
                    old_diag, new_diag = {}, {}
                    old = solver.active_score(points, weights, method, grid,
                                              active, old_diag)
                    new = solver_fast.active_score(points, weights, method,
                                                   grid, active, new_diag)
                    result = difference(old, new)
                    result.update(dim=dim, weighted=weighted, active=active,
                                  method=method,
                                  diagnostics_equal=old_diag == new_diag)
                    result["passes"] &= result["diagnostics_equal"]
                    checks.append(result)
    return checks


def check_flows(particles, repeats, duration):
    checks = []
    for key in models.MODEL_ORDER:
        model = models.get_case(key, 0)
        model["T"] = duration
        for method in solver.METHODS:
            times = {"original": [], "optimized": []}
            equalities = []
            for repeat in range(repeats):
                results = {}
                # Alternate timing order to reduce systematic warm-cache bias.
                order = (("original", solver), ("optimized", solver_fast))
                if repeat % 2:
                    order = order[::-1]
                for label, module in order:
                    started = time.perf_counter()
                    results[label] = module.integrate_pf(
                        model, particles, method, seed=202612080 + repeat,
                        dt=.01, grid=model["score_grid"], times=[duration])
                    times[label].append(time.perf_counter() - started)
                equality = difference(results["original"]["snapshots"],
                                      results["optimized"]["snapshots"])
                equality["weights_equal"] = bool(np.array_equal(
                    results["original"]["weights"],
                    results["optimized"]["weights"]))
                old_meta = results["original"]["metadata"].copy()
                new_meta = results["optimized"]["metadata"].copy()
                old_meta.pop("runtime_seconds")
                new_meta.pop("runtime_seconds")
                equality["metadata_equal_except_runtime"] = old_meta == new_meta
                equality["passes"] &= (equality["weights_equal"] and
                                        equality["metadata_equal_except_runtime"])
                equalities.append(equality)
            old_time = float(np.median(times["original"]))
            new_time = float(np.median(times["optimized"]))
            row = dict(model=key, method=method, particles=particles,
                       steps=round(duration / .01), dt=.01, grid=model["score_grid"],
                       timings=times, original_median_seconds=old_time,
                       optimized_median_seconds=new_time,
                       speedup=old_time / new_time, equality=equalities,
                       passes=all(check["passes"] for check in equalities))
            checks.append(row)
            print(json.dumps({"completed": key, "method": method,
                              "speedup": row["speedup"],
                              "passes": row["passes"]}), flush=True)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=100000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration", type=float, default=.1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    solver.warmup()
    solver_fast.warmup()
    scores = check_scores()
    if not all(row["passes"] for row in scores):
        raise AssertionError("Score equivalence check failed")
    flows = check_flows(args.particles, args.repeats, args.duration)
    report = dict(
        description="Unchanged full KDE at each RK4 stage; prefix-shared separable Gaussian passes",
        parameters=vars(args) | {"output": str(args.output) if args.output else None},
        source_sha256={name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                       for name, module in (("solver", solver), ("solver_fast", solver_fast))},
        score_checks=scores, flow_checks=flows,
        passes=all(row["passes"] for row in scores + flows))
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    else:
        print(encoded)
    if not report["passes"]:
        raise AssertionError("Flow equivalence check failed")


if __name__ == "__main__":
    main()
