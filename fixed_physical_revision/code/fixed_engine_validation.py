"""Short equivalence checks against unchanged PF/PT/SDE/KDE/fusion functions.

This is a development gate, not a production accuracy experiment. All four
physical models retain their original field-grid resolutions; only horizon,
particle count, and reporting-grid size are reduced for the equivalence test.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from analysis_tools import density, fuse, make_grid, normalized_weights
from fixed_physical_engine import (COMPONENTS, ROOT, engine_hashes,
                                   reconstruct_sipf, run_auxiliary,
                                   run_physical, warmup_engine)
from models import MODEL_ORDER, get_case
from reference_data import write_json
from solver import initial_samples, integrate_pf, integrate_sde


def validate(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    warmup_engine()
    records = []
    with threadpool_limits(limits=1):
        for index, name in enumerate(MODEL_ORDER):
            started = time.perf_counter()
            model = get_case(name, 0)
            model["T"] = .03
            N, M, seed = 64, 80, 202612080 + 10000 * index
            grid = make_grid(model, shape=([81] if model["dim"] == 1
                                          else [31] * model["dim"]))
            _ = grid.queries
            cores = {}
            errors = {}
            for method in ("conventional", "peak_tail"):
                cached = run_physical(model, N, method, seed, grid,
                                      output / f"{name}_{method}.npz")
                direct = integrate_pf(model, N, method, seed, dt=.01,
                                      grid=model["score_grid"], times=[model["T"]])
                direct_points = direct["snapshots"][-1].astype(np.float32)
                direct_density = density(direct_points.astype(float), None, grid)
                with np.load(cached["cache_path"], allow_pickle=False) as data:
                    assert np.array_equal(data["points"], direct_points)
                assert np.array_equal(cached["density"], direct_density)
                assert cached["timings"]["total_seconds"] == sum(cached["timings"][x] for x in COMPONENTS)
                replay = run_physical(model, N, method, seed, grid,
                                      output / f"{name}_{method}.npz")
                assert replay["cache_hit"]
                assert replay["timings"] == cached["timings"]
                assert np.array_equal(replay["density"], cached["density"])
                errors[method] = float(np.max(np.abs(cached["density"] - direct_density)))
                cores[method] = cached
            assert np.array_equal(initial_samples(model, N, seed), initial_samples(model, N, seed))
            aux_seed = seed + 2000000 + M
            auxiliary = run_auxiliary(model, M, aux_seed, grid,
                                      output / f"{name}_aux_M{M}.npz")
            direct = integrate_sde(model, M, aux_seed, dt=.01, controlled=True,
                                   times=[model["T"]], kappa=1.2, vs=.25)
            direct_points = direct["snapshots"][-1].astype(np.float32)
            direct_logweights = direct["logweights"][-1]
            direct_density = density(direct_points.astype(float),
                                     normalized_weights(direct_logweights), grid)
            with np.load(auxiliary["cache_path"], allow_pickle=False) as data:
                assert np.array_equal(data["points"], direct_points)
                assert np.array_equal(data["logweights"], direct_logweights)
            assert np.array_equal(auxiliary["density"], direct_density)
            raw_weights = np.exp(direct_logweights)
            expected_se = float(np.std(raw_weights, ddof=1) / np.sqrt(M))
            assert np.isclose(auxiliary["diagnostics"]["raw_weight_mean_se"],
                              expected_se, rtol=3e-13, atol=1e-15)
            assert auxiliary["diagnostics"]["max_normalized_weight"] == float(normalized_weights(direct_logweights).max())
            replay = run_auxiliary(model, M, aux_seed, grid,
                                   output / f"{name}_aux_M{M}.npz")
            assert replay["cache_hit"] and replay["timings"] == auxiliary["timings"]
            combined = reconstruct_sipf(cores["peak_tail"], auxiliary, model, grid)
            direct_fused, direct_diagnostics = fuse(cores["peak_tail"]["density"],
                                                   direct_density, grid,
                                                   model["fusion_thresholds"])
            assert np.array_equal(combined["density"], direct_fused)
            assert combined["diagnostics"]["fusion"] == direct_diagnostics
            assert combined["diagnostics"]["fusion_calibration_bound_active"] == bool(abs(direct_diagnostics["log_alpha"]) >= 4. - 1e-12)
            assert combined["metadata"]["r"] == M / (N + M)
            component_sum = sum(combined["timings"][x] for x in COMPONENTS)
            assert combined["timings"]["total_seconds"] == component_sum
            expected_total = (cores["peak_tail"]["timings"]["total_seconds"]
                              + auxiliary["timings"]["total_seconds"]
                              + combined["timings"]["fusion_seconds"])
            assert abs(component_sum - expected_total) <= 2e-15 * max(1., expected_total)
            errors.update(auxiliary=float(np.max(np.abs(auxiliary["density"] - direct_density))),
                          sipf=float(np.max(np.abs(combined["density"] - direct_fused))))
            record = dict(model=name, Nphysical=N, M=M, dt=.01, steps=3,
                          score_grid=model["score_grid"],
                          maximum_density_differences=errors,
                          exact_terminal_particle_and_logweight_match=True,
                          cache_replay_preserves_original_timings=True,
                          unchanged_fusion_diagnostics=True,
                          raw_likelihood_mean_se_matches_direct=True,
                          fusion_calibration_bound_flag_verified=True,
                          cost_component_sum_verified=True,
                          wall_seconds=time.perf_counter() - started)
            records.append(record)
            print(record, flush=True)
    result = dict(status="passed", engine_hashes=engine_hashes(),
                  scope="short-horizon equivalence; original field grids; not production accuracy",
                  records=records)
    write_json(output / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "engine_validation")
    validate(parser.parse_args().output)
