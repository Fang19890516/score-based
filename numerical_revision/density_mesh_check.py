"""Read-only reporting-KDE mesh sensitivity using cached study trajectories.

The Gaussian bandwidth, covariance whitening, particle locations and likelihood
weights are fitted once and held fixed while evaluating meshes 193 and 257.
SIPF calibration and normalization are recomputed from each reconstructed field,
as required by its estimator. No particle propagation is performed or modified.

Default invocation::

    python numerical_revision/density_mesh_check.py --results numerical_revision/results

The common resolved-tail mask comes from the primary saved representative when
available, otherwise from the primary 193-node reference block calculation.
Reference uncertainty determines this mask once; it is not retuned at 257.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import get_case
    from analysis_tools import (
        Grid, density, fit_kde, fuse, make_grid, metrics,
        normalized_weights, reference_bundle,
    )
else:
    from .models import get_case
    from .analysis_tools import (
        Grid, density, fit_kde, fuse, make_grid, metrics,
        normalized_weights, reference_bundle,
    )


SCRIPT_VERSION = "2026-12-08-reporting-mesh-sensitivity-v1"
METHODS = ("conventional", "peak_tail", "sipf", "mcs", "is_only")
PRIMARY_METRICS = ("E_p", "E_tail_logp")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_default, allow_nan=False)+"\n")
    temporary.replace(path)


def _relative_norm(delta, reference):
    return float(np.linalg.norm(delta.ravel())/max(np.linalg.norm(reference.ravel()), 1e-300))


def _direct_reference_queries(points, fit, grid, references, meshes):
    """Reproduce the earlier 24-query direct-KDE check and retain its inputs."""
    white = (points-fit.mean)@fit.inverse_chol.T
    mahalanobis2 = np.einsum("ni,ni->n", white, white)
    rng_seed = 23128
    random_indices = np.random.default_rng(rng_seed).choice(len(points), 16, replace=False)
    quantile_levels = [.8, .9, .95, .98, .99, .995, .999, .9995]
    levels = np.quantile(mahalanobis2, quantile_levels)
    outer_indices = np.asarray([np.argmin(abs(mahalanobis2-level)) for level in levels])
    indices = np.r_[random_indices, outer_indices]
    queries = points[indices]
    qwhite = white[indices]
    qnorm = np.einsum("ni,ni->n", qwhite, qwhite)
    direct = np.zeros(len(queries))
    for start in range(0, len(points), 50_000):
        local = white[start:start+50_000]
        squared = (np.einsum("ni,ni->n", local, local)[:, None]
                   +qnorm[None, :]-2*local@qwhite.T)/fit.h**2
        direct += np.exp(-.5*np.maximum(squared, 0.)).sum(axis=0)
    direct /= len(points)*(2*np.pi)**(points.shape[1]/2)*fit.h**points.shape[1]*fit.determinant
    # This diagnostic Grid supplies arbitrary query vectors, rather than a
    # physical quadrature domain. Its volume is never used for integration.
    query_shape = (len(queries),)+(1,)*(points.shape[1]-1)
    query_grid = Grid([np.arange(len(queries))]+[np.asarray([0.])]*(points.shape[1]-1),
                      [], query_shape, np.ones(points.shape[1]), queries)
    evaluations = {}
    for mesh in meshes:
        approximate = density(points, None, query_grid, fit=fit, mesh_size=mesh).ravel()
        relative_error = np.abs(approximate-direct)/direct
        evaluations[str(mesh)] = dict(
            median_relative_error=float(np.median(relative_error)),
            RMS_relative_error=float(np.sqrt(np.mean(relative_error**2))),
            maximum_relative_error=float(relative_error.max()),
            query_relative_errors=relative_error,
            approximate_density=approximate,
            kernel_sigma_in_mesh_cells=fit.h/((fit.upper-fit.lower)/(mesh-1)),
        )
    return dict(query_count=len(queries), random_query_count=16,
                random_seed=rng_seed, outer_mahalanobis_quantiles=quantile_levels,
                sample_indices=indices, queries=queries, direct_density=direct,
                query_density_relative_to_reference_peak=direct/float(references[str(meshes[0])].max()),
                evaluation=evaluations,
                limitation="Fixed diagnostic queries at sample positions; not a uniform fieldwise error bound")


def run_check(results, output, model_id="bouc_wen", case=0, repeat=0, meshes=(193, 257)):
    started = time.perf_counter()
    model = get_case(model_id, int(case))
    if model["dim"] != 3:
        raise ValueError("This diagnostic is predeclared for the three-dimensional Bouc--Wen study")
    results = Path(results)
    run_path = results/"runs"/f"{model['name']}_r{repeat:02d}.npz"
    reference_path = results/"references"/f"{model['name']}.npz"
    for path in (run_path, reference_path):
        if not path.exists():
            raise FileNotFoundError(path)
    hashes_before = {str(path): _sha256(path) for path in (run_path, reference_path)}
    print("Reading cached terminal states and likelihoods", flush=True)
    with np.load(run_path, allow_pickle=False) as data:
        times = data["times"].copy()
        ensembles = {key: data[key][-1].astype(float) for key in
                     ("conventional", "peak_tail", "auxiliary", "mcs")}
        logweights = data["logweights"][-1].copy()
        run_meta = json.loads(str(data["meta"]))
    with np.load(reference_path, allow_pickle=False) as data:
        reference_times = data["times"].copy()
        points = data["snapshots"][-1].astype(float)
        reference_meta = json.loads(str(data["meta"]))
    if not np.isclose(times[-1], model["T"]) or not np.isclose(reference_times[-1], model["T"]):
        raise ValueError("Cache terminal times do not match the requested model")
    if len(ensembles["peak_tail"]) != model["Npf"] or len(ensembles["auxiliary"]) != model["Ntotal"]:
        raise ValueError("Cache sample counts do not match the production model; pilot caches are not accepted")
    grid = make_grid(model)
    component_points = dict(
        conventional=ensembles["conventional"],
        peak_tail=ensembles["peak_tail"],
        sipf_tail=ensembles["auxiliary"][:model["Nis"]],
        mcs=ensembles["mcs"],
        is_only=ensembles["auxiliary"],
    )
    component_weights = dict(conventional=None, peak_tail=None, mcs=None,
                             sipf_tail=normalized_weights(logweights[:model["Nis"]]),
                             is_only=normalized_weights(logweights))
    component_fits = {key: fit_kde(component_points[key], component_weights[key])
                      for key in component_points}
    reference_fit = fit_kde(points)

    representative = results/"representatives"/f"representative_{model_id}.npz"
    references = {}
    if case == 0 and representative.exists():
        print("Using the saved primary resolved-tail mask", flush=True)
        with np.load(representative, allow_pickle=False) as data:
            tail_mask = data["tail_mask"][-1].copy()
            representative_model = json.loads(str(data["model_json"]))
        if representative_model != model or tail_mask.shape != grid.shape:
            raise ValueError("Saved primary representative does not match the requested model/grid")
        mask_details = dict(source=str(representative), rule="saved primary 193-node reference tail_mask",
                            sha256=_sha256(representative), RSE_filter_applied=True)
    else:
        print("Reconstructing the primary reference block mask at mesh 193", flush=True)
        block_result = reference_bundle(points, grid, blocks=8, mesh_size=193)
        tail_mask = block_result["tail_mask"].copy()
        reference_fit = block_result["fit"]
        if 193 in meshes:
            references["193"] = block_result["density"]
        mask_details = dict(source="reference_bundle from cached primary trajectories",
                            rule="1e-4 <= p/pmax <= 1e-2 and block RSE <= 0.25 at mesh193",
                            RSE_filter_applied=True, diagnostics=block_result["diagnostics"])
    if tail_mask.shape != grid.shape or not tail_mask.any():
        raise ValueError("The frozen primary resolved-tail mask is empty or has the wrong shape")

    mesh_fields, mesh_metrics, fusion_diagnostics = {}, {}, {}
    for mesh in meshes:
        key = str(mesh)
        print(f"Reconstructing fixed-bandwidth components at mesh {mesh}", flush=True)
        if key not in references:
            references[key] = density(points, None, grid, fit=reference_fit, mesh_size=mesh)
        components = {name: density(component_points[name], component_weights[name], grid,
                                   fit=component_fits[name], mesh_size=mesh)
                      for name in component_points}
        sipf, fusion = fuse(components["peak_tail"], components["sipf_tail"], grid,
                            model["fusion_thresholds"])
        fields = dict(conventional=components["conventional"], peak_tail=components["peak_tail"],
                      sipf=sipf, mcs=components["mcs"], is_only=components["is_only"])
        mesh_fields[key] = fields
        mesh_metrics[key] = {method: metrics(fields[method], references[key], grid, tail_mask=tail_mask)
                             for method in METHODS}
        fusion_diagnostics[key] = fusion
        del components

    coarse_key, fine_key = str(meshes[0]), str(meshes[1])
    fine_reference = references[fine_key]
    fixed_fine_reference_metrics = {
        key: {method: metrics(mesh_fields[key][method], fine_reference, grid, tail_mask=tail_mask)
              for method in METHODS}
        for key in (coarse_key, fine_key)
    }
    rankings = {
        metric: {key: sorted(METHODS, key=lambda method: mesh_metrics[key][method][metric])
                 for key in (coarse_key, fine_key)}
        for metric in PRIMARY_METRICS
    }
    ranking_changes = {metric: rankings[metric][coarse_key] != rankings[metric][fine_key]
                       for metric in PRIMARY_METRICS}
    changes, paired = {}, {}
    floor = 1e-12*float(fine_reference.max())
    for method in METHODS:
        coarse, fine = mesh_fields[coarse_key][method], mesh_fields[fine_key][method]
        metric_changes = {}
        for metric in PRIMARY_METRICS:
            a, b = mesh_metrics[coarse_key][method][metric], mesh_metrics[fine_key][method][metric]
            metric_changes[metric] = dict(coarse=a, fine=b, absolute_change=b-a,
                                          relative_change_percent=100*(b-a)/max(abs(a), 1e-300))
        log_change = np.log(np.maximum(coarse, floor))-np.log(np.maximum(fine, floor))
        changes[method] = dict(
            metric_changes=metric_changes,
            density_relative_L2_difference=_relative_norm(coarse-fine, fine),
            tail_density_relative_L2_difference=_relative_norm((coarse-fine)[tail_mask], fine[tail_mask]),
            tail_log_density_RMS_difference=float(np.sqrt(np.mean(log_change[tail_mask]**2))),
        )
    for baseline in ("conventional", "peak_tail", "mcs", "is_only"):
        paired[baseline] = {}
        for metric in PRIMARY_METRICS:
            paired[baseline][metric] = {
                key: 100*(1-mesh_metrics[key]["sipf"][metric]/mesh_metrics[key][baseline][metric])
                for key in (coarse_key, fine_key)
            }
    reference_difference = references[coarse_key]-fine_reference
    reference_log_change = (np.log(np.maximum(references[coarse_key], floor))
                            -np.log(np.maximum(fine_reference, floor)))
    print("Checking the reference mesh against direct KDE at 24 fixed queries", flush=True)
    direct_queries = _direct_reference_queries(points, reference_fit, grid, references, meshes)
    hashes_after = {str(path): _sha256(path) for path in (run_path, reference_path)}
    if hashes_before != hashes_after:
        raise RuntimeError("Input cached propagation files changed during the reporting-mesh diagnostic")
    report = dict(
        script_version=SCRIPT_VERSION, script_sha256=_sha256(__file__),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        model=model, repeat=int(repeat), final_time=float(model["T"]),
        meshes=list(meshes), evaluation_grid=list(grid.shape),
        input_sha256=hashes_before,
        run_request_hash=run_meta.get("request_hash"),
        reference_request_hash=reference_meta.get("request_hash"),
        protocol=dict(
            particle_propagation="read-only cached terminal snapshots; no propagation rerun",
            reference_N=len(points),
            bandwidths="same fitted covariance and Scott bandwidth across both mesh evaluations",
            statistical_weights="unchanged across meshes; SIPF uses normalized first Nis auxiliary likelihoods",
            fusion="recompute calibration and normalization from each mesh field using unchanged thresholds",
            primary_metrics_reference="each reconstruction compared with the reference KDE at the same mesh",
            fixed_reference_diagnostic="both reconstructions also compared with the fine reference mesh",
            tail_mask="same frozen primary resolved-tail mask for every method and both meshes",
            excludes="KDE smoothing bias, reference Monte Carlo sampling bias, and propagation mesh/time errors",
        ),
        tail_mask=mask_details | {"cells": int(tail_mask.sum())},
        component_fits={key: dict(h=fit.h, ESS=fit.ess, mean=fit.mean,
                                  covariance=fit.covariance, lower=fit.lower, upper=fit.upper)
                        for key, fit in component_fits.items()},
        reference_fit=dict(h=reference_fit.h, mean=reference_fit.mean,
                           covariance=reference_fit.covariance, lower=reference_fit.lower,
                           upper=reference_fit.upper),
        metrics_by_mesh=mesh_metrics,
        metrics_against_fixed_fine_reference=fixed_fine_reference_metrics,
        changes=changes, rankings=rankings, ranking_changes=ranking_changes,
        sipf_reduction_percent_against_baselines=paired,
        fusion_diagnostics=fusion_diagnostics,
        reference_mesh_difference=dict(
            relative_L2_difference=_relative_norm(reference_difference, fine_reference),
            tail_relative_L2_difference=_relative_norm(reference_difference[tail_mask], fine_reference[tail_mask]),
            tail_log_RMS_difference=float(np.sqrt(np.mean(reference_log_change[tail_mask]**2))),
            mass_by_mesh={key: float(value.sum()*grid.volume) for key, value in references.items()},
        ),
        direct_reference_KDE_queries=direct_queries,
        input_files_unchanged=True,
        runtime_seconds=float(time.perf_counter()-started),
    )
    _write_json(output, report)
    print(json.dumps(dict(output=str(output), runtime_seconds=report["runtime_seconds"],
                          ranking_changes=ranking_changes, rankings=rankings,
                          primary_metric_changes={method: changes[method]["metric_changes"] for method in METHODS}),
                     indent=2, default=_json_default), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--meshes", type=int, nargs=2, default=[193, 257])
    args = parser.parse_args(argv)
    if not 193 <= args.meshes[0] < args.meshes[1]:
        parser.error("The predeclared 3D sensitivity meshes must increase from at least 193")
    output = args.output or args.results/"density_mesh_check.json"
    run_check(args.results, output, case=args.case, repeat=args.repeat, meshes=tuple(args.meshes))


if __name__ == "__main__":
    main()
