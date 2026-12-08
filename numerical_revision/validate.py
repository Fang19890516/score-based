"""Meaningful validation and sensitivity checks for the SIPF numerical study.

Run the bounded analytic suite before production::

    python numerical_revision/validate.py --quick --output results/validation.json

Add deterministic nonlinear time-step comparisons::

    python numerical_revision/validate.py --nonlinear --output results/validation.json

The stochastic checks compare likelihood-weighted moments with the *Euler*
Gaussian target, separating likelihood correctness from SDE time-step bias.
Their five-standard-error tolerances are Monte Carlo diagnostics, not a proof
of convergence. Gaussian score error is checked in the central 95% region;
the deliberately loose sanity threshold detects sign/component mistakes and
must not be presented as a production accuracy guarantee. Nonlinear step
halving reports measured differences and never infers an order from two runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.stats import chi2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import get_case
    from solver import active_score, exact_gaussian, initial_samples, integrate_pf, integrate_sde, warmup
    from analysis_tools import (
        density, exact_density, exact_moments, exact_score, fuse, make_grid,
        metrics, normalized_weights, sample_moments,
    )
else:
    from .models import get_case
    from .solver import active_score, exact_gaussian, initial_samples, integrate_pf, integrate_sde, warmup
    from .analysis_tools import (
        density, exact_density, exact_moments, exact_score, fuse, make_grid,
        metrics, normalized_weights, sample_moments,
    )


def _require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _relative_norm(delta, reference):
    return float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-15))


def _short_model(model_id, T):
    model = get_case(model_id, 0)
    model["T"] = float(T)
    return model


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


class ValidationReport:
    def __init__(self, settings):
        self.data = {
            "version": "2026-12-08-two-branch-SIPF-validation",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "settings": settings,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__,
                "platform": platform.platform(),
            },
            "checks": [],
            "interpretation": [
                "OU stochastic moment targets are exact for the tested Euler discretization.",
                "Five empirical standard errors bound the stochastic validation discrepancies.",
                "The Gaussian-score RMSE bound is a broad sanity check, not a publication accuracy claim.",
                "Reporting-density fusion is an output operation and is never supplied to the solver.",
                "Nonlinear time-step comparisons are sensitivity measurements; two steps do not establish an order.",
            ],
        }

    def run(self, name, function):
        started = time.perf_counter()
        try:
            details = function()
            item = dict(name=name, status="passed", details=details)
        except Exception as error:
            item = dict(name=name, status="failed", exception=type(error).__name__,
                        message=str(error), traceback=traceback.format_exc())
        item["runtime_seconds"] = float(time.perf_counter() - started)
        self.data["checks"].append(item)
        print(f"[{item['status'].upper()}] {name} ({item['runtime_seconds']:.3f} s)", flush=True)
        if item["status"] == "failed":
            print(item["message"], flush=True)

    def save(self, path):
        self.data["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        failed = [item["name"] for item in self.data["checks"] if item["status"] != "passed"]
        self.data["passed"] = not failed
        self.data["failed_checks"] = failed
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, default=_json_value, allow_nan=False) + "\n")
        print(f"Wrote validation report: {path}", flush=True)
        return not failed


def check_exact_ou():
    """Independent scalar formula and matrix moment-ODE checks."""
    ou1 = get_case("ou1d", 0)
    ou1["initial_mean"] = [0.13]
    p = ou1["params"]
    lam, sigma = float(p["lambda"]), float(p["sigma"])
    initial_variance = float(ou1["initial_std"][0]) ** 2
    scalar = []
    for t in (0., .125, 1., 10.):
        mean, covariance = exact_moments(ou1, t)
        target_mean = np.asarray(ou1["initial_mean"]) * math.exp(-lam*t)
        target_var = initial_variance * math.exp(-2*lam*t)
        target_var += sigma**2/(2*lam) * (1-math.exp(-2*lam*t))
        _require(np.allclose(mean, target_mean, rtol=1e-12, atol=1e-13), "OU1D exact mean mismatch")
        _require(np.allclose(covariance, [[target_var]], rtol=1e-12, atol=1e-13),
                 "OU1D exact variance or noise convention mismatch")
        solver_mean, solver_cov = exact_gaussian(ou1, t)
        _require(np.allclose(solver_mean, mean, rtol=1e-12, atol=1e-13),
                 "Solver and analysis OU1D mean conventions disagree")
        _require(np.allclose(solver_cov, covariance, rtol=1e-12, atol=1e-13),
                 "Solver and analysis OU1D covariance conventions disagree")
        scalar.append(dict(t=t, mean=float(mean[0]), variance=float(covariance[0, 0])))

    ou2 = get_case("ou2d", 0)
    ou2["initial_mean"] = [.11, -.07]
    ou2["initial_std"] = [.1, .17]
    p = ou2["params"]
    A = np.asarray([[0., 1.], [-p["K"], -p["C"]]])
    Q = np.asarray([[0., 0.], [0., p["sigma"]**2]])
    mean0 = np.asarray(ou2["initial_mean"])
    cov0 = np.diag(np.asarray(ou2["initial_std"])**2)

    def moment_ode(t, values):
        mean, covariance = values[:2], values[2:].reshape(2, 2)
        return np.r_[A@mean, (A@covariance + covariance@A.T + Q).ravel()]

    check_times = np.asarray([0., .125, 1.25, 8.])
    solution = solve_ivp(moment_ode, (0., float(check_times[-1])), np.r_[mean0, cov0.ravel()],
                         t_eval=check_times, method="DOP853", rtol=1e-12, atol=1e-14)
    _require(solution.success, "Independent OU2D moment ODE did not finish")
    matrix = []
    for j, t in enumerate(check_times):
        mean, covariance = exact_moments(ou2, t)
        oracle_mean, oracle_cov = solution.y[:2, j], solution.y[2:, j].reshape(2, 2)
        mean_error = float(np.max(np.abs(mean-oracle_mean)))
        covariance_error = float(np.max(np.abs(covariance-oracle_cov)))
        _require(mean_error < 1e-10 and covariance_error < 1e-10,
                 "OU2D block exponential disagrees with an independently integrated moment ODE")
        solver_mean, solver_cov = exact_gaussian(ou2, t)
        _require(np.allclose(solver_mean, mean, rtol=1e-9, atol=1e-11),
                 "Solver and analysis OU2D exact means disagree")
        _require(np.allclose(solver_cov, covariance, rtol=1e-9, atol=1e-11),
                 "Solver and analysis OU2D exact covariances disagree")
        _require(np.linalg.eigvalsh(covariance).min() > 0, "Nonpositive OU2D covariance")
        matrix.append(dict(t=float(t), maximum_mean_error=mean_error,
                           maximum_covariance_error=covariance_error))

    normalization = {}
    for model, shape, t in ((get_case("ou1d"), [1001], 1.),
                            (get_case("ou2d"), [161, 161], 1.25)):
        grid = make_grid(model, shape)
        rho = exact_density(model, grid, t)
        mass = float(rho.sum()*grid.volume)
        _require(np.isfinite(rho).all() and np.all(rho >= 0), "Invalid exact OU density")
        _require(abs(mass-1.) < 1e-8, "Exact OU density grid does not capture its mass")
        normalization[model["id"]] = dict(grid=list(grid.shape), mass=mass)
    return dict(ou1d=scalar, ou2d=matrix, exact_density_normalization=normalization)


def _euler_gaussian_target(model, dt):
    """Independent exact finite-step target of the OU Euler chain."""
    dim = int(model["dim"])
    p = model["params"]
    if model["id"] == "ou1d":
        A = np.asarray([[-p["lambda"]]])
    else:
        A = np.asarray([[0., 1.], [-p["K"], -p["C"]]])
    transition = np.eye(dim) + dt*A
    Q = np.zeros((dim, dim))
    Q[0 if dim == 1 else 1, 0 if dim == 1 else 1] = dt*p["sigma"]**2
    mean = np.asarray(model["initial_mean"], float)
    covariance = np.diag(np.asarray(model["initial_std"], float)**2)
    for _ in range(int(round(model["T"]/dt))):
        mean = transition@mean
        covariance = transition@covariance@transition.T+Q
    return mean, covariance


def check_zero_control():
    model = _short_model("ou2d", .25)
    arguments = dict(N=2048, seed=2026120811, dt=.005, times=[0., .25])
    ordinary = integrate_sde(model, controlled=False, **arguments)
    zero = integrate_sde(model, controlled=True, kappa=0., **arguments)
    _require(np.array_equal(zero["logweights"], np.zeros_like(zero["logweights"])),
             "Zero proposal control must give zero log likelihood ratios exactly")
    _require(np.array_equal(zero["snapshots"], ordinary["snapshots"]),
             "Zero-control proposal differs from ordinary MCS with the same random stream")
    return dict(N=arguments["N"], dt=arguments["dt"], final_time=model["T"],
                maximum_state_difference=float(np.max(np.abs(zero["snapshots"]-ordinary["snapshots"]))),
                maximum_abs_logweight=float(np.max(np.abs(zero["logweights"]))))


def check_controlled_moments(model_id, N):
    model = _short_model(model_id, 1.)
    dt, seed = .005, 2026120821 if model_id == "ou1d" else 2026120822
    run = integrate_sde(model, int(N), seed=seed, dt=dt, controlled=True,
                        times=[model["T"]], kappa=1.2, vs=.25)
    points = run["snapshots"][-1]
    logweights = run["logweights"][-1]
    _require(np.isfinite(points).all() and np.isfinite(logweights).all(),
             "Controlled OU propagation produced nonfinite values")
    likelihood = np.exp(logweights)
    _require(np.isfinite(likelihood).all(), "Validation likelihoods overflowed")
    weights = normalized_weights(logweights)
    target_mean, target_cov = _euler_gaussian_target(model, dt)
    tests = [("likelihood_mean", np.ones(len(points)), 1.)]
    tests.extend((f"mean_{i}", points[:, i], float(target_mean[i])) for i in range(model["dim"]))
    for i in range(model["dim"]):
        for j in range(i, model["dim"]):
            target = target_cov[i, j]+target_mean[i]*target_mean[j]
            tests.append((f"second_moment_{i}_{j}", points[:, i]*points[:, j], float(target)))
    checks = []
    for name, observable, target in tests:
        raw_contribution = likelihood*observable
        estimate = float(raw_contribution.mean())
        se = float(raw_contribution.std(ddof=1)/math.sqrt(len(points)))
        difference = estimate-target
        bound = 5.*se+1e-12
        _require(abs(difference) <= bound,
                 f"{model_id} {name}: raw weighted estimate {estimate:.8g} differs from "
                 f"Euler target {target:.8g} by {difference:.4g} > 5 SE ({bound:.4g})")
        checks.append(dict(observable=name, target=target, unnormalized_estimate=estimate,
                           empirical_standard_error=se, discrepancy_in_SE=difference/max(se, 1e-15),
                           self_normalized_estimate=float(weights@observable)))
    ess = float(1./np.dot(weights, weights))
    return dict(model=model_id, N=int(N), dt=dt, final_time=model["T"], seed=seed,
                target="exact Gaussian moments of the Euler-discretized physical OU chain",
                confidence_rule="each unnormalized likelihood-weighted observable within five empirical SE",
                raw_likelihood_mean=float(likelihood.mean()), ESS=ess, ESS_ratio=ess/N,
                checks=checks, solver_metadata=run["metadata"])


def check_gaussian_scores(N):
    results = []
    rng = np.random.default_rng(2026120831)
    cases = [
        (np.asarray([.2]), np.asarray([[.36]]), 401),
        (np.asarray([.2, -.1]), np.asarray([[.8, .3], [.3, .4]]), 129),
    ]
    for mean, covariance, grid in cases:
        dim = len(mean)
        points = rng.multivariate_normal(mean, covariance, size=int(N))
        centered = points-mean
        inverse = np.linalg.inv(covariance)
        mahalanobis2 = np.einsum("ni,ij,nj->n", centered, inverse, centered)
        central = mahalanobis2 <= chi2.ppf(.95, dim)
        active = 0 if dim == 1 else 1
        truth = -(centered@inverse.T)[:, active]
        for method in ("conventional", "peak_tail"):
            diagnostics = {}
            score = active_score(points, method=method, grid=grid, active=active,
                                 diagnostics=diagnostics)
            _require(score.shape == (len(points),) and np.isfinite(score).all(),
                     "Gaussian active-score shape or finiteness failure")
            relative_rmse = float(np.sqrt(np.mean((score[central]-truth[central])**2)
                                            /np.mean(truth[central]**2)))
            _require(relative_rmse < .5,
                     f"{dim}D {method} Gaussian central-score relative RMSE {relative_rmse:.4g} "
                     "exceeds the broad 0.5 sign/component sanity threshold")
            min_kernel = float(diagnostics["minimum_kernel_sigma_in_cells"])
            mesh_mass = float(diagnostics["minimum_mesh_mass"])
            _require(min_kernel > 1., "Validation Gaussian kernel is underresolved on the score mesh")
            _require(.999 < mesh_mass <= 1.+1e-10, "Score mesh loses appreciable Gaussian KDE mass")
            results.append(dict(dim=dim, method=method, N=int(N), grid=grid,
                                central_probability=.95, selected_particles=int(central.sum()),
                                central_score_relative_RMSE=relative_rmse,
                                sanity_threshold=.5, diagnostics=diagnostics))
    return dict(checks=results, note="Finite-sample KDE-score sanity checks, not production error bounds")


def check_pf_trajectories(N):
    model = _short_model("ou1d", .5)
    seed, dt, grid = 2026120841, .01, 257
    outputs = []
    initial = initial_samples(model, int(N), seed)
    initial_cov = np.cov(initial.T, bias=True).reshape(1, 1)
    for method in ("conventional", "peak_tail"):
        run = integrate_pf(model, int(N), method=method, seed=seed, dt=dt, grid=grid,
                           times=[0., .25, .5])
        weights = run["weights"]
        _require(np.array_equal(weights, np.full(int(N), 1./int(N))),
                 "PF particle masses changed or are not uniform")
        _require(abs(float(weights.sum())-1.) < 1e-12, "PF particle mass is not one")
        _require(np.isfinite(run["snapshots"]).all(), "Nonfinite PF trajectories")
        _require(np.array_equal(run["snapshots"][0], initial), "PF initial samples differ from declared stream")
        mean, covariance = sample_moments(run["snapshots"][-1], weights)
        true_mean, true_cov = exact_moments(model, model["T"])
        _require(float(covariance[0, 0]) > 1.05*float(initial_cov[0, 0]),
                 "Diffusion should broaden this initially narrow OU ensemble")
        outputs.append(dict(method=method, N=int(N), dt=dt, grid=grid,
                            final_mean=mean, final_covariance=covariance,
                            exact_mean=true_mean, exact_covariance=true_cov,
                            covariance_relative_error=_relative_norm(covariance-true_cov, true_cov),
                            solver_metadata=run["metadata"]))

    # The exact-score OU1D flow has the closed transport map
    # mean(t)+(Z0-mean(0))*sqrt(V(t)/V(0)). This checks the ODE code without
    # requiring empirical moments to equal population moments at finite N.
    oracle = integrate_pf(model, int(N), method="conventional", seed=seed, dt=dt,
                          grid=grid, times=[model["T"]], exact_score=True)
    mean0, covariance0 = exact_moments(model, 0.)
    meant, covariancet = exact_moments(model, model["T"])
    target = meant + (initial-mean0)*math.sqrt(covariancet[0, 0]/covariance0[0, 0])
    trajectory_error = _relative_norm(oracle["snapshots"][-1]-target, target)
    _require(trajectory_error < 1e-6, "Exact-score OU1D PF disagrees with its analytic transport map")
    return dict(ordinary_PF=outputs,
                exact_score_transport_map_relative_error=trajectory_error,
                exact_score_transport_map_tolerance=1e-6)


def check_reporting_purity():
    model = _short_model("ou1d", .2)
    N, seed = 1500, 2026120851
    args = dict(N=N, method="peak_tail", seed=seed, dt=.01, grid=257)
    terminal_only = integrate_pf(model, times=[.2], **args)
    multiple = integrate_pf(model, times=[0., .1, .2], **args)
    _require(np.array_equal(terminal_only["snapshots"][-1], multiple["snapshots"][-1]),
             "Adding reporting times changes PF trajectories")
    states = multiple["snapshots"].copy()
    masses = multiple["weights"].copy()
    grid = make_grid(model, [801])
    core = density(multiple["snapshots"][-1], multiple["weights"], grid)
    mean, covariance = exact_moments(model, .2)
    auxiliary = np.random.default_rng(2026120852).multivariate_normal(mean, covariance, size=6000)
    tail = density(auxiliary, None, grid)
    core_copy, tail_copy = core.copy(), tail.copy()
    fused, diagnostics = fuse(core, tail, grid, model["fusion_thresholds"])
    _require(np.array_equal(core, core_copy) and np.array_equal(tail, tail_copy),
             "Output fusion mutated its input density fields")
    _require(np.array_equal(multiple["snapshots"], states)
             and np.array_equal(multiple["weights"], masses),
             "Output reconstruction mutated PF states or masses")
    _require(np.isfinite(fused).all() and np.all(fused >= 0), "Invalid fused reporting density")
    _require(abs(float(fused.sum()*grid.volume)-1.) < 1e-12, "Fused density is not normalized")
    return dict(N=N, report_schedules=[[.2], [0., .1, .2]],
                terminal_states_identical=True, reporting_inputs_unchanged=True,
                fused_mass=float(fused.sum()*grid.volume), fusion_diagnostics=diagnostics,
                note="The auxiliary Gaussian samples test purity of reconstruction, not the Girsanov sampler")


def nonlinear_step_halving(model_id, N):
    """Matched-particle deterministic comparison at dt=.01 and .005."""
    model = get_case(model_id, 0)
    seed = 2026120861 if model_id == "rayleigh" else 2026120862
    grid = 129 if model["dim"] == 2 else 65
    dt_values = (.01, .005)
    runs = [integrate_pf(model, int(N), method="peak_tail", seed=seed, dt=dt,
                          grid=grid, times=[model["T"]]) for dt in dt_values]
    coarse, fine = [run["snapshots"][-1] for run in runs]
    _require(np.isfinite(coarse).all() and np.isfinite(fine).all(),
             "Nonfinite states in nonlinear time-step comparison")
    for run in runs:
        _require(np.array_equal(run["weights"], np.full(int(N), 1./int(N))),
                 "Nonlinear time-step comparison changed PF masses")
    mean_coarse, covariance_coarse = sample_moments(coarse)
    mean_fine, covariance_fine = sample_moments(fine)
    evaluation_shape = [121, 121] if model["dim"] == 2 else [41, 51, 41]
    evaluation_grid = make_grid(model, evaluation_shape)
    rho_coarse = density(coarse, None, evaluation_grid)
    rho_fine = density(fine, None, evaluation_grid)
    comparison = metrics(rho_coarse, rho_fine, evaluation_grid)
    return dict(model=model_id, N=int(N), seed=seed, T=model["T"],
                score_mesh=grid, density_grid=evaluation_shape, time_steps=list(dt_values),
                matched_state_relative_RMS_difference=_relative_norm(coarse-fine, fine),
                mean_difference=mean_coarse-mean_fine,
                covariance_relative_difference=_relative_norm(covariance_coarse-covariance_fine,
                                                               covariance_fine),
                density_difference_relative_to_fine=comparison,
                coarse_solver_metadata=runs[0]["metadata"],
                fine_solver_metadata=runs[1]["metadata"],
                interpretation="Observed sensitivity at fixed N and mesh; no convergence order is inferred")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="Run bounded analytic checks (the default suite)")
    parser.add_argument("--nonlinear", action="store_true", help="Also run matched-particle nonlinear step-halving studies")
    parser.add_argument("--nonlinear-models", nargs="+", choices=("rayleigh", "bouc_wen"),
                        default=["rayleigh", "bouc_wen"])
    parser.add_argument("--sde-particles", type=int, default=50_000)
    parser.add_argument("--score-particles", type=int, default=5_000)
    parser.add_argument("--pf-particles", type=int, default=2_000)
    parser.add_argument("--nonlinear-particles", type=int, default=3_000)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent/"results"/"validation.json")
    args = parser.parse_args(argv)
    for label in ("sde_particles", "score_particles", "pf_particles", "nonlinear_particles"):
        if getattr(args, label) < 2:
            parser.error(f"--{label.replace('_', '-')} must be at least two")
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    report = ValidationReport(settings)
    warmup_started = time.perf_counter()
    warmup()
    report.data["warmup_seconds"] = float(time.perf_counter()-warmup_started)
    report.run("exact_ou_moments_and_density_normalization", check_exact_ou)
    report.run("zero_control_likelihood_identity", check_zero_control)
    for model_id in ("ou1d", "ou2d"):
        report.run(f"girsanov_{model_id}_weighted_moments",
                   lambda model_id=model_id: check_controlled_moments(model_id, args.sde_particles))
    report.run("central_gaussian_active_score", lambda: check_gaussian_scores(args.score_particles))
    report.run("finite_pf_mass_and_exact_score_transport", lambda: check_pf_trajectories(args.pf_particles))
    report.run("reporting_schedule_and_fusion_purity", check_reporting_purity)
    if args.nonlinear:
        for model_id in args.nonlinear_models:
            report.run(f"nonlinear_step_halving_{model_id}",
                       lambda model_id=model_id: nonlinear_step_halving(model_id, args.nonlinear_particles))
    return 0 if report.save(args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
