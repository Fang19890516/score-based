"""Reproducible probability-flow and Girsanov proposal solvers.

This module implements the *two-branch* formulation in the revised Section 2.
Probability-flow particles have fixed, uniform masses. An independent stochastic
proposal has evolving likelihood ratios. Reporting-time density fusion belongs
to analysis.py and is never fed back into these particle trajectories.

The full-covariance Gaussian KDE is accelerated by cloud-in-cell deposition in
whitened coordinates, derivative-of-Gaussian filtering, and linear interpolation.
Every RK4 stage reconstructs its own score. Mesh/KDE error remains separate from
the deterministic time-integrator error; RK4 alone is not a density-order claim.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from numba import njit
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import logsumexp

METHODS = ("conventional", "peak_tail")
METHOD_SETTINGS = {
    "conventional_bandwidth_scale": 1.0,
    "narrow_bandwidth_scale": 0.85,
    "wide_bandwidth_scale": 1.75,
    "blend_core_relative_peak": 0.1,
    "blend_tail_relative_peak": 0.001,
    "relative_density_floor": 1e-10,
    "kernel_truncate": 4.0,
}


def _parameter_array(model):
    """One explicit parameter convention for both NumPy and Numba engines."""
    p = model["params"]
    kind = {"ou1d": 0, "ou2d": 1, "rayleigh": 2, "bouc_wen": 3}[model["id"]]
    defaults = dict(lam=0., K=0., C=0., sigma=0., omega=1., zeta=0.,
                    epsilon=0., D=0., m=1., c=0., k=0., alpha=0., A=1.,
                    beta=.5, gamma=.5, n=2., Dv=0.)
    defaults.update(p)
    if "lambda" in p:
        defaults["lam"] = p["lambda"]
    return np.array([kind] + [defaults[k] for k in
                    ("lam", "K", "C", "sigma", "omega", "zeta", "epsilon",
                     "D", "m", "c", "k", "alpha", "A", "beta", "gamma", "n", "Dv")],
                    dtype=np.float64)


def noise_amplitude(model):
    p = model["params"]
    if model["id"] in ("ou1d", "ou2d"):
        return float(p["sigma"])
    if model["id"] == "rayleigh":
        return float(np.sqrt(2 * p["D"]))
    return float(np.sqrt(2 * p["Dv"]))


def drift(points, model):
    """The physical drifts printed in the supplied manuscript; no t dependence."""
    p = model["params"]
    points = np.asarray(points)
    result = np.empty_like(points)
    kind = model["id"]
    if kind == "ou1d":
        result[:, 0] = -p.get("lam", p.get("lambda", 0.)) * points[:, 0]
        return result
    x, v = points[:, 0], points[:, 1]
    result[:, 0] = v
    if kind == "ou2d":
        result[:, 1] = -p["K"] * x - p["C"] * v
    elif kind == "rayleigh":
        result[:, 1] = (-2 * p["zeta"] * p["omega"] * v
                        - p["omega"]**2 * x + p["epsilon"] * (1-v*v) * v)
    elif kind == "bouc_wen":
        h = points[:, 2]
        result[:, 1] = (-p["c"] * v - p["k"] * x - p["alpha"] * h) / p["m"]
        result[:, 2] = (p["A"] * v - p["beta"] * np.abs(v) * np.abs(h)**(p["n"]-1) * h
                        - p["gamma"] * v * np.abs(h)**p["n"])
    else:
        raise ValueError(f"Unknown model {kind}")
    return result


def initial_samples(model, n, seed):
    rng = np.random.default_rng(int(seed))
    mean = np.asarray(model["initial_mean"], dtype=float)
    std = np.asarray(model["initial_std"], dtype=float)
    if mean.shape != (model["dim"],) or std.shape != mean.shape:
        raise ValueError("Initial mean and standard deviation must have dim entries")
    if np.any(std <= 0):
        raise ValueError("A nonsingular Gaussian initial density is required")
    return np.ascontiguousarray(mean + rng.standard_normal((int(n), model["dim"])) * std)


@njit(cache=True)
def _deposit(white, weights, lower, spacing, size):
    """Mass-conservative CIC deposition, with no boundary clipping/reflection."""
    count, dim = white.shape
    total = size ** dim
    mass = np.zeros(total, dtype=np.float64)
    for i in range(count):
        b0 = int(math.floor((white[i, 0]-lower[0])/spacing[0]))
        f0 = (white[i, 0]-lower[0])/spacing[0]-b0
        b1, b2, f1, f2 = 0, 0, 0., 0.
        if dim > 1:
            b1 = int(math.floor((white[i, 1]-lower[1])/spacing[1]))
            f1 = (white[i, 1]-lower[1])/spacing[1]-b1
        if dim > 2:
            b2 = int(math.floor((white[i, 2]-lower[2])/spacing[2]))
            f2 = (white[i, 2]-lower[2])/spacing[2]-b2
        if b0 < 0 or b0 >= size-1 or (dim > 1 and (b1 < 0 or b1 >= size-1)) or (dim > 2 and (b2 < 0 or b2 >= size-1)):
            raise ValueError("Particle outside KDE deposition mesh")
        for a in range(2):
            v0 = f0 if a else 1-f0
            if dim == 1:
                mass[b0+a] += weights[i]*v0
            else:
                for b in range(2):
                    v1 = f1 if b else 1-f1
                    if dim == 2:
                        mass[(b0+a)*size+b1+b] += weights[i]*v0*v1
                    else:
                        for c in range(2):
                            v2 = f2 if c else 1-f2
                            mass[((b0+a)*size+b1+b)*size+b2+c] += weights[i]*v0*v1*v2
    return mass


@njit(cache=True)
def _interpolate(field, white, lower, spacing, size):
    count, dim = white.shape
    values = np.empty(count, dtype=np.float64)
    for i in range(count):
        b0 = int(math.floor((white[i, 0]-lower[0])/spacing[0]))
        f0 = (white[i, 0]-lower[0])/spacing[0]-b0
        b1, b2, f1, f2 = 0, 0, 0., 0.
        if dim > 1:
            b1 = int(math.floor((white[i, 1]-lower[1])/spacing[1]))
            f1 = (white[i, 1]-lower[1])/spacing[1]-b1
        if dim > 2:
            b2 = int(math.floor((white[i, 2]-lower[2])/spacing[2]))
            f2 = (white[i, 2]-lower[2])/spacing[2]-b2
        if b0 < 0 or b0 >= size-1 or (dim > 1 and (b1 < 0 or b1 >= size-1)) or (dim > 2 and (b2 < 0 or b2 >= size-1)):
            values[i] = np.nan
            continue
        result = 0.
        for a in range(2):
            v0 = f0 if a else 1-f0
            if dim == 1:
                result += v0*field[b0+a]
            else:
                for b in range(2):
                    v1 = f1 if b else 1-f1
                    if dim == 2:
                        result += v0*v1*field[(b0+a)*size+b1+b]
                    else:
                        for c in range(2):
                            v2 = f2 if c else 1-f2
                            result += v0*v1*v2*field[((b0+a)*size+b1+b)*size+b2+c]
        values[i] = result
    return values


def kde_geometry(points, weights=None):
    points = np.asarray(points, dtype=float)
    n, dim = points.shape
    if dim not in (1, 2, 3):
        raise ValueError("The supplied benchmarks have dimensions one through three")
    if weights is None:
        weights = np.full(n, 1./n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Invalid KDE weights")
    weights = weights/weights.sum()
    mean = weights @ points
    centered = points-mean
    covariance = (centered.T*weights) @ centered
    ridge = max(float(np.trace(covariance))/dim, 1e-10)*1e-9
    chol = np.linalg.cholesky(covariance + ridge*np.eye(dim))
    inverse = np.linalg.inv(chol)
    white = np.ascontiguousarray(centered @ inverse.T)
    neff = float(1./np.dot(weights, weights))
    return weights, mean, covariance, chol, inverse, white, neff**(-1./(dim+4)), neff


def active_score(points, weights=None, method="conventional", grid=129, active=1,
                 diagnostics=None, relative_floor=1e-10):
    """Evaluate the reconstructed active score at its own particle positions.

    H = scale^2 N_eff^(-2/(d+4)) Sigma, with a small covariance ridge.
    Narrow/wide score fields are blended by the narrow density's relative peak.
    Mesh values contain probability masses, so common volume/Jacobian factors
    cancel in the log gradient. All Gaussian filters have constant-zero padding.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown PF method {method}")
    points = np.asarray(points, dtype=float)
    n, dim = points.shape
    active = 0 if dim == 1 else int(active)
    if not np.isfinite(points).all():
        raise FloatingPointError("Nonfinite particle positions before score reconstruction")
    grid = int(grid)
    if grid < 9:
        raise ValueError("KDE mesh needs at least nine nodes per axis")
    weights, mean, covariance, chol, inverse, white, h, neff = kde_geometry(points, weights)
    wide = 1.75 if method == "peak_tail" else 1.
    margin = 4.*wide*h
    lower = np.minimum(-5., white.min(axis=0)-margin)
    upper = np.maximum(5., white.max(axis=0)+margin)
    spacing = (upper-lower)/(grid-1)
    mass = _deposit(white, weights, lower, spacing, grid).reshape((grid,)*dim)
    coeff = inverse[:, active]

    def field(scale):
        sigma = scale*h/spacing
        # scipy.ndimage.gaussian_filter applies one-dimensional passes in
        # increasing axis order. Reuse only their identical smoothing prefixes;
        # derivative branches keep exactly the same axis order and kernels.
        # Inverse Cholesky is lower triangular: the active=1 derivative has
        # no axis-0 branch, making prefix reuse especially useful in 2D/3D.
        prefix = [mass]
        for axis in range(dim):
            if sigma[axis] > 1e-15:  # The same skip rule as gaussian_filter.
                prefix.append(gaussian_filter1d(
                    prefix[-1], sigma[axis], axis=axis, order=0,
                    mode="constant", cval=0., truncate=4.))
            else:
                prefix.append(prefix[-1])
        smooth = prefix[-1]
        derivative = np.zeros_like(smooth)
        for axis in range(dim):
            if abs(coeff[axis]) > 1e-15:
                branch = prefix[axis]
                for following in range(axis, dim):
                    if sigma[following] > 1e-15:
                        branch = gaussian_filter1d(
                            branch, sigma[following], axis=following,
                            order=1 if following == axis else 0,
                            mode="constant", cval=0., truncate=4.)
                derivative += (coeff[axis]/spacing[axis])*branch
        floor = max(float(relative_floor)*float(smooth.max()), np.finfo(float).tiny)
        return smooth, derivative/(smooth+floor), sigma

    if method == "conventional":
        smooth, score, sigma = field(1.)
        min_sigma = float(np.min(sigma))
    else:
        narrow, score_narrow, sigma_narrow = field(.85)
        smooth, score_wide, sigma_wide = field(1.75)
        floor = max(relative_floor*float(narrow.max()), np.finfo(float).tiny)
        rho = -np.log((narrow+floor)/(narrow.max()+floor))
        eta = np.clip((rho+np.log(.1))/np.log(100.), 0., 1.)
        tail_weight = eta*eta*(3.-2.*eta)
        score = (1.-tail_weight)*score_narrow + tail_weight*score_wide
        min_sigma = float(np.min(sigma_narrow))
    result = _interpolate(np.ascontiguousarray(score.ravel()), white, lower, spacing, grid)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite interpolated KDE score")
    if diagnostics is not None:
        diagnostics["field_evaluations"] = diagnostics.get("field_evaluations", 0)+1
        diagnostics["minimum_kernel_sigma_in_cells"] = min(diagnostics.get("minimum_kernel_sigma_in_cells", np.inf), min_sigma)
        diagnostics["minimum_mesh_mass"] = min(diagnostics.get("minimum_mesh_mass", 1.), float(smooth.sum()))
        diagnostics["maximum_abs_active_score"] = max(diagnostics.get("maximum_abs_active_score", 0.), float(np.max(np.abs(result))))
    return result


def exact_gaussian(model, t):
    """Transient OU mean and covariance, independent of any particle method."""
    p = model["params"]
    initial_mean = np.asarray(model["initial_mean"], dtype=float)
    initial_cov = np.diag(np.asarray(model["initial_std"], dtype=float)**2)
    sigma = p["sigma"]
    if model["id"] == "ou1d":
        lam = p.get("lam", p.get("lambda", 0.))
        decay = np.exp(-lam*t)
        var = initial_cov[0, 0]*decay**2 + sigma**2/(2*lam)*(1-decay**2)
        return initial_mean*decay, np.array([[var]])
    if model["id"] != "ou2d":
        raise ValueError("Only the OU benchmarks have analytic Gaussian truth")
    A = np.array([[0., 1.], [-p["K"], -p["C"]]])
    Q = np.array([[0., 0.], [0., sigma*sigma]])
    stationary = solve_continuous_lyapunov(A, -Q)
    transition = expm(A*t)
    covariance = stationary + transition @ (initial_cov-stationary) @ transition.T
    return transition @ initial_mean, (covariance+covariance.T)*.5


def _reporting_schedule(model, dt, times):
    T = float(model["T"])
    steps = int(round(T/dt))
    if steps < 1 or abs(steps*dt-T) > 1e-9:
        raise ValueError("Final time must be an integer multiple of dt")
    times = np.array(sorted(set(float(x) for x in ([T] if times is None else times))), dtype=float)
    indices = np.rint(times/dt).astype(np.int64)
    if not len(times) or np.any(times < 0) or np.any(times > T+1e-10) or np.max(np.abs(indices*dt-times)) > 1e-9:
        raise ValueError("Reporting times must lie on the integration grid")
    return times, indices, steps


def _check_state(points):
    if not np.isfinite(points).all():
        raise FloatingPointError("Nonfinite propagated state")
    if np.max(np.abs(points)) > 1e6:
        raise FloatingPointError("State exceeds the declared numerical failure bound 1e6")


def integrate_pf(model, N, method, seed, dt=.01, grid=None, times=None,
                 exact_score=False, progress: Callable | None=None):
    """Propagate one ensemble; reconstruct the interacting score at every stage."""
    if method not in METHODS or int(N) < 2:
        raise ValueError("Choose a declared PF method and N >= 2")
    N, dim = int(N), int(model["dim"])
    grid = int(grid or {1: 401, 2: 129, 3: 65}[dim])
    times, output_steps, steps = _reporting_schedule(model, float(dt), times)
    started = time.perf_counter()
    points = initial_samples(model, N, seed)
    weights = np.full(N, 1./N)
    snapshots = np.empty((len(times), N, dim), dtype=float)
    out_index = 0
    if output_steps[0] == 0:
        snapshots[0] = points
        out_index = 1
    active = 0 if dim == 1 else 1
    diffusion = .5*noise_amplitude(model)**2
    diagnostics = {}

    def velocity(x, t):
        if exact_score:
            mean, covariance = exact_gaussian(model, t)
            score = -((x-mean) @ np.linalg.inv(covariance).T)[:, active]
        else:
            score = active_score(x, weights, method, grid, active, diagnostics)
        result = drift(x, model)
        result[:, active] -= diffusion*score
        return result

    for n in range(steps):
        t = n*dt
        k1 = velocity(points, t)
        k2 = velocity(points+.5*dt*k1, t+.5*dt)
        k3 = velocity(points+.5*dt*k2, t+.5*dt)
        k4 = velocity(points+dt*k3, t+dt)
        points += (dt/6.)*(k1+2*k2+2*k3+k4)
        _check_state(points)
        if out_index < len(times) and n+1 == output_steps[out_index]:
            snapshots[out_index] = points
            out_index += 1
            if progress is not None:
                progress(n+1, steps)
    if out_index != len(times):
        raise RuntimeError("A requested snapshot was not written")
    metadata = dict(model=model["id"], N=N, method=method, seed=int(seed), dt=float(dt),
                    grid=grid, runtime_seconds=float(time.perf_counter()-started),
                    ESS=float(N), weights_fixed=True, particle_clipping=False,
                    boundary_reflection=False, numerical_failure_bound=1e6,
                    integrator="RK4", score_refresh="every RK4 stage",
                    exact_score=bool(exact_score),
                    score_reconstruction="full-covariance whitened CIC Gaussian KDE; derivative-of-Gaussian; linear interpolation",
                    settings=METHOD_SETTINGS.copy(), **diagnostics)
    return dict(times=times, snapshots=snapshots, weights=weights, metadata=metadata)


@njit(cache=True)
def _em_engine(points, parameters, dt, steps, output_steps, controlled, control_scale, vs, rng_seed):
    """Euler--Maruyama with simultaneous old-state drift and likelihood updates."""
    np.random.seed(rng_seed)
    n, dim = points.shape
    kind = int(parameters[0])
    lam, K, C, sigma = parameters[1], parameters[2], parameters[3], parameters[4]
    omega, zeta, epsilon, D = parameters[5], parameters[6], parameters[7], parameters[8]
    m, c, k, alpha = parameters[9], parameters[10], parameters[11], parameters[12]
    A, beta, gamma, power, Dv = parameters[13], parameters[14], parameters[15], parameters[16], parameters[17]
    if kind == 2:
        sigma = math.sqrt(2*D)
    elif kind == 3:
        sigma = math.sqrt(2*Dv)
    count = len(output_steps)
    snapshots = np.empty((count, n, dim), dtype=np.float64)
    logweights = np.empty((count, n), dtype=np.float64)
    ell = np.zeros(n, dtype=np.float64)
    out_index = 0
    if output_steps[0] == 0:
        snapshots[0] = points
        logweights[0] = ell
        out_index = 1
    sqrtdt = math.sqrt(dt)
    for step in range(steps):
        for i in range(n):
            x = points[i, 0]
            v = points[i, 1] if dim > 1 else x
            theta = control_scale*math.tanh(v/vs) if controlled else 0.
            dW = sqrtdt*np.random.standard_normal()
            if kind == 0:
                points[i, 0] = x + (-lam*x + sigma*theta)*dt + sigma*dW
            elif kind == 1:
                points[i, 0] = x + v*dt
                points[i, 1] = v + (-K*x-C*v+sigma*theta)*dt + sigma*dW
            elif kind == 2:
                points[i, 0] = x + v*dt
                points[i, 1] = v + (-2*zeta*omega*v-omega*omega*x+epsilon*(1-v*v)*v+sigma*theta)*dt + sigma*dW
            else:
                h = points[i, 2]
                points[i, 0] = x + v*dt
                points[i, 1] = v + ((-c*v-k*x-alpha*h)/m+sigma*theta)*dt + sigma*dW
                points[i, 2] = h + (A*v-beta*abs(v)*abs(h)**(power-1)*h-gamma*v*abs(h)**power)*dt
            ell[i] -= theta*dW + .5*theta*theta*dt
        if out_index < count and step+1 == output_steps[out_index]:
            snapshots[out_index] = points
            logweights[out_index] = ell
            out_index += 1
    return snapshots, logweights


def integrate_sde(model, N, seed, dt=.01, controlled=False, times=None,
                  kappa=1.2, vs=.25):
    """Simulate the independent proposal or an ordinary MCS comparator.

    The same initial seed and N give the same initial samples. Controlled and
    uncontrolled calls with the same seed, N, and dt use identical Wiener
    increments. Slicing independent trajectories is valid; it is never used to
    manufacture smaller interacting-PF ensembles.
    """
    N = int(N)
    if N < 1 or dt <= 0 or vs <= 0:
        raise ValueError("N, dt and vs must be positive")
    times, output_steps, steps = _reporting_schedule(model, float(dt), times)
    started = time.perf_counter()
    points = initial_samples(model, N, seed)
    rng_seed = int((int(seed) ^ 0xA5B35705) & 0xffffffff)
    snapshots, logweights = _em_engine(
        points, _parameter_array(model), float(dt), steps, output_steps,
        bool(controlled), float(kappa)/math.sqrt(float(model["T"])), float(vs), rng_seed)
    _check_state(snapshots)
    if not np.isfinite(logweights).all():
        raise FloatingPointError("Nonfinite likelihood ratios")
    diagnostics = []
    for ell in logweights:
        lognorm = logsumexp(ell)
        w = np.exp(ell-lognorm)
        diagnostics.append(dict(raw_likelihood_mean=float(np.exp(lognorm-math.log(N))),
                                ESS=float(1./np.dot(w, w)), ESS_ratio=float(1./(N*np.dot(w, w)))))
    metadata = dict(model=model["id"], N=N, method="controlled_IS" if controlled else "MCS",
                    seed=int(seed), initial_rng="numpy.default_rng", wiener_rng="Numba NumPy MT19937",
                    wiener_seed=rng_seed, dt=float(dt), runtime_seconds=float(time.perf_counter()-started),
                    integrator="Euler--Maruyama", controlled=bool(controlled),
                    kappa=float(kappa) if controlled else 0., vs=float(vs),
                    control="kappa/sqrt(T)*tanh(active_coordinate/vs)",
                    weights_fixed=not bool(controlled), likelihood_diagnostics=diagnostics,
                    particle_clipping=False, boundary_reflection=False, numerical_failure_bound=1e6,
                    likelihood_update="-theta_n*dW_n-.5*theta_n^2*dt; same increment as proposal")
    return dict(times=times, snapshots=snapshots, logweights=logweights, metadata=metadata)


def warmup():
    """Compile small Numba kernels outside measured production tasks."""
    points = np.array([[-.1], [.1]])
    lower, spacing = np.array([-1.]), np.array([.25])
    mass = _deposit(points, np.array([.5, .5]), lower, spacing, 9)
    _interpolate(mass, points, lower, spacing, 9)
    model = dict(id="ou1d", dim=1, params=dict(lam=.5, sigma=.2),
                 initial_mean=[0.], initial_std=[.1], T=.01)
    integrate_sde(model, 2, 1, dt=.01, times=[.01])


