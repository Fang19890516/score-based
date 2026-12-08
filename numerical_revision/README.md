# Reproducible two-branch SIPF numerical study

This directory implements the current score-informed importance-sampled
probability-flow formulation: deterministic PF transport, an independent
controlled diffusion with Girsanov likelihood ratios, and calibrated density
fusion only at reporting times. It is a new implementation of the manuscript's
Section 2. The older notebook in the repository is retained separately.

The earlier fixed-initial-weight, one-ensemble IS-PF archive is a different
algorithm and is not used as a source of performance numbers here.

## Reproduce

Use Python 3.12 and install the versions recorded in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python validate.py --quick --output results/validation_quick.json
python run_study.py --pilot --cases 0 --jobs 2 --out results_pilot
python run_study.py --jobs 6 --out results
python validate.py --nonlinear --output results/validation_nonlinear.json
python reference_checks.py --reference --primary-results results --output results/reference_checks.json
python reference_checks.py --mesh --output results/mesh_checks.json
python density_mesh_check.py --results results
python production_mesh_check.py --results results
python plot_results.py --results results --out figures
```

The completed numerical results are summarized in [RESULTS.md](RESULTS.md),
with per-run metrics and diagnostic reports in `results_summary/`.

The production runner writes each reference and ensemble through an atomic
rename. Re-running resumes validated files. A changed physical model, solver,
count, seed, time step, or proposal invalidates the matching cached run.
Use a fresh results directory after changing settings. Pilot data are never
pooled with production data. `run_manifest.json` records the source digest,
versions, platform, worker count, and thread limits.
The recorded campaign also used `precompute.py` with two spare workers for
eight future cases. It fills the same validated caches and leaves global
aggregation to the main runner; `precompute_manifest.json` records that work.

## Predeclared experiment

`models.py` contains all 48 physical parameter cases and initial distributions.
`study_config.json` contains the complete numerical protocol. Both are fixed
before the production campaign. There are 12 cases per model and three
repeats per case: 144 paired experiment units. The nonlinear parameter arrays
are explicitly specified for this new campaign; unprovided arrays and old
reported manuscript values are not treated as reproducible evidence.

| Model | State | Final time | PF count | Auxiliary count used by SIPF | Matched total count |
|---|---|---:|---:|---:|---:|
| 1D OU | x | 10 | 10,000 | 50,000 | 60,000 |
| 2D OU oscillator | x,v | 8 | 30,000 | 50,000 | 80,000 |
| Rayleigh oscillator | x,v | 3 | 30,000 | 50,000 | 80,000 |
| Bouc-Wen system | x,v,h | 2 | 30,000 | 50,000 | 80,000 |

The Bouc-Wen drift convention is `dv=(-c*v-k*x-alpha*h)/m*dt+sqrt(2*Dv)*dW`.
Its initial state is Gaussian as declared in `models.py`; no bounded-coordinate
transform, artificial clipping, reflection, or deletion of particles is used.
The Rayleigh drift includes both `-2*zeta*omega*v` and
`epsilon*(1-v*v)*v`. These conventions differ from the earlier fixed-weight
archive and must not be interchanged.

## Compared estimators and sample accounting

1. `conventional`: one Scott-bandwidth PF score, uniform particle masses.
2. `peak_tail`: narrow/wide PF score blend using the same initial PF samples.
3. `sipf`: Peak-tail PF plus the first `Nis` independent controlled trajectories.
4. `mcs`: ordinary MCS with `Npf+Nis` paths.
5. `is_only`: controlled-IS KDE with `Npf+Nis` paths, without PF or fusion.

MCS and controlled IS share initial draws and Brownian increments to make their
comparison paired. They are independent of the PF ensemble and of the
large nonlinear reference. A prefix of independent SDE paths is a valid smaller
sample; a smaller interacting PF simulation is never manufactured by slicing
a larger PF run. Every PF count is integrated at its stated count.

PF masses stay fixed. Auxiliary likelihood ratios evolve according to the
same pre-step control and Wiener increments as the proposal. Their raw mean,
standard error and effective sample size are recorded before self-normalization.
SIPF's output is never fed back into the transported PF particles.

## Solver and reconstruction details

PF uses RK4 at `dt=0.01`, reconstructing the score at every stage. A
full-covariance Gaussian KDE is accelerated on a dynamically whitened mesh
using cloud-in-cell deposition, Gaussian filtering, derivative-of-Gaussian
gradients and multilinear interpolation. Transport mesh sizes are 401 in 1D,
129 squared in 2D, and 65 cubed in 3D. The active score is the x component in
1D and the v component for the oscillators; it is always a derivative of the
full joint KDE. The relative score floor is `1e-10` of its mesh peak.

Conventional PF uses Scott multiplier 1.0. Peak-tail PF blends multipliers
0.85 and 1.75, using a cubic transition between local relative density levels
0.1 and 0.001. Exact formulas are in `solver.active_score`. The use of RK4
does not imply fourth-order accuracy of the complete particle/KDE/mesh method.

The controlled process uses Euler-Maruyama at `dt=0.01`, with
`theta=1.2/sqrt(T)*tanh(v/0.25)` (x in 1D). The proposal modifies the drift
only through G. No inverse of the singular diffusion matrix is required.
The log likelihood update is `-theta*dW-0.5*theta**2*dt`.

Reporting KDEs use the full weighted covariance and Scott bandwidth with
ESS in place of N when weighted. Reconstruction meshes are at least 2049
points in 1D, 257 squared in 2D, and 193 cubed in 3D. Evaluation grids and
domains are fixed across methods and repeats, with cell centers and volume
recorded by `analysis_tools.make_grid`.

Fusion thresholds are listed per model in `models.py`. Overlap calibration
uses weights `chi*(1-chi)` and trims log ratios to their 10th-90th percentiles
when at least 20 valid cells exist. The log calibration factor is bounded to
[-4,4]. An empty overlap is an explicit failure. The fusion normalization
rescales the whole output; the probability core is retained up to that common
normalization, rather than being exactly unchanged.

## References and interpretation

OU references use their exact transient Gaussian mean/covariance and density,
independent of numerical KDE. Nonlinear references use 1,000,000 ordinary MCS
paths, independent seeds, and `dt=0.0025`. Baseline transient snapshots are at
T/4, T/2 and T; other parameter cases are evaluated at T. All simulation state
updates use float64. Cached snapshots use float32, with likelihoods retained
in float64. Subsequent reconstruction uses float64.

Eight reference blocks estimate pointwise sampling standard errors at the same
full-reference KDE covariance, bandwidth and mesh. The resolved tail is
`1e-4 <= p_ref/pmax <= 1e-2` with relative standard error at most 25 percent.
This mask is fixed across compared methods/repeats. Block error accounts for
Monte Carlo sampling variability at the fitted bandwidth, not KDE smoothing,
mesh or time-discretization bias. Paired time-step refinement and spatial checks
are saved separately.

`E_p` is relative joint-density L2 error before domain normalization.
`E_tail` is the same metric on the resolved tail. `E_tail_logp` is the RMSE
of the natural log density on that tail. `E_logp` uses all reference-active cells
above `1e-6*pmax` and is only a broad reference-agreement diagnostic.
`JS` is computed after normalizing both fields on the common reporting domain.
Captured masses, normalization C, alpha, overlap counts and ESS are retained.

Each individual error is computed before averaging the three repeats in a case.
Robustness summaries then take medians over the 12 case means. Paired percentage
changes are calculated case by case; they need not equal a percentage change
between two medians. Physical parameter variation is not repeat uncertainty.

The 3D Bouc-Wen PDF errors are full joint-density errors. Displayed p(x,v)
surfaces integrate out h using its cell width; marginal agreement alone is not
evidence of full 3D accuracy. Likewise, improved density/log-density errors do
not establish improved transport scores. Exact OU score errors are stored
separately for the actual conventional/Peak-tail reconstruction.

Timings are observed during concurrent execution. The SIPF runtime field sums
PF time and the shared larger auxiliary simulation used by the IS-only ablation;
it is not a dedicated SIPF runtime measurement. No timing is synthesized by
scaling counts, and no wall-clock speedup is claimed from these runs. Runtime
fields cover the complete trajectory and are repeated on its reporting rows;
they are not cumulative timings at the individual reporting times.

## Figures

`plot_results.py` follows the official [Nature figure specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/)
and [panel/export guidance](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/):
183 mm width, 5-7 pt sans-serif text, 8 pt lowercase bold panel labels,
accessible colours, no background grids, embedded TrueType fonts and editable
vector PDF/SVG. Liberation Sans is the installed substitute for Arial/Helvetica.
PNG previews are exported at 450 dpi. Display crops are shared across compared
fields and never change metric domains. A figure manifest records input hashes.

## Files

- `models.py`: physical equations, initial distributions and parameter arrays.
- `solver.py`: stage-consistent PF and controlled/uncontrolled SDE engines.
- `analysis_tools.py`: reference reconstruction, error metrics and output fusion.
- `run_study.py`: resumable runs, per-case diagnostics and aggregate statistics.
- `validate.py`: analytical checks and nonlinear PF time-step sensitivity.
- `reference_checks.py`: coupled reference refinement and PF mesh sensitivity.
- `density_mesh_check.py`: representative reporting-mesh sensitivity against a fixed reference mask.
- `production_mesh_check.py`: score-mesh refinement at the full production count, reusing cached primary inputs.
- `precompute.py`: optional independent-case cache filling during a long campaign.
- `export_release.py`: completeness audit, result tables and release hashes.
- `plot_results.py`: result-driven figures.
- `study_config.json`: frozen protocol and settings.
- `results_summary/`: small production tables, diagnostics and validation reports
  retained with the code release after completion. Large particle snapshots are
  excluded from Git and can be regenerated from the recorded seeds.
