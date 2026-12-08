# Equal-sample-budget SIPF study

This extension compares conventional probability flow (PF), peak–tail probability flow (PT), and the two-branch SIPF estimator at the same total number of samples used by each estimator. It evaluates all four benchmark models, 12 parameter cases per model, and three independent repeats. Every error is evaluated at the model's terminal time. Performance values and the selected allocation are generated from the complete study; this document specifies the experiment and its reproduction.

The original physical models, probability-flow equations, score estimators, integrators, reporting KDE, fusion rule, and error definitions are retained in `models.py`, `solver.py`, and `analysis_tools.py`. The equal-budget scripts change sample allocation and scheduling. The original source is identified by commit `17aa4cb3924a63940a957a7d53e96409106a8996`; the run protocol also records the SHA-256 hash of `models.py` and `solver.py`.

## Environment

The study environment uses Python **3.12.16** with these installed versions:

```text
numpy==2.3.5
scipy==1.17.0
numba==0.68.1
llvmlite==0.50.0
pandas==2.2.3
matplotlib==3.10.8
Pillow==13.0.0
psutil==7.2.2
```

Create an environment with Python 3.12.16, then install the pinned dependencies:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 numba==0.68.1 llvmlite==0.50.0 pandas==2.2.3 matplotlib==3.10.8 Pillow==13.0.0 psutil==7.2.2
```

Commands below are run from the directory containing this README. Propagation and reporting limit numerical-library threads to one per worker. The production scheduling uses eight regular propagation processes, one optional worker that fills the last small-N Bouc–Wen tasks, and one live reporting process; the final reporting validation can use four processes. Worker counts affect scheduling, not seeds or sample allocations. Numba compilation is excluded from solver runtime metadata after warm-up.

## Sample allocations and fairness scope

Let `B` be the total sample budget and `r` the fraction allocated to importance sampling. Conventional PF and PT each propagate `B` physical particles for every allocation. SIPF uses `(1-r)B` interacting PT particles and `rB` independent controlled SDE trajectories.

| Total budget `B` | IS fraction `r` | Conventional PF | PT | SIPF physical PT particles | SIPF controlled IS trajectories |
|---:|---:|---:|---:|---:|---:|
| 30,000 | 20% | 30,000 | 30,000 | 24,000 | 6,000 |
| 30,000 | 50% | 30,000 | 30,000 | 15,000 | 15,000 |
| 30,000 | 80% | 30,000 | 30,000 | 6,000 | 24,000 |
| 50,000 | 20% | 50,000 | 50,000 | 40,000 | 10,000 |
| 50,000 | 50% | 50,000 | 50,000 | 25,000 | 25,000 |
| 50,000 | 80% | 50,000 | 50,000 | 10,000 | 40,000 |
| 100,000 | 20% | 100,000 | 100,000 | 80,000 | 20,000 |
| 100,000 | 50% | 100,000 | 100,000 | 50,000 | 50,000 |
| 100,000 | 80% | 100,000 | 100,000 | 20,000 | 80,000 |

Conventional PF and PT at the same `B` are shared across the three values of `r`; their results do not depend on `r`. There are no ordinary MCS or IS-only compared estimators. Analytical densities and independent MCS KDEs serve as references only.

Every distinct interacting PT population is integrated separately. The required PT counts are 6,000, 10,000, 15,000, 20,000, 24,000, 25,000, 30,000, 40,000, 50,000, 80,000, and 100,000. A prefix of an evolved larger interacting population is never substituted for a smaller population. An identical model, method, count, and seed task may be reused across allocations. Conventional PF and PT use the same primary initial-sample seed, with separate dynamics for every required count.

For each model, case, and repeat, one **80,000-path independent controlled SDE pool** supplies the auxiliary prefixes. Each SIPF allocation uses only its first `rB` trajectories. Likelihood normalization, weighted KDE covariance, and bandwidth fitting are performed separately within that prefix. Larger-pool particles and weights do not enter that allocation's density reconstruction. The step-major random-number generator means a shared-pool prefix need not equal a fresh smaller-count call using the same seed; the protocol explicitly uses shared-pool coupling.

The budget is the number of samples used by an estimator. Metadata separately records the actual shared auxiliary pool size of 80,000. Equal sample budgets do not imply equal runtime or equal memory. Observed physical propagation time and observed full-pool auxiliary propagation time are recorded separately. The shared pool's runtime is never prorated into an isolated SIPF runtime, and this study makes no equal-runtime or isolated-SIPF speed claim.

## Models, settings, and references

`models.py::benchmark_cases()` defines all physical parameters, initial distributions, domains, grids, score settings, and fusion thresholds. Its historical `Npf`, `Nis`, and `Ntotal` fields are retained for reference-file compatibility and are ignored by the equal-budget runner. The explicit task count `N` and the reporting columns `Npf`/`Nis` determine the actual study allocations in the table above. `study_config.json` supplies the original integration and control settings. Both PF and auxiliary SDE propagation use a time step of 0.01; the control parameters are `kappa=1.2` and `v_s=0.25`. The equal-budget runner uses a base seed of `202612080`. For model index `m`, case `c`, and repeat `q=0,1,2`, its primary seed is `202612080 + 10000*m + 100*c + q`; the independent auxiliary seed adds 2,000,000.

| Model | Cases | Terminal time | Reference |
|---|---:|---:|---|
| One-dimensional OU | 12 | 10 | Analytical Gaussian transition density |
| Two-dimensional OU | 12 | 8 | Analytical Gaussian transition density |
| Rayleigh | 12 | 3 | KDE from 1,000,000 independent MCS trajectories per case |
| Bouc–Wen | 12 | 2 | KDE from 1,000,000 independent MCS trajectories per case |

The 24 nonlinear references use an SDE step of 0.0025 and independent reference streams. A full-sample covariance and bandwidth are fitted to each million-path ensemble. Eight reference blocks use that common fit to estimate sampling uncertainty. The tail mask retains reference densities between `1e-4` and `1e-2` of their peak whose estimated relative standard error is at most 0.25. The PDF and log-PDF metric definitions remain those of `analysis_tools.py::metrics`; log-PDF error is evaluated where the reference is at least `1e-6` of its peak, with a `1e-12` peak-relative logarithm floor.

Prepared fields in `../input/reference_fields/` can be used directly. Each nonlinear `<model>_caseNN.npz` contains `reference`, `tail_mask`, `relative_se`, `axis0`, further coordinate axes, and JSON `meta`. Analysis checks its grid, physical model, and million-path count. OU references are evaluated analytically during reporting and require no reference files.

If the supplied raw reference archive is used, extract it and prepare the fixed terminal fields:

```bash
python -m zipfile -e ../input/SIPF_Nonlinear_References.zip ../input/extracted
python prepare_reference_fields.py --raw ../input/extracted/results/references --out ../input/reference_fields --jobs 4
```

The preparer validates the raw count, time step, uncontrolled dynamics, physical parameters, and terminal time; its output records the raw file hash and original metadata. It does not generate a new MCS reference during each allocation test.

To regenerate the raw references from scratch instead, use the original reference routine, then prepare their fields. This is an optional, substantially more expensive step:

```bash
python - <<'PY'
import json
from pathlib import Path
from models import benchmark_cases
from run_study import reference_for_case

config = json.loads(Path('study_config.json').read_text())
assert config['reference_count'] == 1_000_000
assert config['reference_dt'] == 0.0025
raw_root = Path('../input/regenerated')
for model in benchmark_cases():
    if model['id'] in ('rayleigh', 'bouc_wen'):
        reference_for_case(model, raw_root, config)
PY
python prepare_reference_fields.py --raw ../input/regenerated/references --out ../input/reference_fields_regenerated --jobs 4
```

Use `../input/reference_fields_regenerated` as `--references` in the analysis command when selecting that regenerated set.

## Run the study

First inspect the declared allocation plan:

```bash
python equal_budget_study.py plan --out ../results
```

Then propagate and report:

```bash
python equal_budget_study.py propagate --out ../results --jobs 8
python equal_budget_study.py analyze --out ../results --references ../input/reference_fields --jobs 4
```

Analysis automatically summarizes the complete data. Summary can also be regenerated separately from the existing case metrics:

```bash
python equal_budget_study.py summarize --out ../results
```

The default executor is the original `solver.py`. `solver_fast.py` is an optional executor that reuses common separable Gaussian convolution passes while retaining the same full score construction at each RK4 stage. Before using it in a new environment, run the equivalence check:

```bash
python optimization_check.py --particles 100000 --repeats 3 --duration 0.1 --output ../optimization_check.json
```

The report compares score values, short particle trajectories, weights, and numerical metadata with the original solver. After a passing check, propagation can use `--solver-module solver_fast`. Each particle cache records its executor module and implementation hash while retaining the original physics source hash. The production study used this validated executor; the original numerical algorithm remains unchanged.

To reproduce that production execution, use the validated executor consistently in each stage:

```bash
python equal_budget_study.py propagate --out ../results --jobs 8 --solver-module solver_fast
python equal_budget_study.py analyze --out ../results --references ../input/reference_fields --jobs 4 --solver-module solver_fast
python equal_budget_study.py summarize --out ../results --solver-module solver_fast
```

Every stage writes `protocol.json` from its invocation. Carry the same executor flag through reporting and summarization to retain an accurate protocol; each particle checkpoint independently retains its actual executor metadata.

The runner accepts reduced `--models`, `--cases`, `--repeats`, `--budgets`, and `--fractions` for diagnostic runs. Use a separate output directory for every diagnostic scope: `protocol.json` describes the current invocation. A partial diagnostic study is explicitly ineligible to produce the final production selection.

## Predeclared selection and aggregation

For each method, allocation, model `m`, parameter case `c`, and metric `j`, first average the three run-level errors:

\[
\overline E_{m,c,j}(B,r)
=\frac{1}{3}\sum_{q=0}^{2} E^{(q)}_{m,c,j}(B,r).
\]

The selected allocation minimizes the SIPF objective

\[
J(B,r)=\exp\!\left[
\frac{1}{96}\sum_{m=1}^{4}\sum_{c=0}^{11}
\sum_{j\in\{p,\log p\}}
\log\overline E^{\mathrm{SIPF}}_{m,c,j}(B,r)
\right].
\]

This is one global choice among the nine declared `(B,r)` pairs, with equal weight for every model, parameter case, and error metric. Both metrics must be finite and strictly positive. All cases and all repeats must be present; failed or incomplete configurations are not silently dropped. Exact score ties are resolved by smaller `B`, then smaller `r`. Conventional PF and PT provide comparisons at the selected budget and do not enter the SIPF allocation objective.

Each box summarizes 12 parameter-case means, with each mean obtained from three repeats; only outliers are drawn as circles. The selected global allocation is used for all four examples and both metrics; the figure does not choose different allocations for individual panels.

After full completion, generate the single selected comparison figure:

```bash
python plot_equal_budget.py --metrics ../results/metrics.csv --selection ../results/selection.json --out ../figures
```

This writes `fig_equal_budget_best.pdf`, `.svg`, and `.png`, its caption, a figure manifest, and the selected case-mean data. Performance conclusions must be taken from the completed selection and metric files; a partial run supplies no final winning allocation.

## Expected outputs and completeness

The full propagation plan has **2,160 tasks**:

| Checkpoint type | Counts per model–case–repeat | Total tasks |
|---|---:|---:|
| Conventional PF | 3 | 432 |
| PT | 11 | 1,584 |
| Independent controlled auxiliary pool | 1 | 144 |
| Total | 15 | 2,160 |

The reporting outputs have a different accounting because a physical or auxiliary checkpoint can serve several allocations:

| Output | Expected rows | Meaning |
|---|---:|---|
| `metrics.csv` | 2,160 | 864 PF/PT run rows plus 1,296 SIPF run rows |
| `case_means.csv` | 720 | 288 PF/PT case means plus 432 SIPF case means |
| `allocation_summary.csv` | 9 | Globally ranked SIPF budget–fraction configurations |
| `selected_metrics.csv` | 432 | Three methods × 48 cases × three repeats at the selected allocation |
| `selected_case_means.csv` | 144 | Three methods × 48 case means at the selected allocation |

Baseline PF/PT rows have `is_fraction=0`, `Npf=B`, and `Nis=0`; they are stored once per budget. SIPF rows record their tested fraction, component counts, total budget, and actual shared auxiliary pool size. Every estimator row satisfies `Npf + Nis = Ntotal = propagated_count = budget`.

`summary.json` contains all nine allocation summaries and per-model comparisons. `selection.json` records the predeclared rule, ranked configurations, and `best_configuration`. The latter is populated only for the complete production scope of four models × 12 cases × three repeats × nine allocations. Selected CSV files are written only after that condition is met. Representative terminal densities for case 00, repeat 0, are stored for each allocation under `representatives/`; their names encode `B` and `r`.

## Checkpoints, provenance, and resume

Particle checkpoints are atomic compressed NPZ files under `particles/<model>_caseNN/rQQ/`. Their JSON metadata includes the full task request, sample count, seed, time step, terminal time, core source hash, executor implementation hash, solver metadata, and SHA-256 hashes of the numerical payload. Integration uses float64; stored terminal positions use float32 and auxiliary log-likelihoods retain float64, matching the original study's storage convention. Existing caches are accepted only after request, shape, finiteness, and payload-hash checks.

Repeating the same propagation command resumes from valid checkpoints. `propagation_progress.json` records completed and failed task counts; JSON progress lines identify each task. `propagation_failures.json` contains failed task requests and tracebacks. Successful checkpoints remain reusable after a failure. Reporting has corresponding `analysis_progress.json` and `analysis_failures.json` files and writes an atomic `case_metrics/<model>_caseNN_rQQ.json` for each case–repeat pair. An exception prevents final selection.

Keep one immutable set of numerical checkpoints for each completed analysis. If a checkpoint is intentionally replaced after reporting, remove its corresponding case–repeat metrics JSON before reanalysis so that its fields are recomputed. Changes to physical source, configuration, or reporting code require compatible fresh analysis; retain the previous protocol and results for provenance.

## Data packages

The main results archive contains the complete numerical tables, reference fields, selected figure, interpretation, and provenance. Large particle checkpoints are supplied separately as four model archives, each containing 540 checkpoints under `results/particles/`. Extract all archives into the same parent directory to reconstruct the study layout. The main archive includes a `PARTICLE_DOWNLOADS.json` index for the user's saved data packages; these private download links are not part of the public code repository. The recorded protocol and scripts also regenerate every checkpoint from scratch.

`package_equal_budget.py --root .. --out <path>` creates the compact results archive. Add `--particles ou1d`, `ou2d`, `rayleigh`, or `bouc_wen` to package one model's particle data. `--particles all` creates a local full archive that may exceed file-transfer size limits. The optional `watch_equal_budget_analysis.py` reports completed case–repeat sets while propagation runs. `finish_equal_budget_analysis.py` waits for all 2,160 propagation tasks, then completes and validates reporting with four workers; the live watcher remains the sole global-summary writer.

## Completed allocation scan

All 2,160 propagation checkpoints and 144 reporting units completed with zero failures. The numerical tables contain 2,160 unique run-level records and 720 case means. The selected configuration is **B=100,000, r=50%**, with 50,000 PT physical particles and 50,000 controlled IS paths; PF and PT baselines each use 100,000 particles. The same configuration is used for every panel.

| Total samples | IS 20%: J | IS 50%: J | IS 80%: J |
|---:|---:|---:|---:|
| 30,000 | 0.112619 | 0.111373 | 0.122034 |
| 50,000 | 0.101018 | 0.099629 | 0.108077 |
| 100,000 | 0.089744 | **0.086228** | 0.091462 |

At each budget, increasing the IS allocation reduces the geometric-mean log-PDF error while increasing the geometric-mean PDF error. At B=100,000, changing r from 50% to 80% reduces log-PDF error by 8.1%, increases PDF error by 22.4%, and increases J by 6.1%. Thus 50% is the best compromise under the predeclared objective on this tested grid.

At the selected allocation, SIPF lowers log-PDF error against both baselines in all 48 parameter cases. Ordinary PDF accuracy has a trade-off: conventional PF remains best for the OU problems; Rayleigh improves both metrics against both baselines in all twelve cases; Bouc–Wen improves PDF error against conventional PF in nine cases but has higher PDF error than PT in every case. These are accuracy observations at equal used-sample budgets, not runtime or universal-optimality claims.

Executed numerical tables and source/environment hashes are in `results/`. Large particle checkpoints and prepared nonlinear reference fields are distributed separately and can also be regenerated with the recorded protocol. The four particle packages each contain 540 checkpoints. No private download URLs are committed here.

To redraw the committed complete tables from this directory without rerunning propagation:

```bash
python plot_equal_budget.py --metrics results/metrics.csv --selection results/selection.json --out figures
```
