# Fixed-physical-count SIPF: source and reproduction

This study measures the added IS reconstruction while retaining the exact PT
physical core. PF and PT each use N=100,000 physical particles. SIPF adds
M=25,000, 100,000 or 400,000 independent controlled paths, giving true fractions
r=M/(N+M)=20%, 50% or 80%. Four baseline systems, three repeats and five
configurations give 60 observations.

Read [IMPLEMENTATION.md](IMPLEMENTATION.md) for the detailed numerical
settings moved out of the manuscript: separate transport/reporting KDEs,
internal meshes and interpolation, evaluation resolutions, controls,
likelihoods, calibration, finite-domain normalization and measured costs.

## GitHub source and manuscript companion

The GitHub directory contains numerical source, implementation notes,
requirements and three aggregate result tables. Detailed run records, archived
protocol/provenance files and binary payloads remain in the manuscript ZIP.
Those payloads include all 60 terminal density arrays, four reference fields
and three OU1D repeat-0 terminal checkpoints used for the direct-KDE diagnostic. Other large particle
checkpoints can be regenerated. Historical source comments retain their
original context to preserve the source hashes recorded by the experiment.

The original 48-case equal-total-budget study is separate and remains at its
[pinned source version](https://github.com/Fang19890516/score-based/tree/171b12bdc68bd4b5140ec0bfe8919cd39491c676/equal_budget_revision).
Its counts, allocation selection and results must not be interpreted as the
fixed-physical-count experiment.

## Fresh reproduction

Run from this directory using Python 3.12:

```sh
python -m pip install -r requirements.txt
python code/reference_data.py --models ou1d ou2d rayleigh bouc_wen --cases 0
```

The first two references are analytical. Nonlinear references each use one
million independently simulated trajectories. Existing compatible reference
files are checked and reused. Select fresh output and cache paths for a new
simulation/timing campaign:

```sh
STUDY_ROOT="$(pwd -P)"
python code/run_fixed_physical.py --jobs 4 --cores 0,1,2,3 --source-dt 0.01 \
  --output "$STUDY_ROOT/results_reproduced" \
  --cache-root "$STUDY_ROOT/data/method_cache_reproduced"
```

Adjust the worker count and CPU list together if the listed CPUs are not
available. Compatible resumed checkpoints retain their original component
times; checkpoint reads are not new timing measurements.

## Redraw archived outputs

With the manuscript companion's binary payloads present:

```sh
python code/plot_fixed_physical.py
```

The plot validator reads `results/` and checks all density hashes, shared
physical-core identities and full cost sums. GitHub's text-only tables cannot
satisfy these binary checks by themselves. For a fresh GitHub-only campaign,
retain its generated output separately and follow the implementation notes
when assembling a corresponding plotting layout. The full independent
KDE/fusion audit needs all terminal particle checkpoints; regenerate them
before rerunning that audit.

In the manuscript companion, thin archived ensemble metadata is in
`provenance/source_records` instead of
in incomplete resumable cache folders. The plotting validator supports that
location. The historical `provenance/README_full_experiment.md` describes the
complete experiment; its full-payload inventory is not the GitHub inventory.
