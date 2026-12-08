# Executed numerical results

Completed 48 physical cases with three repeats each. All 144 paired experiment units completed; there are 720 terminal estimator records and 120 additional baseline transient records.

Errors are evaluated before averaging repeats. The tables below show medians of 12 case means per model. Settings and complete parameter arrays are in the versioned source.

| Model | Method | Global PDF L2 | Tail PDF L2 | Tail log RMSE | JS |
|---|---|---:|---:|---:|---:|
| 1D OU | Conventional PF | 0.000477882 | 0.0256073 | 1.18862 | 1.43281e-05 |
| 1D OU | Peak-tail PF | 0.00252399 | 0.0353557 | 0.924701 | 1.39401e-05 |
| 1D OU | SIPF | 0.00254879 | 0.045312 | 0.181146 | 5.15853e-06 |
| 1D OU | MCS | 0.0132043 | 0.145036 | 0.567637 | 6.02617e-05 |
| 1D OU | IS-only | 0.0149256 | 0.0886459 | 0.190628 | 4.77806e-05 |
| 2D OU | Conventional PF | 0.00140475 | 0.0550079 | 2.2171 | 0.000136232 |
| 2D OU | Peak-tail PF | 0.00463961 | 0.0574349 | 1.53782 | 0.000107523 |
| 2D OU | SIPF | 0.00540983 | 0.115289 | 0.294247 | 5.22167e-05 |
| 2D OU | MCS | 0.0372832 | 0.321937 | 0.931991 | 0.000528117 |
| 2D OU | IS-only | 0.0412287 | 0.237157 | 0.349759 | 0.000409916 |
| Rayleigh | Conventional PF | 0.0139633 | 0.201555 | 0.510828 | 0.000150661 |
| Rayleigh | Peak-tail PF | 0.011875 | 0.295802 | 1.02509 | 0.000224059 |
| Rayleigh | SIPF | 0.0115811 | 0.204347 | 0.284763 | 9.38621e-05 |
| Rayleigh | MCS | 0.0280825 | 0.373377 | 0.467484 | 0.000362713 |
| Rayleigh | IS-only | 0.0375281 | 0.407503 | 0.428623 | 0.000404259 |
| Bouc-Wen | Conventional PF | 0.0311269 | 0.319144 | 0.825591 | 0.00137338 |
| Bouc-Wen | Peak-tail PF | 0.0287434 | 0.35248 | 0.992991 | 0.00151019 |
| Bouc-Wen | SIPF | 0.028442 | 0.253638 | 0.387803 | 0.000810965 |
| Bouc-Wen | MCS | 0.0516018 | 0.405687 | 0.523494 | 0.00158884 |
| Bouc-Wen | IS-only | 0.059388 | 0.349952 | 0.439298 | 0.00134625 |

## Median paired changes

Positive percentages below denote SIPF reductions. These are medians of per-case paired changes, not percentages between two marginal medians.

| Model | Tail log reduction vs PF (%) | Tail log reduction vs matched MCS (%) | Global PDF wins vs PF | Global PDF wins vs MCS |
|---|---:|---:|---:|---:|
| 1D OU | 84.716 | 73.828 | 0/12 | 12/12 |
| 2D OU | 86.712 | 67.633 | 0/12 | 12/12 |
| Rayleigh | 41.983 | 37.443 | 12/12 | 12/12 |
| Bouc-Wen | 52.413 | 25.448 | 12/12 | 12/12 |

## Interpretation

- SIPF improves resolved-tail log error and JS over Conventional PF in all 48 case means.
- Global PDF error is larger than Conventional PF in both OU families; ordinary tail-PDF error is also not uniformly improved.
- At the matched propagated count, SIPF improves all five reported accuracy metrics over MCS in all 48 case means.
- IS-only has lower tail-log error in eight of the twelve 1D OU cases. SIPF retains lower global PDF error there.
- Reporting-time fusion does not improve the preceding PF score or physical trajectories.
- Nonlinear reference block errors measure sampling variability at the fitted bandwidth, not total reference bias.
- No isolated wall-clock speedup or high-dimensional convergence claim is established by this campaign.

Validation JSON files and complete metric records accompany these tables.
