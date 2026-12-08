"""Audit an executed production campaign and export its small release tables."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from models import MODEL_ORDER,METHODS

ROOT=Path(__file__).resolve().parent
LABELS={'ou1d':'1D OU','ou2d':'2D OU','rayleigh':'Rayleigh','bouc_wen':'Bouc-Wen'}
MLABELS={'conventional':'Conventional PF','peak_tail':'Peak-tail PF','sipf':'SIPF','mcs':'MCS','is_only':'IS-only'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'results_summary')
    p.add_argument('--source-commit',required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((a.results/'summary.json').read_text())
    manifest=json.loads((a.results/'run_manifest.json').read_text())
    data=pd.read_csv(a.results/'metrics.csv')
    terminal=data[np.isclose(data['time'],data['T'])]
    keys=['model','case','repeat','method','time']
    assert len(data)==840 and len(terminal)==720
    assert not data.duplicated(keys).any()
    assert np.isfinite(data[['E_p','E_tail','E_logp','E_tail_logp','JS','mass']].to_numpy()).all()
    assert json.loads((a.results/'failures.json').read_text())==[]
    for model in MODEL_ORDER:
        for case in range(12):
            part=terminal[(terminal.model==model)&(terminal['case']==case)]
            assert len(part)==15
            for repeat in range(3):
                group=part[part.repeat==repeat].set_index('method')
                assert set(group.index)==set(METHODS)
                assert len(set(group.loc[['sipf','mcs','is_only'],'propagated_count']))==1
    existing_core=hashlib.sha256((ROOT/'models.py').read_bytes()+(ROOT/'solver.py').read_bytes()).hexdigest()
    assert existing_core==manifest['core_hash']
    diagnostics=[]
    for path in sorted((a.results/'diagnostics').glob('*.json')):
        diagnostics.extend(json.loads(path.read_text()))
    (a.out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    copied=['metrics.csv','case_means.csv','summary.json','parameter_cases.json','run_manifest.json',
        'precompute_manifest.json','validation_quick.json','validation_nonlinear.json',
        'reference_checks.json','mesh_checks.json','density_mesh_check.json','production_mesh_check.json']
    for name in copied:
        source=a.results/name
        assert source.exists(),name
        shutil.copyfile(source,a.out/name)
    source_files=[path for path in ROOT.iterdir() if path.suffix in ('.py','.json') or path.name in ('requirements.txt','README.md','.gitignore')]
    data_files=sorted((a.results/'references').glob('*.npz'))+sorted((a.results/'runs').glob('*.npz'))
    assert len(list((a.results/'references').glob('*.npz')))==24
    assert len(list((a.results/'runs').glob('*.npz')))==144
    release=dict(version='2026-12-08-two-branch-SIPF',source_commit=a.source_commit,
        source_sha256={x.name:sha(x) for x in source_files},core_hash=existing_core,
        metrics_records=len(data),terminal_records=len(terminal),physical_cases=48,repeats_per_case=3,
        compared_methods=list(METHODS),reference_ensembles=24,paired_run_files=144,
        primary_workers=manifest['worker_processes'],auxiliary_case_workers=2,
        source_settings_fixed_before_production=True,failed_cases=0,
        particle_cache_sha256={str(x.relative_to(a.results)):sha(x) for x in data_files},
        report_inputs_sha256={name:sha(a.results/name) for name in copied},
        note='Source commit pins the numerical implementation; later release commits add diagnostic helpers and result tables. Timings are concurrent and cache reuse is not propagation speed.')
    (a.out/'release_manifest.json').write_text(json.dumps(release,indent=2)+'\n')
    lines=['# Executed numerical results','',
        'Completed 48 physical cases with three repeats each. All 144 paired experiment units completed; '
        'there are 720 terminal estimator records and 120 additional baseline transient records.','',
        'Errors are evaluated before averaging repeats. The tables below show medians of 12 case means per model. '
        'Settings and complete parameter arrays are in the versioned source.','',
        '| Model | Method | Global PDF L2 | Tail PDF L2 | Tail log RMSE | JS |',
        '|---|---|---:|---:|---:|---:|']
    for model in MODEL_ORDER:
        for method in METHODS:
            v=summary['models'][model]['medians'][method]
            lines.append('| '+ ' | '.join([LABELS[model],MLABELS[method]]+
                [f'{v[k]:.6g}' for k in ('E_p','E_tail','E_tail_logp','JS')])+' |')
    lines += ['', '## Median paired changes','',
        'Positive percentages below denote SIPF reductions. These are medians of per-case paired changes, '
        'not percentages between two marginal medians.','',
        '| Model | Tail log reduction vs PF (%) | Tail log reduction vs matched MCS (%) | Global PDF wins vs PF | Global PDF wins vs MCS |',
        '|---|---:|---:|---:|---:|']
    for model in MODEL_ORDER:
        q=summary['models'][model]['paired']
        lines.append(f"| {LABELS[model]} | {q['E_tail_logp']['conventional']['median_reduction_percent']:.3f} | "
            f"{q['E_tail_logp']['mcs']['median_reduction_percent']:.3f} | {q['E_p']['conventional']['improved_cases']}/12 | {q['E_p']['mcs']['improved_cases']}/12 |")
    lines += ['', '## Interpretation','',
        '- SIPF improves resolved-tail log error and JS over Conventional PF in all 48 case means.',
        '- Global PDF error is larger than Conventional PF in both OU families; ordinary tail-PDF error is also not uniformly improved.',
        '- At the matched propagated count, SIPF improves all five reported accuracy metrics over MCS in all 48 case means.',
        '- IS-only has lower tail-log error in eight of the twelve 1D OU cases. SIPF retains lower global PDF error there.',
        '- Reporting-time fusion does not improve the preceding PF score or physical trajectories.',
        '- Nonlinear reference block errors measure sampling variability at the fitted bandwidth, not total reference bias.',
        '- No isolated wall-clock speedup or high-dimensional convergence claim is established by this campaign.',
        '', 'Validation JSON files and complete metric records accompany these tables.']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Exported audited release: 48 cases, 144 experiment units, 840 metric records, zero failed cases.')

if __name__=='__main__':main()
