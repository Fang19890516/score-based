"""Terminal-only reporting and predeclared global allocation selection.

This module consumes separately integrated interacting particle ensembles.
Independent auxiliary prefixes are reweighted and fitted within each prefix.
The reference is never included as a compared estimator.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from models import MODEL_ORDER, benchmark_cases
from analysis_tools import density, exact_density, fuse, make_grid, metrics, normalized_weights
from equal_budget_study import (DEFAULT_BUDGETS, DEFAULT_FRACTIONS, METRICS,
    auxiliary_count, cache_path, digest, json_default, pf_counts, read_cache,
    save_npz, source_hash, task_request, write_json)

ERRORS=('E_p','E_logp','E_tail','E_tail_logp','JS','L1')


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analysis_request(model, repeat, config, reference_signature):
    """Reporting provenance; an equivalent executor does not alter the request."""
    return dict(model=model, repeat=int(repeat), core_hash=config['core_hash'],
        reporting_hash=source_hash(('analysis_tools.py','equal_budget_analysis.py')),
        budgets=config['budgets'], is_fractions=config['is_fractions'],
        seed_base=config['seed_base'], pf_dt=config['pf_dt'], sde_dt=config['sde_dt'],
        proposal=config['proposal'], reference=reference_signature)


def _reference(model, references, grid):
    if model['id'] in ('ou1d','ou2d'):
        ref=exact_density(model,grid,model['T'])
        peak=ref.max();tail=(ref>=1e-4*peak)&(ref<=1e-2*peak)
        return ref,tail,dict(kind='analytical',terminal_time=model['T'])
    path=Path(references)/f"{model['name']}.npz"
    with np.load(path,allow_pickle=False) as z:
        ref=z['reference'].copy();tail=z['tail_mask'].astype(bool)
        meta=json.loads(str(z['meta'])) if 'meta' in z else {}
        for j,axis in enumerate(grid.centers):
            key=f'axis{j}'
            if key not in z or not np.array_equal(z[key],axis):
                raise ValueError(f'Reference grid mismatch: {path}, {key}')
    if ref.shape!=grid.shape or tail.shape!=grid.shape:
        raise ValueError(f'Reference shape mismatch: {path}')
    if not np.isfinite(ref).all() or np.any(ref<0) or ref.max()<=0:
        raise ValueError(f'Invalid reference density: {path}')
    if int(meta.get('reference_N',0))!=1_000_000:
        raise ValueError(f'Nonlinear reference must contain one million independent trajectories: {path}')
    physical=meta.get('physical_model')
    if physical is not None and digest(physical)!=digest(model):
        raise ValueError(f'Reference physical model mismatch: {path}')
    return ref,tail,dict(kind='independent_1000000_MCS_KDE',file=str(path.resolve()),
        sha256=_file_hash(path),metadata=meta)


def _read_particles(model,repeat,method,N,config,out):
    return read_cache(cache_path(out,model,repeat,method,N),
        task_request(model,repeat,method,N,config))


def _runtime(meta):
    return float(meta['metadata'].get('runtime_seconds',0.0))


def _checked_metrics(field,ref,grid,tail):
    result=metrics(field,ref,grid,tail)
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError('Nonfinite reporting metric; this configuration is ineligible until repaired')
    if result['E_p']<=0 or result['E_logp']<=0:
        raise ValueError('Selection requires strictly positive finite error metrics')
    return result


def analysis_task(task):
    model,repeat,config,out=(task[k] for k in ('model','repeat','config','out'))
    out=Path(out);grid=make_grid(model)
    ref,tail,reference_signature=_reference(model,task['references'],grid)
    request=analysis_request(model,repeat,config,reference_signature)
    path=out/'case_metrics'/f"{model['name']}_r{repeat:02d}.json"
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('request_hash')==digest(request):
            # Verify every underlying numerical checkpoint before trusting a resume.
            for method,counts in (('conventional',config['budgets']),('peak_tail',pf_counts(config)),
                                  ('auxiliary',[auxiliary_count(config)])):
                for N in counts:_read_particles(model,repeat,method,N,config,out)
            return dict(status='cached',model=model['name'],repeat=repeat,rows=len(old['rows']))
    started=time.perf_counter();fields={};meta_by_field={};report_seconds={}
    for method,counts in (('conventional',config['budgets']),('peak_tail',pf_counts(config))):
        for N in counts:
            points,_,meta=_read_particles(model,repeat,method,N,config,out)
            stamp=time.perf_counter();field=density(points,None,grid)
            fields[(method,N)]=field;meta_by_field[(method,N)]=meta
            report_seconds[(method,N)]=time.perf_counter()-stamp
    poolN=auxiliary_count(config)
    points,ell,auxmeta=_read_particles(model,repeat,'auxiliary',poolN,config,out)
    tails={};tail_diagnostics={};tail_seconds={}
    for N in sorted({int(round(b*r)) for b in config['budgets'] for r in config['is_fractions']}):
        stamp=time.perf_counter();weights=normalized_weights(ell[:N])
        # Both likelihood normalization and KDE covariance/bandwidth use this prefix only.
        tails[N]=density(points[:N],weights,grid)
        tail_seconds[N]=time.perf_counter()-stamp
        tail_diagnostics[N]=dict(ESS=float(1/np.sum(weights**2)),ESS_ratio=float(1/(N*np.sum(weights**2))),
            mean_likelihood=float(np.exp(logsumexp(ell[:N])-np.log(N))),
            min_log_likelihood=float(ell[:N].min()),max_log_likelihood=float(ell[:N].max()))
    rows=[];fusion_diagnostics=[]

    def record(method,B,r,Npf,Nis,field,**extra):
        row=dict(model=model['id'],case=int(model['case']),repeat=int(repeat),method=method,
            budget=int(B),Npf=int(Npf),Nis=int(Nis),Ntotal=int(B),propagated_count=int(B),
            is_fraction=float(r),time=float(model['T']),
            actual_shared_auxiliary_pool_count=poolN if method=='sipf' else 0,
            reference_kind=reference_signature['kind'],core_hash=config['core_hash'],**extra)
        row.update(_checked_metrics(field,ref,grid,tail));rows.append(row)

    for B in config['budgets']:
        for method in ('conventional','peak_tail'):
            key=(method,B)
            record(method,B,0.0,B,0,fields[key],pf_runtime_seconds=_runtime(meta_by_field[key]),
                shared_auxiliary_pool_runtime_seconds=0.0,reporting_seconds=report_seconds[key],
                runtime_scope='observed physical propagation task')
        for r in config['is_fractions']:
            Nis=int(round(B*r));Npf=B-Nis;key=('peak_tail',Npf)
            stamp=time.perf_counter();field,diag=fuse(fields[key],tails[Nis],grid,model['fusion_thresholds'])
            fusion_seconds=time.perf_counter()-stamp
            record('sipf',B,r,Npf,Nis,field,pf_runtime_seconds=_runtime(meta_by_field[key]),
                shared_auxiliary_pool_runtime_seconds=_runtime(auxmeta),
                reporting_seconds=report_seconds[key]+tail_seconds[Nis]+fusion_seconds,
                runtime_scope='separate observed physical task and shared full auxiliary pool; no prorated total',
                **tail_diagnostics[Nis],**{f'fusion_{k}':v for k,v in diag.items()})
            fusion_diagnostics.append(dict(budget=B,is_fraction=r,**diag,**tail_diagnostics[Nis]))
            if model['case']==0 and repeat==0:
                representative_model=dict(model,Npf=Npf,Nis=Nis,Ntotal=B)
                arrays=dict(times=np.asarray([model['T']]),reference=ref[None],tail_mask=tail[None],
                    conventional=fields[('conventional',B)][None],peak_tail=fields[('peak_tail',B)][None],
                    sipf=field[None],model_json=np.asarray(json.dumps(representative_model,default=json_default)),
                    allocation_json=np.asarray(json.dumps(dict(budget=B,is_fraction=r,Npf=Npf,Nis=Nis))))
                arrays.update({f'axis{j}':axis for j,axis in enumerate(grid.centers)})
                save_npz(out/'representatives'/f"{model['id']}_B{B:06d}_r{int(round(100*r)):02d}.npz",**arrays)
    expected=len(config['budgets'])*(2+len(config['is_fractions']))
    if len(rows)!=expected:raise ValueError('Incomplete reporting task')
    write_json(path,dict(request_hash=digest(request),request=request,rows=rows,
        fusion_diagnostics=fusion_diagnostics,analysis_seconds=time.perf_counter()-started))
    return dict(status='computed',model=model['name'],repeat=repeat,rows=len(rows),
        wall_seconds=time.perf_counter()-started)


def _write_csv(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');frame.to_csv(tmp,index=False);tmp.replace(path)


def _gm(values):
    values=np.asarray(values,float)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Geometric mean needs positive finite errors')
    return float(np.exp(np.log(values).mean()))


def summarize(models,out,config):
    """Require all declared runs, then rank one global allocation over every case."""
    out=Path(out);rows=[];expected_per_run=len(config['budgets'])*(2+len(config['is_fractions']))
    for model in models:
        for repeat in range(config['repeats']):
            path=out/'case_metrics'/f"{model['name']}_r{repeat:02d}.json"
            item=json.loads(path.read_text())
            request=item['request']
            if request['core_hash']!=config['core_hash'] or request['reporting_hash']!=source_hash(('analysis_tools.py','equal_budget_analysis.py')):
                raise ValueError(f'Stale analysis: {path}')
            for key in ('budgets','is_fractions','seed_base','pf_dt','sde_dt','proposal'):
                if digest(request[key])!=digest(config[key]):raise ValueError(f'Mismatched {key}: {path}')
            if len(item['rows'])!=expected_per_run:raise ValueError(f'Incomplete analysis: {path}')
            rows.extend(item['rows'])
    data=pd.DataFrame(rows)
    keys=['model','case','repeat','method','budget','is_fraction']
    if data.duplicated(keys).any():raise ValueError('Duplicate run-level rows')
    if len(data)!=len(models)*config['repeats']*expected_per_run:raise ValueError('Missing run-level rows')
    if not np.isfinite(data[list(ERRORS)].to_numpy()).all():raise ValueError('A nonfinite error makes the sweep ineligible')
    if not (data['Npf']+data['Nis']==data['budget']).all():raise ValueError('Unequal used sample budget')
    if not (data['propagated_count']==data['budget']).all():raise ValueError('Invalid sample accounting')
    _write_csv(out/'metrics.csv',data)
    group=['model','case','method','budget','is_fraction','Npf','Nis','Ntotal','propagated_count']
    aggregates={name:'mean' for name in list(ERRORS)+['mass','reference_mass','tail_cells','active_cells']}
    means=data.groupby(group,sort=True,as_index=False).agg(**{name:(name,op) for name,op in aggregates.items()},
        repeat_count=('repeat','nunique'))
    if not (means['repeat_count']==config['repeats']).all():raise ValueError('Incomplete repeated case')
    _write_csv(out/'case_means.csv',means)
    configurations=[];details=[]
    for B in config['budgets']:
        for r in config['is_fractions']:
            selected=means[(means.budget==B)&((means.method!='sipf')|np.isclose(means.is_fraction,r))]
            sipf=selected[selected.method=='sipf']
            if len(sipf)!=len(models) or len(selected)!=3*len(models):raise ValueError('An incomplete allocation cannot be ranked')
            score=_gm(sipf[['E_p','E_logp']].to_numpy().ravel())
            configuration=dict(budget=int(B),is_fraction=float(r),Npf=int(B-round(B*r)),Nis=int(round(B*r)),
                score=score,geomean_E_p=_gm(sipf.E_p),geomean_E_logp=_gm(sipf.E_logp),cases=len(sipf))
            configurations.append(configuration)
            method_details=[]
            for model_id in [key for key in MODEL_ORDER if key in set(selected.model)]:
                panel=selected[selected.model==model_id]
                model_detail=dict(model=model_id,methods={})
                for method in ('conventional','peak_tail','sipf'):
                    part=panel[panel.method==method]
                    model_detail['methods'][method]={error:dict(median=float(part[error].median()),
                        geomean=_gm(part[error]),minimum=float(part[error].min()),maximum=float(part[error].max()))
                        for error in ('E_p','E_logp')}
                model_detail['paired_comparisons']={}
                for baseline in ('conventional','peak_tail'):
                    pair=panel[panel.method=='sipf'].merge(panel[panel.method==baseline],on=['model','case'],suffixes=('_sipf','_baseline'))
                    model_detail['paired_comparisons'][baseline]={error:dict(
                        median_reduction_percent=float(100*np.median(1-pair[error+'_sipf']/pair[error+'_baseline'])),
                        wins=int(np.sum(pair[error+'_sipf']<pair[error+'_baseline'])),cases=len(pair)) for error in ('E_p','E_logp')}
                method_details.append(model_detail)
            details.append(dict(**configuration,model_results=method_details))
    configurations.sort(key=lambda x:(x['score'],x['budget'],x['is_fraction']))
    for rank,item in enumerate(configurations,1):item['rank']=rank
    _write_csv(out/'allocation_summary.csv',pd.DataFrame(configurations))
    full_cases={(m['id'],m['case']) for m in benchmark_cases()}
    production_eligible=(set(zip(means.model,means['case']))==full_cases and config['repeats']==3
        and tuple(config['budgets'])==DEFAULT_BUDGETS and tuple(config['is_fractions'])==DEFAULT_FRACTIONS)
    best=configurations[0] if production_eligible else None
    summary=dict(protocol=config,complete_for_declared_scope=True,production_selection_eligible=production_eligible,
        run_rows=len(data),case_mean_rows=len(means),case_count=len(models),
        best_configuration=best,provisional_configuration=configurations[0] if not production_eligible else None,
        configurations=configurations,configuration_details=details,
        selection_rule='Minimize SIPF geometric mean over both error metrics after averaging three repeats within each of all 48 cases. One global B,r. All declared configurations must be complete.')
    write_json(out/'summary.json',summary)
    write_json(out/'selection.json',dict(production_selection_eligible=production_eligible,best_configuration=best,
        criterion=config['selection'],ranked_configurations=configurations))
    if best is not None:
        B,r=best['budget'],best['is_fraction']
        mask=lambda f:(f.budget==B)&((f.method!='sipf')|np.isclose(f.is_fraction,r))
        _write_csv(out/'selected_case_means.csv',means[mask(means)])
        _write_csv(out/'selected_metrics.csv',data[mask(data)])
    print(json.dumps(dict(stage='summary',run_rows=len(data),case_mean_rows=len(means),
        production_selection_eligible=production_eligible,best_configuration=best),default=json_default),flush=True)
    return summary
