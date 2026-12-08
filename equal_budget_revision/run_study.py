"""Execute, resume, and summarize the Section 2 two-branch SIPF experiments.

Code is executed before manuscript generation. No old reported performance
numbers are imported. Run --pilot into a separate folder before production.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import numpy as np
import pandas as pd
from models import benchmark_cases,reporting_times,MODEL_ORDER,METHODS

ROOT=Path(__file__).resolve().parent

def json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,default=json_default,allow_nan=False)+'\n')
    temp.replace(path)

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**arrays)
    temp.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=json_default).encode()).hexdigest()

def source_hash():
    names=('models.py','solver.py')
    return hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in names)).hexdigest()

def reference_for_case(model,out,config,overwrite=False):
    from solver import integrate_sde
    if model['id'] in ('ou1d','ou2d'):return None
    dest=out/'references'/f"{model['name']}.npz"
    seed=config['seed_base']+1000000+10000*MODEL_ORDER.index(model['id'])+model['case']
    expected=dict(model=model,N=config['reference_count'],dt=config['reference_dt'],seed=seed,
                  core_hash=source_hash())
    if dest.exists() and not overwrite:
        with np.load(dest,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            if meta['request_hash']!=digest(expected):raise ValueError(f'Stale reference {dest}')
        return dest
    result=integrate_sde(model,config['reference_count'],seed,dt=config['reference_dt'],
                         controlled=False,times=reporting_times(model))
    save_npz(dest,times=result['times'],snapshots=result['snapshots'].astype(np.float32),
             meta=np.asarray(json.dumps(dict(request_hash=digest(expected),request=expected,
                 metadata=result['metadata']),default=json_default)))
    return dest

def run_repeat(model,repeat,out,config,overwrite=False):
    from solver import integrate_pf,integrate_sde
    seed=config['seed_base']+10000*MODEL_ORDER.index(model['id'])+100*model['case']+repeat
    expected=dict(model=model,repeat=repeat,seed=seed,core_hash=source_hash(),
                  dt=config['pf_dt'],sde_dt=config['sde_dt'],proposal=config['proposal'])
    dest=out/'runs'/f"{model['name']}_r{repeat:02d}.npz"
    if dest.exists() and not overwrite:
        with np.load(dest,allow_pickle=False) as z:
            metadata=json.loads(str(z['meta']))
            if metadata['request_hash']!=digest(expected):raise ValueError(f'Stale run {dest}')
        return dest
    times=reporting_times(model)
    common=dict(model=model,N=model['Npf'],seed=seed,dt=config['pf_dt'],
                grid=model['score_grid'],times=times)
    conv=integrate_pf(method='conventional',**common)
    pt=integrate_pf(method='peak_tail',**common)
    # Both independent SDE ensembles have Ntotal paths. SIPF uses a prefix
    # of the controlled ensemble; an independent SDE prefix is a valid sample.
    stoch=dict(model=model,N=model['Ntotal'],seed=seed+2000000,
               dt=config['sde_dt'],times=times)
    aux=integrate_sde(controlled=True,**stoch,kappa=config['proposal']['kappa'],
                      vs=config['proposal']['v_s'])
    mcs=integrate_sde(controlled=False,**stoch)
    metadata=dict(request_hash=digest(expected),request=expected,
                  conventional=conv['metadata'],peak_tail=pt['metadata'],
                  auxiliary=aux['metadata'],mcs=mcs['metadata'])
    save_npz(dest,times=conv['times'],conventional=conv['snapshots'].astype(np.float32),
        peak_tail=pt['snapshots'].astype(np.float32),auxiliary=aux['snapshots'].astype(np.float32),
        logweights=aux['logweights'],mcs=mcs['snapshots'].astype(np.float32),
        meta=np.asarray(json.dumps(metadata,default=json_default)))
    return dest

def analyze_case(model,out,config):
    from analysis_tools import (make_grid,density,exact_density,exact_score,
        exact_moments,reference_bundle,metrics,fuse,normalized_weights,sample_moments)
    from solver import active_score
    grid=make_grid(model);times=reporting_times(model)
    refs=[];masks=[];ref_diagnostics=[]
    if model['id'] in ('ou1d','ou2d'):
        for t in times:
            ref=exact_density(model,grid,t)
            refs.append(ref)
            masks.append((ref>=1e-4*ref.max())&(ref<=1e-2*ref.max()))
            ref_diagnostics.append(dict(reference='exact_gaussian',reference_mass=float(ref.sum()*grid.volume)))
    else:
        with np.load(out/'references'/f"{model['name']}.npz",allow_pickle=False) as z:
            reference_snapshots=z['snapshots'].astype(float)
        for points in reference_snapshots:
            ref_result=reference_bundle(points,grid,blocks=config['reference_blocks'])
            refs.append(ref_result['density']);masks.append(ref_result['tail_mask'])
            ref_diagnostics.append(ref_result['diagnostics'])
        del reference_snapshots
    records=[];diagnostics=[];representative={}
    if model['case']==0:
        representative['times']=np.asarray(times)
        for j,axis in enumerate(grid.centers):representative[f'axis{j}']=axis
        representative['reference']=np.stack(refs).astype(np.float32)
        representative['tail_mask']=np.stack(masks)
        representative['model_json']=np.asarray(json.dumps(model))
    for repeat in range(config['repeats']):
        with np.load(out/'runs'/f"{model['name']}_r{repeat:02d}.npz",allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            ensembles={key:z[key].astype(float) for key in ('conventional','peak_tail','auxiliary','mcs')}
            logweights=z['logweights'].copy()
        method_fields={method:[] for method in METHODS}
        for ti,t in enumerate(times):
            ref,mask=refs[ti],masks[ti]
            tc=time.perf_counter()
            conv=density(ensembles['conventional'][ti],None,grid)
            conv_kde_seconds=time.perf_counter()-tc
            tc=time.perf_counter()
            core=density(ensembles['peak_tail'][ti],None,grid)
            core_kde_seconds=time.perf_counter()-tc
            weight=normalized_weights(logweights[ti])
            prefix_weights=normalized_weights(logweights[ti,:model['Nis']])
            tc=time.perf_counter()
            tail=density(ensembles['auxiliary'][ti,:model['Nis']],prefix_weights,grid)
            sipf,fusion=fuse(core,tail,grid,model['fusion_thresholds'])
            sipf_kde_seconds=core_kde_seconds+time.perf_counter()-tc
            tc=time.perf_counter()
            is_only=density(ensembles['auxiliary'][ti],weight,grid)
            is_kde_seconds=time.perf_counter()-tc
            tc=time.perf_counter()
            mcs=density(ensembles['mcs'][ti],None,grid)
            mcs_kde_seconds=time.perf_counter()-tc
            fields=dict(conventional=conv,peak_tail=core,sipf=sipf,mcs=mcs,is_only=is_only)
            aux_runtime=float(meta['auxiliary']['runtime_seconds'])
            run_times={key:float(meta[key]['runtime_seconds']) for key in ('conventional','peak_tail','mcs')}
            run_times['sipf']=run_times['peak_tail']+aux_runtime
            run_times['is_only']=aux_runtime
            # This is observed shared-work runtime, including the larger
            # auxiliary ensemble used for the IS-only ablation. It is NOT an
            # isolated SIPF timing. No runtime is manufactured by count scaling.
            reporting_seconds=dict(conventional=conv_kde_seconds,peak_tail=core_kde_seconds,
                sipf=sipf_kde_seconds,mcs=mcs_kde_seconds,is_only=is_kde_seconds)
            for method,rho in fields.items():
                row=dict(model=model['id'],case=model['case'],repeat=repeat,method=method,
                    time=float(t),T=model['T'],Npf=model['Npf'],Nis=model['Nis'],
                    Ntotal=model['Ntotal'],propagated_count=model['Npf'] if method in
                    ('conventional','peak_tail') else model['Ntotal'],
                    runtime_seconds=run_times[method],reporting_seconds=reporting_seconds[method],
                    runtime_scope='PF plus shared Ntotal auxiliary; not isolated SIPF' if method=='sipf'
                                  else 'observed concurrent propagation')
                row.update(metrics(rho,ref,grid,tail_mask=mask))
                records.append(row)
                if model['case']==0 and repeat==0:method_fields[method].append(rho.astype(np.float32))
            raw_mean=float(np.mean(np.exp(logweights[ti,:model['Nis']])))
            raw_se=float(np.std(np.exp(logweights[ti,:model['Nis']]),ddof=1)/np.sqrt(model['Nis']))
            diag=dict(model=model['id'],case=model['case'],repeat=repeat,time=float(t),
                ESS_ratio=float(1/np.dot(prefix_weights,prefix_weights)/model['Nis']),
                raw_likelihood_mean=raw_mean,raw_likelihood_se=raw_se,fusion=fusion,
                reference=ref_diagnostics[ti])
            if model['id'] in ('ou1d','ou2d'):
                active=0 if model['dim']==1 else 1
                mean_true,cov_true=exact_moments(model,t)
                diag['linear_checks']={}
                for method in ('conventional','peak_tail'):
                    points=ensembles[method][ti]
                    est=active_score(points,method=method,grid=model['score_grid'],active=active)
                    truth=exact_score(model,points,t)[:,active]
                    mm,cc=sample_moments(points)
                    diag['linear_checks'][method]=dict(
                        active_score_relative_rmse=float(np.sqrt(np.mean((est-truth)**2)/np.mean(truth**2))),
                        mean_absolute_error=float(np.linalg.norm(mm-mean_true)),
                        covariance_relative_error=float(np.linalg.norm(cc-cov_true)/np.linalg.norm(cov_true)))
            diagnostics.append(diag)
        if model['case']==0 and repeat==0:
            representative.update({key:np.stack(value) for key,value in method_fields.items()})
    if model['case']==0:
        save_npz(out/'representatives'/f"representative_{model['id']}.npz",**representative)
    write_json(out/'case_metrics'/f"{model['name']}.json",records)
    write_json(out/'diagnostics'/f"{model['name']}.json",diagnostics)
    return dict(model=model['id'],case=model['case'],records=len(records),status='complete')

def execute_case(task):
    model,out_string,config,overwrite=task
    out=Path(out_string);start=time.perf_counter()
    reference_for_case(model,out,config,overwrite)
    for repeat in range(config['repeats']):run_repeat(model,repeat,out,config,overwrite)
    result=analyze_case(model,out,config)
    result['wall_seconds']=time.perf_counter()-start
    return result

def summarize(out,models,config):
    records=[];diagnostics=[]
    for model in models:
        records.extend(json.loads((out/'case_metrics'/f"{model['name']}.json").read_text()))
        diagnostics.extend(json.loads((out/'diagnostics'/f"{model['name']}.json").read_text()))
    data=pd.DataFrame(records)
    data.to_csv(out/'metrics.csv',index=False)
    terminal=data[np.isclose(data['time'],data['T'])]
    metric_names=['E_p','E_tail','E_logp','E_tail_logp','JS','mass','L1']
    case_means=terminal.groupby(['model','case','method'])[metric_names].mean().reset_index()
    case_means.to_csv(out/'case_means.csv',index=False)
    summary=dict(protocol=config,models={},records=len(data),terminal_records=len(terminal))
    for model_id in sorted(data.model.unique(),key=MODEL_ORDER.index):
        sub=case_means[case_means.model==model_id]
        medians=sub.groupby('method')[metric_names].median().to_dict(orient='index')
        paired={}
        for metric in metric_names[:5]:
            wide=sub.pivot(index='case',columns='method',values=metric)
            paired[metric]={}
            for baseline in ('conventional','peak_tail','mcs','is_only'):
                gains=100*(1-wide['sipf']/wide[baseline])
                paired[metric][baseline]=dict(median_reduction_percent=float(gains.median()),
                    improved_cases=int((gains>0).sum()),case_count=len(gains),
                    min_reduction_percent=float(gains.min()),max_reduction_percent=float(gains.max()))
        diag=[d for d in diagnostics if d['model']==model_id and np.isclose(d['time'],next(m['T'] for m in models if m['id']==model_id))]
        summary['models'][model_id]=dict(medians=medians,paired=paired,
            median_ESS_ratio=float(np.median([d['ESS_ratio'] for d in diag])),
            min_ESS_ratio=float(np.min([d['ESS_ratio'] for d in diag])),
            max_likelihood_mean_z=float(np.max([abs(d['raw_likelihood_mean']-1)/max(d['raw_likelihood_se'],1e-15) for d in diag])),
            alpha_range=[float(min(d['fusion']['alpha'] for d in diag)),float(max(d['fusion']['alpha'] for d in diag))])
    write_json(out/'summary.json',summary)
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--models',nargs='+',choices=MODEL_ORDER,default=list(MODEL_ORDER))
    parser.add_argument('--cases',nargs='+',type=int)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    config=json.loads((ROOT/'study_config.json').read_text())
    models=[m for m in benchmark_cases() if m['id'] in args.models and
            (args.cases is None or m['case'] in args.cases)]
    if args.pilot:
        config.update(reference_count=20000,repeats=1,reference_blocks=4,pilot=True)
        for m in models:
            m.update(Npf=1000,Nis=1500,Ntotal=2500)
            m['score_grid']=min(m['score_grid'],41 if m['dim']==3 else 65 if m['dim']==2 else 401)
    args.out.mkdir(parents=True,exist_ok=True)
    import scipy,numba,matplotlib,psutil
    manifest=dict(config=config,cases=models,core_hash=source_hash(),worker_processes=args.jobs,
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,
        numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,
        matplotlib=matplotlib.__version__,platform=platform.platform(),logical_cpus=os.cpu_count(),
        total_memory_bytes=psutil.virtual_memory().total,
        thread_limits={key:os.environ[key] for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
    dest=args.out/'run_manifest.json'
    if dest.exists() and not args.overwrite:
        previous=json.loads(dest.read_text())
        if previous['core_hash']!=manifest['core_hash'] or previous['config']!=config:
            raise ValueError('Source/configuration changed: use a fresh results directory or --overwrite')
    write_json(dest,manifest)
    write_json(args.out/'parameter_cases.json',models)
    tasks=[(m,str(args.out.resolve()),config,args.overwrite) for m in models]
    tasks.sort(key=lambda t:(t[0]['dim'],t[0]['T']),reverse=True)
    failures=[]
    from solver import warmup
    warmup()
    with cf.ProcessPoolExecutor(max_workers=args.jobs,initializer=warmup) as pool,(args.out/'progress.jsonl').open('a') as log:
        run=analyze_case if args.analyze_only else None
        futures={pool.submit(analyze_case,m,args.out,config) if run else pool.submit(execute_case,task):task
                 for task in tasks for m in [task[0]]}
        for index,future in enumerate(cf.as_completed(futures),1):
            task=futures[future]
            try:record=future.result()
            except Exception as exc:
                record=dict(status='failed',model=task[0]['id'],case=task[0]['case'],
                    error=str(exc),traceback=traceback.format_exc());failures.append(record)
            log.write(json.dumps(record,default=json_default)+'\n');log.flush()
            print(f'{index}/{len(tasks)} '+json.dumps({k:v for k,v in record.items() if k!='traceback'}),flush=True)
    write_json(args.out/'failures.json',failures)
    if failures:raise SystemExit(f'{len(failures)} cases failed; inspect failures.json')
    result=summarize(args.out,models,config)
    print(f"Completed {result['records']} metric records from {len(models)} cases.",flush=True)

if __name__=='__main__':main()

