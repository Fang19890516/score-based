#!/usr/bin/env python3
"""Resume the equal-total-sample SIPF allocation study without rerunning truth.

PF/PT each use B physical particles. SIPF uses (1-r)B interacting PT particles
and rB independent controlled SDE paths. Every distinct interacting PF count
is integrated separately. Identical PT tasks are shared between allocations.
One maximum-size independent auxiliary pool is shared by prefixes; a prefix
is not asserted to equal a fresh smaller-N call with the same step-major RNG.

Examples::
  python equal_budget_study.py propagate --out ../results --jobs 8
  python equal_budget_study.py analyze --out ../results --references ../input/reference_fields --jobs 4
  python equal_budget_study.py summarize --out ../results

No ordinary MCS or IS-only estimator is propagated for this comparison.
"""
from __future__ import annotations
import os
for _thread_key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key]='1'
import argparse
import concurrent.futures as cf
import hashlib
import importlib
import json
from pathlib import Path
import platform
import time
import traceback
import numpy as np
from models import benchmark_cases, MODEL_ORDER

ROOT=Path(__file__).resolve().parent
DEFAULT_BUDGETS=(30000,50000,100000)
DEFAULT_FRACTIONS=(.2,.5,.8)
METHODS=('conventional','peak_tail','sipf')
METRICS=('E_p','E_logp','E_tail','E_tail_logp','JS','L1','mass')

def json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=json_default,allow_nan=False)+'\n')
    tmp.replace(path)

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp,**arrays);tmp.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=json_default).encode()).hexdigest()

def source_hash(names=('models.py','solver.py')):
    return hashlib.sha256(b''.join((ROOT/name).read_bytes() for name in names)).hexdigest()

def array_hash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()

def make_config(budgets=DEFAULT_BUDGETS,fractions=DEFAULT_FRACTIONS,repeats=3,solver_module='solver'):
    old=json.loads((ROOT/'study_config.json').read_text())
    budgets=sorted(set(int(b) for b in budgets));fractions=sorted(set(float(r) for r in fractions))
    if any(b<10 for b in budgets) or any(not 0<r<1 for r in fractions):raise ValueError('Invalid budget or IS fraction')
    for b in budgets:
        for r in fractions:
            if abs(b*r-round(b*r))>1e-8:raise ValueError('Every B*r must be an integer')
            if b-round(b*r)<2 or round(b*r)<2:raise ValueError('Both component ensembles need at least two samples')
    return dict(version='equal-budget-SIPF-2026-12-08',budgets=budgets,is_fractions=fractions,
        repeats=int(repeats),seed_base=int(old['seed_base']),pf_dt=float(old['pf_dt']),
        sde_dt=float(old['sde_dt']),proposal=old['proposal'],core_hash=source_hash(),
        analysis_hash=source_hash(('analysis_tools.py',)),source_commit='17aa4cb3924a63940a957a7d53e96409106a8996',
        terminal_only=True,methods=list(METHODS),reference_count=1_000_000,
        selection=dict(criterion='exp(mean(log(E_p),log(E_logp)) over all 48 case means)',
            case_aggregation='mean of three run-level errors',weights='equal model, parameter case and metric weights',
            incomplete_policy='ineligible; never silently drop failures',global_configuration=True),
        auxiliary_coupling='one independent max-size pool; prefixes reused and likelihoods renormalized within each prefix',
        interacting_pf_coupling='separately integrate every distinct N; reuse only identical model/method/N/seed tasks',
        timing='observed shared work only; no prorated auxiliary runtime or isolated-SIPF speed claim',
        solver_module=solver_module)

def primary_seed(model,repeat,config):
    return config['seed_base']+10000*MODEL_ORDER.index(model['id'])+100*model['case']+int(repeat)

def pf_counts(config):
    values=set(config['budgets'])
    for b in config['budgets']:
        for r in config['is_fractions']:values.add(b-int(round(b*r)))
    return sorted(values)

def auxiliary_count(config):return max(int(round(b*r)) for b in config['budgets'] for r in config['is_fractions'])

def cache_path(out,model,repeat,method,N):
    return Path(out)/'particles'/model['name']/f'r{int(repeat):02d}'/f'{method}_n{int(N):06d}.npz'

def task_request(model,repeat,method,N,config):
    request=dict(model=model,repeat=int(repeat),method=method,N=int(N),core_hash=config['core_hash'],
        seed=primary_seed(model,repeat,config)+(2_000_000 if method=='auxiliary' else 0),
        dt=config['sde_dt'] if method=='auxiliary' else config['pf_dt'],terminal_time=float(model['T']))
    if method=='auxiliary':request['proposal']=config['proposal']
    else:request['score_grid']=int(model['score_grid'])
    return request

def read_cache(path,request=None,verify_payload=True):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['meta']))
        if request is not None and meta['request_hash']!=digest(request):raise ValueError(f'Stale particle cache: {path}')
        points=z['points'].astype(float)
        ell=z['logweights'].copy() if 'logweights' in z else None
        if verify_payload:
            if array_hash(z['points'])!=meta['payload_sha256']['points']:raise ValueError(f'Corrupt particle payload: {path}')
            if ell is not None and array_hash(ell)!=meta['payload_sha256']['logweights']:raise ValueError(f'Corrupt weight payload: {path}')
    if not np.isfinite(points).all() or (ell is not None and not np.isfinite(ell).all()):raise ValueError(f'Nonfinite cache: {path}')
    if points.shape!=(meta['request']['N'],meta['request']['model']['dim']):raise ValueError(f'Invalid cache shape: {path}')
    return points,ell,meta

def build_tasks(models,out,config):
    tasks=[]
    for model in models:
        for repeat in range(config['repeats']):
            for method,counts in (('conventional',config['budgets']),('peak_tail',pf_counts(config)),('auxiliary',[auxiliary_count(config)])):
                for N in counts:tasks.append(dict(model=model,repeat=repeat,method=method,N=N,out=str(Path(out).resolve()),config=config))
    # Put long-horizon/high-count jobs first while preserving reproducibility.
    tasks.sort(key=lambda t:(-t['model']['T']*t['N'],MODEL_ORDER.index(t['model']['id']),t['model']['case'],t['repeat'],t['method']))
    return tasks

def propagate_task(task):
    implementation=importlib.import_module(task['config'].get('solver_module','solver'))
    integrate_pf,integrate_sde=implementation.integrate_pf,implementation.integrate_sde
    model,repeat,method,N,config=(task[k] for k in ('model','repeat','method','N','config'))
    path=cache_path(task['out'],model,repeat,method,N)
    request=task_request(model,repeat,method,N,config)
    if path.exists():
        read_cache(path,request)
        return dict(status='cached',model=model['name'],repeat=repeat,method=method,N=N,path=str(path))
    started=time.perf_counter()
    if method=='auxiliary':
        result=integrate_sde(model,N,request['seed'],dt=config['sde_dt'],controlled=True,
            times=[model['T']],kappa=config['proposal']['kappa'],vs=config['proposal']['v_s'])
    else:
        result=integrate_pf(model,N,method,request['seed'],dt=config['pf_dt'],grid=model['score_grid'],times=[model['T']])
    arrays={'points':result['snapshots'][-1].astype(np.float32)}
    if method=='auxiliary':arrays['logweights']=result['logweights'][-1]
    meta=dict(request_hash=digest(request),request=request,metadata=result['metadata'],
        solver_module=implementation.__name__,solver_implementation_sha256=hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest(),
        storage='float32 terminal positions; float64 integration and log weights',
        payload_sha256={k:array_hash(a) for k,a in arrays.items()})
    save_npz(path,**arrays,meta=np.asarray(json.dumps(meta,default=json_default)))
    return dict(status='computed',model=model['name'],repeat=repeat,method=method,N=N,path=str(path),wall_seconds=time.perf_counter()-started)

def run_parallel(tasks,function,jobs,out,label):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    failures=[];completed=[];started=time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=int(jobs)) as pool:
        futures={pool.submit(function,t):t for t in tasks}
        for future in cf.as_completed(futures):
            task=futures[future]
            try:result=future.result();completed.append(result)
            except Exception as exc:
                fail=dict(task=task,error=repr(exc),traceback=traceback.format_exc());failures.append(fail)
                result=dict(status='failed',model=task['model']['name'],repeat=task.get('repeat'),error=repr(exc))
            print(json.dumps(dict(stage=label,done=len(completed)+len(failures),total=len(tasks),elapsed_seconds=round(time.perf_counter()-started,2),**result),default=json_default),flush=True)
            write_json(out/f'{label}_progress.json',dict(total=len(tasks),completed=len(completed),failed=len(failures),elapsed_seconds=time.perf_counter()-started))
    write_json(out/f'{label}_failures.json',failures)
    if failures:raise RuntimeError(f'{label}: {len(failures)} failed tasks; cached successes remain resumable')
    return completed

def select_models(args):
    return [m for m in benchmark_cases() if m['id'] in args.models and (args.cases is None or m['case'] in args.cases)]

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage',choices=('plan','propagate','analyze','summarize','all'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--references',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--models',nargs='+',choices=MODEL_ORDER,default=list(MODEL_ORDER))
    parser.add_argument('--cases',nargs='+',type=int)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--budgets',nargs='+',type=int,default=list(DEFAULT_BUDGETS))
    parser.add_argument('--fractions',nargs='+',type=float,default=list(DEFAULT_FRACTIONS))
    parser.add_argument('--solver-module',default='solver',help='Root-validated equivalent executor; original solver defines the physics cache hash')
    args=parser.parse_args(argv);args.out.mkdir(parents=True,exist_ok=True)
    config=make_config(args.budgets,args.fractions,args.repeats,args.solver_module);models=select_models(args)
    if not models or args.repeats<1 or args.jobs<1:raise ValueError('Empty model selection or invalid repeats/jobs')
    write_json(args.out/'protocol.json',config)
    tasks=build_tasks(models,args.out,config)
    print(json.dumps(dict(stage='plan',models=len(models),repeats=args.repeats,propagation_tasks=len(tasks),
        PT_counts=pf_counts(config),auxiliary_pool=auxiliary_count(config),budget_allocations=[dict(B=b,r=r,Npf=b-int(round(b*r)),Nis=int(round(b*r))) for b in config['budgets'] for r in config['is_fractions']])),flush=True)
    if args.stage=='plan':return
    if args.stage in ('propagate','all'):
        importlib.import_module(config['solver_module']).warmup()
        run_parallel(tasks,propagate_task,args.jobs,args.out,'propagation')
    if args.stage in ('analyze','summarize','all'):
        from equal_budget_analysis import analysis_task,summarize
        if args.stage in ('analyze','all'):
            if args.references is None:raise ValueError('--references is required for analysis')
            analysis_tasks=[dict(model=m,repeat=r,out=str(args.out.resolve()),references=str(args.references.resolve()),config=config)
                            for m in models for r in range(config['repeats'])]
            run_parallel(analysis_tasks,analysis_task,args.jobs,args.out,'analysis')
        summarize(models,args.out,config)

if __name__=='__main__':main()
