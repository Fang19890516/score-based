"""Fixed-physical-ensemble PF, peak-tail PF, and SIPF study.

Each model/seed block propagates PF and PT independently at N=100000.
The exact PT result is reused as the physical core of three SIPF reports.
Each SIPF report is charged the complete core cost and a freshly propagated,
independently seeded auxiliary ensemble at its actual sample count.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import random
import time
import traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models import MODEL_ORDER,get_case
from reference_data import ROOT,fingerprint,write_json,save_npz,evaluate_errors,load_reference,json_default

N_PHYSICAL=100000
ALLOCATIONS=(('sipf_r20',25000),('sipf_r50',100000),('sipf_r80',400000))
TIMING_KEYS=('physical_propagation_seconds','physical_kde_seconds',
             'auxiliary_propagation_seconds','is_kde_seconds','fusion_seconds')
FROZEN_FILES=('models.py','solver.py','analysis_tools.py','reference_data.py',
              'fixed_physical_engine.py','run_fixed_physical.py')
REFERENCES={}
CORE=None


def source_hashes():
    return {name:hashlib.sha256((ROOT/'code'/name).read_bytes()).hexdigest()
            for name in FROZEN_FILES}


def initialize(cores):
    global CORE,REFERENCES
    CORE=cores[(mp.current_process()._identity[-1]-1)%len(cores)]
    os.sched_setaffinity(0,{CORE})
    from fixed_physical_engine import warmup_engine
    with threadpool_limits(limits=1):
        warmup_engine()
        REFERENCES={name:load_reference(get_case(name,0))for name in MODEL_ORDER}
        for reference in REFERENCES.values():_=reference['grid'].queries


def record_path(output,model,repeat,configuration):
    return Path(output)/'runs'/f'{model}_{configuration}_r{repeat}.json'


def archive_failure(path,record):
    archive=path.parent.parent/'failed_attempts'/f'{path.stem}_{fingerprint(record)[:20]}.json'
    if not archive.exists():write_json(archive,record)


def check_existing(path,request_hash):
    if not path.exists():return None
    previous=json.loads(path.read_text())
    if previous['request_hash']!=request_hash:
        raise ValueError(f'Stale result identity: {path}')
    if previous['status']!='complete':
        archive_failure(path,previous)
        return None
    if previous['status']=='complete':
        density_path=ROOT/previous['density_file']
        with np.load(density_path,allow_pickle=False)as data:
            checksum=hashlib.sha256(np.ascontiguousarray(data['density']).tobytes()).hexdigest()
        if checksum!=previous['density_sha256']:
            raise ValueError(f'Changed cached result density: {density_path}')
    return previous


def identity(signature,name,repeat,configuration,physical_seed,M):
    request=dict(protocol_hash=fingerprint(signature),model=name,case=0,
                 repeat=repeat,configuration=configuration,
                 physical_seed=int(physical_seed),Nphysical=N_PHYSICAL,Nis=int(M))
    return dict(request=request,request_hash=fingerprint(request),model=name,
        case=0,repeat=repeat,configuration=configuration,
        method='SIPF'if M else configuration.upper(),Nphysical=N_PHYSICAL,Nis=int(M),
        Ntotal=N_PHYSICAL+int(M),r_true=float(M/(N_PHYSICAL+M)),
        physical_seed=int(physical_seed),auxiliary_seed=int(physical_seed+2000000+M)if M else None,
        source_dt=signature['source_dt'],cpu_core=CORE,pid=os.getpid())


def measure_timings(result):
    timings={key:float(result['timings'].get(key,0.))for key in TIMING_KEYS}
    if any(not np.isfinite(value)or value<0 for value in timings.values()):
        raise ValueError('Invalid component timing')
    total=float(result['timings']['total_seconds'])
    if not np.isclose(total,sum(timings.values()),rtol=1e-12,atol=1e-9):
        raise ValueError('Engine total differs from complete component sum')
    return {**timings,'total_seconds':total}


def diagnostic_fields(result):
    diagnostics=dict(result.get('diagnostics',{}))
    for lower,upper in (('ess','ESS'),('ess_fraction','ESS_fraction')):
        if lower not in diagnostics and upper in diagnostics:diagnostics[lower]=diagnostics[upper]
    keys=('ess','ess_fraction','raw_weight_mean','log_mean_weight',
          'raw_weight_min','raw_weight_max','normalized_weight_sum',
          'max_logweight_shift','clipped_paths','clipped_weight_count',
          'nonfinite_paths','support_clipped_count','weighted_density_mass',
          'state_clipping','likelihood_clipping','nonfinite_logweights','nonfinite_terminal_states',
          'max_normalized_weight','raw_weight_mean_se','log_raw_weight_mean_se',
          'fusion_calibration_bound_active','fusion_log_alpha_bound')
    return {'diagnostics':diagnostics,
            **{key:diagnostics.get(key)for key in keys if key in diagnostics}}


def save_result(path,record,result,reference):
    density=np.asarray(result['density'],dtype=np.float64)
    if density.shape!=reference['density'].shape or not np.isfinite(density).all()or np.any(density<0):
        raise FloatingPointError('Invalid reporting density')
    record.update(status='complete',**measure_timings(result),
                  engine_metadata=result.get('metadata',{}),**diagnostic_fields(result))
    record.update(evaluate_errors(density,reference))
    active=reference['density']>=1e-6*reference['density'].max()
    record['active_zero_cells']=int(np.count_nonzero(active&(density<=0)))
    record['density_sha256']=hashlib.sha256(np.ascontiguousarray(density).tobytes()).hexdigest()
    density_path=path.with_suffix('.npz')
    record['density_file']=density_path.relative_to(ROOT).as_posix()
    save_npz(density_path,density=density,metadata=np.asarray(json.dumps(record,default=json_default)))
    write_json(path,record)
    print(json.dumps({key:record.get(key)for key in
          ('model','repeat','configuration','status','E_p','E_logp','total_seconds','ess')}),flush=True)
    return record


def save_failure(path,record,error,began,phase):
    record.update(status='failed',error_type=type(error).__name__,error=str(error),
        failure_phase=phase,failure_attempt_seconds=time.perf_counter()-began,
        traceback=traceback.format_exc(),E_p=None,E_logp=None,total_seconds=None)
    write_json(path,record)
    archive_failure(path,record)
    print(json.dumps({key:record.get(key)for key in
          ('model','repeat','configuration','status','failure_phase','error')}),flush=True)
    return record


def run_block(name,repeat,signature,output,cache_root):
    from fixed_physical_engine import run_physical,run_auxiliary,reconstruct_sipf
    if source_hashes()!=signature['source_hashes']:
        raise ValueError('Frozen sources changed before a model/seed block')
    model=get_case(name,0);reference=REFERENCES[name];grid=reference['grid']
    physical_seed=signature['seed_base']+10000*MODEL_ORDER.index(name)+repeat
    block_cache=Path(cache_root)/f'{name}_case00_r{repeat}'
    block_cache.mkdir(parents=True,exist_ok=True)
    order=['pf','pt'];random.Random(20261213+100*MODEL_ORDER.index(name)+repeat).shuffle(order)
    physical={};records=[]
    with threadpool_limits(limits=1):
        for configuration in order:
            if source_hashes()!=signature['source_hashes']:
                raise ValueError('Frozen sources changed before a PF/PT source call')
            began=time.perf_counter()
            path=record_path(output,name,repeat,configuration)
            record=identity(signature,name,repeat,configuration,physical_seed,0)
            previous=check_existing(path,record['request_hash'])
            try:
                result=run_physical(model,N_PHYSICAL,
                    'conventional'if configuration=='pf'else'peak_tail',
                    physical_seed,grid,cache_path=block_cache/f'{configuration}_physical.npz',
                    dt=signature['source_dt'])
                physical[configuration]=result
                record.update(common_physical_id=result['request_hash'],
                    physical_cache=Path(result['cache_path']).relative_to(ROOT).as_posix(),
                    physical_method='conventional'if configuration=='pf'else'peak_tail')
                if previous is None:
                    record=save_result(path,record,result,reference)
                else:
                    if previous.get('common_physical_id')!=result['request_hash']:
                        raise ValueError('Resumed physical source differs from recorded source')
                    record=previous
            except Exception as error:
                if previous is not None and previous['status']=='complete':raise
                record=save_failure(path,record,error,began,'physical_'+configuration)
            records.append(record)
        allocations=list(ALLOCATIONS)
        random.Random(20261214+100*MODEL_ORDER.index(name)+repeat).shuffle(allocations)
        for configuration,M in allocations:
            if source_hashes()!=signature['source_hashes']:
                raise ValueError('Frozen sources changed during a model/seed block')
            began=time.perf_counter()
            path=record_path(output,name,repeat,configuration)
            record=identity(signature,name,repeat,configuration,physical_seed,M)
            previous=check_existing(path,record['request_hash'])
            try:
                if 'pt'not in physical:raise RuntimeError('PT physical core is unavailable')
                core=physical['pt']
                auxiliary=run_auxiliary(model,M,record['auxiliary_seed'],grid,
                    cache_path=block_cache/f'{configuration}_auxiliary.npz',
                    dt=signature['source_dt'],kappa=signature['control_kappa'],vs=signature['control_vs'])
                if previous is not None:
                    if previous.get('common_physical_id')!=core['request_hash']or previous.get('auxiliary_id')!=auxiliary['request_hash']:
                        raise ValueError('Resumed SIPF component identities differ')
                    records.append(previous);continue
                fused=reconstruct_sipf(core,auxiliary,model,grid)
                expected=float(core['timings']['total_seconds'])+float(auxiliary['timings']['total_seconds'])+float(fused['timings']['fusion_seconds'])
                if not np.isclose(expected,float(fused['timings']['total_seconds']),rtol=1e-12,atol=1e-9):
                    raise ValueError('SIPF did not charge the full physical/auxiliary/fusion cost')
                record.update(common_physical_id=core['request_hash'],
                    physical_method='peak_tail',
                    physical_cache=Path(core['cache_path']).relative_to(ROOT).as_posix(),
                    auxiliary_id=auxiliary['request_hash'],
                    auxiliary_cache=Path(auxiliary['cache_path']).relative_to(ROOT).as_posix(),
                    auxiliary_timings=auxiliary['timings'],core_timings=core['timings'],
                    auxiliary_diagnostics=auxiliary.get('diagnostics',{}))
                record=save_result(path,record,fused,reference)
            except Exception as error:
                if previous is not None and previous['status']=='complete':raise
                record=save_failure(path,record,error,began,'auxiliary_or_fusion')
            records.append(record)
    if source_hashes()!=signature['source_hashes']:
        raise ValueError('Frozen sources changed before the block checkpoint')
    return records


def tabulate(output):
    output=Path(output)
    records=[json.loads(path.read_text())for path in sorted((output/'runs').glob('*.json'))]
    if not records:return records
    fields=('model','case','repeat','method','configuration','status','Nphysical','Nis','Ntotal','r_true',
        'physical_seed','auxiliary_seed','source_dt','E_p','E_logp','mass','reference_mass','active_cells',
        'active_zero_cells',*TIMING_KEYS,'total_seconds','ess','ess_fraction','raw_weight_mean',
        'log_mean_weight','raw_weight_min','raw_weight_max','normalized_weight_sum',
        'clipped_paths','clipped_weight_count','nonfinite_paths','support_clipped_count',
        'weighted_density_mass','state_clipping','likelihood_clipping','nonfinite_logweights','nonfinite_terminal_states',
        'max_normalized_weight','raw_weight_mean_se','log_raw_weight_mean_se',
        'fusion_calibration_bound_active','fusion_log_alpha_bound',
        'common_physical_id','auxiliary_id','physical_cache','auxiliary_cache',
        'density_file','density_sha256','request_hash','cpu_core','pid','error')
    frame=pd.DataFrame([{key:record.get(key)for key in fields}for record in records])
    frame.sort_values(['model','configuration','repeat']).to_csv(output/'fixed_physical_runs.csv',index=False)
    good=frame[frame.status=='complete']
    if len(good):
        summary=good.groupby(['model','method','configuration'],sort=False).agg(
            executions=('repeat','size'),Nphysical=('Nphysical','first'),Nis=('Nis','first'),r_true=('r_true','first'),
            E_p_mean=('E_p','mean'),E_p_sd=('E_p','std'),E_p_min=('E_p','min'),E_p_max=('E_p','max'),
            E_logp_mean=('E_logp','mean'),E_logp_sd=('E_logp','std'),E_logp_min=('E_logp','min'),E_logp_max=('E_logp','max'),
            time_median=('total_seconds','median'),time_min=('total_seconds','min'),time_max=('total_seconds','max'),
            physical_propagation_median=('physical_propagation_seconds','median'),
            physical_kde_median=('physical_kde_seconds','median'),
            auxiliary_propagation_median=('auxiliary_propagation_seconds','median'),
            is_kde_median=('is_kde_seconds','median'),fusion_median=('fusion_seconds','median'),
            mass_mean=('mass','mean'),ess_min=('ess','min'),ess_fraction_min=('ess_fraction','min')).reset_index()
        summary.to_csv(output/'fixed_physical_summary.csv',index=False)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--cores',default='0,1,2,3')
    parser.add_argument('--source-dt',type=float,default=.01)
    parser.add_argument('--seed-base',type=int,default=202612080)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--cache-root',type=Path,default=ROOT/'data/method_cache')
    args=parser.parse_args()
    args.output=args.output.resolve();args.cache_root=args.cache_root.resolve()
    cores=list(map(int,args.cores.split(',')))
    if len(cores)!=args.jobs or len(set(cores))!=len(cores):
        parser.error('Use one distinct pinned core per worker')
    if not set(cores)<=os.sched_getaffinity(0):parser.error('Requested core unavailable')
    if args.source_dt!=.01:parser.error('This study prescribes dt=0.01')
    signature=dict(version='fixed-physical-sipf-v1',source_hashes=source_hashes(),
        Nphysical=N_PHYSICAL,case=0,repeats=3,models=list(MODEL_ORDER),
        configurations=['pf','pt',*[name for name,_ in ALLOCATIONS]],
        allocations=[dict(configuration=name,Nis=M,Ntotal=N_PHYSICAL+M,r_true=M/(N_PHYSICAL+M))for name,M in ALLOCATIONS],
        source_dt=args.source_dt,seed_base=args.seed_base,control_kappa=1.2,control_vs=.25,
        auxiliary_seed_rule='physical_seed + 2000000 + Nis; independently executed at actual Nis',
        jobs=args.jobs,cores=cores,threads_per_worker=1,
        reference_sha256={name:hashlib.sha256((ROOT/'data/references'/f'{name}_case00_reference.npz').read_bytes()).hexdigest()for name in MODEL_ORDER},
        physical_core='same exact peak_tail cache/ID shared by PT and every SIPF allocation within model/seed',
        timing_components=list(TIMING_KEYS),timing_shared_cost_amortized=False,
        timing_includes=['physical propagation and float32 terminal cast','physical terminal KDE and float64 conversion',
                         'actual-Nis independent controlled propagation and float32 terminal cast',
                         'likelihood normalization and weighted KDE including float64 conversion','calibration and fusion'],
        timing_excludes=['JIT warm-up','reference generation','common evaluation-grid setup',
                         'error computation','diagnostic cache/result serialization','plotting'],
        comparison_scope='fixed physical count; SIPF uses additional auxiliary paths, so total used-sample budgets differ',
        time_step_scope='prescribed original dt=0.01; no formal temporal convergence claim')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'runs').mkdir(exist_ok=True)
    args.cache_root.mkdir(parents=True,exist_ok=True)
    protocol_path=args.output/'fixed_physical_protocol.json'
    if protocol_path.exists():
        previous=json.loads(protocol_path.read_text())
        if previous['signature']!=signature:raise ValueError('Protocol changed; select fresh output/cache directories')
    manifest=dict(status='running',signature=signature,expected_records=60,
        expected_blocks=12,expected_physical_ensembles=24,expected_auxiliary_ensembles=36,
        completed_records=0,hardware=dict(platform=platform.platform(),python=platform.python_version(),
                                        available_CPUs=sorted(os.sched_getaffinity(0))))
    write_json(protocol_path,manifest)
    tasks=[(name,repeat)for name in MODEL_ORDER for repeat in range(3)]
    random.Random(20261215).shuffle(tasks)
    began=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=args.jobs,initializer=initialize,initargs=(cores,))as pool:
            futures=[pool.submit(run_block,name,repeat,signature,str(args.output),str(args.cache_root))for name,repeat in tasks]
            for future in as_completed(futures):
                future.result();records=tabulate(args.output)
                manifest.update(completed_records=len(records),successful_records=sum(row['status']=='complete'for row in records),
                                failed_records=sum(row['status']=='failed'for row in records))
                write_json(protocol_path,manifest)
    except Exception as error:
        records=tabulate(args.output)
        manifest.update(status='failed',completed_records=len(records),
            successful_records=sum(row['status']=='complete'for row in records),
            failed_records=sum(row['status']=='failed'for row in records),
            orchestration_error_type=type(error).__name__,orchestration_error=str(error),
            campaign_wall_seconds=time.perf_counter()-began)
        write_json(protocol_path,manifest)
        raise
    records=tabulate(args.output)
    if source_hashes()!=signature['source_hashes']:
        raise ValueError('Frozen sources changed during the campaign')
    successes=sum(row['status']=='complete'for row in records)
    failures=sum(row['status']=='failed'for row in records)
    manifest.update(status='complete'if len(records)==60 and successes==60 else'failed',
        completed_records=len(records),successful_records=successes,failed_records=failures,
        campaign_wall_seconds=time.perf_counter()-began)
    write_json(protocol_path,manifest)
    print(json.dumps({key:manifest[key]for key in
          ('status','completed_records','successful_records','failed_records','campaign_wall_seconds')}),flush=True)
    if manifest['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
