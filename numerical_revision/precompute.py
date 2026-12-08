"""Fill selected future case caches using spare workers during a long campaign.

This helper never writes the global metrics/summary or resets the primary
manifest. Select cases that the primary executor has not reached. Every cache
uses exactly the main runner's validation keys, seeds, settings and solver.
The main runner later validates and reuses these completed trajectories.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time
from models import get_case
from run_study import execute_case,write_json,source_hash
from solver import warmup

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',required=True,help='model:case selectors')
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    manifest=json.loads((a.out/'run_manifest.json').read_text())
    if manifest['core_hash']!=source_hash():raise ValueError('Primary core source changed')
    config=manifest['config']
    tasks=[]
    for key in a.tasks:
        model_id,case=key.split(':');m=get_case(model_id,int(case))
        if (a.out/'case_metrics'/f"{m['name']}.json").exists():continue
        tasks.append((m,str(a.out.resolve()),config,False))
    write_json(a.out/'precompute_manifest.json',dict(tasks=a.tasks,jobs=a.jobs,
        core_hash=source_hash(),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        primary_worker_processes=manifest['worker_processes'],
        note='Auxiliary case caches; identical numerical protocol; global aggregation remains with primary runner'))
    warmup()
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=warmup) as pool:
        futures=[pool.submit(execute_case,t) for t in tasks]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)

if __name__=='__main__':main()
