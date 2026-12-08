#!/usr/bin/env python3
"""Use the ninth CPU for the last small-N 3D tasks, preserving every setting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import importlib
import json
from pathlib import Path
from equal_budget_study import build_tasks, propagate_task
from models import benchmark_cases

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
config=json.loads((args.out/'protocol.json').read_text())
importlib.import_module(config['solver_module']).warmup()
tasks=[t for t in build_tasks(benchmark_cases(),args.out,config)
       if t['model']['id']=='bouc_wen' and t['method']=='peak_tail' and t['N']==6000]
for i,task in enumerate(reversed(tasks),1):
    # Production has not reached these last tasks when this sidecar starts.
    # Stop before starting another one if its queue reaches their vicinity.
    progress=args.out/'propagation_progress.json'
    if progress.exists() and json.loads(progress.read_text())['completed']>=2100:break
    result=propagate_task(task)
    print(json.dumps(dict(stage='tail_backfill',done=i,total=len(tasks),**result)),flush=True)
