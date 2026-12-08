#!/usr/bin/env python3
"""Finish/validate reporting in parallel after propagation, without a second summary writer."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import time
from equal_budget_study import run_parallel
from equal_budget_analysis import analysis_task
from models import benchmark_cases

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--references',type=Path,required=True)
parser.add_argument('--jobs',type=int,default=4)
args=parser.parse_args();out=args.out.resolve()
while True:
    p=out/'propagation_progress.json'
    if p.exists():
        progress=json.loads(p.read_text())
        if progress['failed']:raise RuntimeError('Propagation failure requires review')
        if progress['completed']==2160:break
    time.sleep(5)
config=json.loads((out/'protocol.json').read_text())
tasks=[dict(model=m,repeat=r,out=str(out),references=str(args.references.resolve()),config=config)
       for m in benchmark_cases() for r in range(config['repeats'])]
run_parallel(tasks,analysis_task,args.jobs,out,'analysis_finish')
# watch_equal_budget_analysis.py is the sole writer of the global summary.
