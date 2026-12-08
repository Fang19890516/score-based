#!/usr/bin/env python3
"""Use one free core to report immutable, completed case/repeat checkpoints."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import time
from equal_budget_study import auxiliary_count, cache_path, pf_counts, write_json
from equal_budget_analysis import analysis_task, summarize
from models import benchmark_cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--references',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();models=benchmark_cases()
    config=json.loads((out/'protocol.json').read_text())
    tasks=[dict(model=m,repeat=r,out=str(out),references=str(args.references.resolve()),config=config)
           for m in models for r in range(config['repeats'])]
    pending=list(tasks);completed=[];started=time.monotonic()
    while pending:
        progressed=False
        for task in list(pending):
            m,r=task['model'],task['repeat']
            required=[cache_path(out,m,r,method,N) for method,counts in
                      (('conventional',config['budgets']),('peak_tail',pf_counts(config)),
                       ('auxiliary',[auxiliary_count(config)])) for N in counts]
            if not all(p.exists() for p in required):continue
            result=analysis_task(task);pending.remove(task);completed.append(result);progressed=True
            print(json.dumps(dict(stage='watch_analysis',done=len(completed),total=len(tasks),**result)),flush=True)
            write_json(out/'analysis_watch_progress.json',dict(completed=len(completed),total=len(tasks),
                failed=0,elapsed_seconds=time.monotonic()-started))
        if not progressed:time.sleep(5)
    summarize(models,out,config)


if __name__=='__main__':main()
