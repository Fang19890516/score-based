"""Reuse the verified million-path nonlinear references on fixed reporting grids."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,concurrent.futures as cf,hashlib,json,time
from pathlib import Path
import numpy as np
from models import benchmark_cases
from analysis_tools import make_grid,reference_bundle

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def work(task):
    model,rawdir,outdir=task
    out=Path(outdir)/(model['name']+'.npz');raw=Path(rawdir)/(model['name']+'.npz')
    if out.exists():
        with np.load(out,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            assert meta['reference_N']==1_000_000 and meta['physical_model']==model
        return dict(model=model['name'],status='cached')
    started=time.perf_counter()
    with np.load(raw,allow_pickle=False) as z:
        original=json.loads(str(z['meta']))
        assert original['request']['N']==1_000_000
        assert original['request']['dt']==.0025
        assert original['metadata']['controlled'] is False
        assert float(z['times'][-1])==model['T']
        previous=original['request']['model']
        for key in ('id','case','params','dim','T','initial_mean','initial_std','evaluation_domain','evaluation_grid'):
            assert previous[key]==model[key],key
        points=np.asarray(z['snapshots'][-1],dtype=float)
    assert points.shape==(1_000_000,model['dim'])
    grid=make_grid(model);result=reference_bundle(points,grid,blocks=8)
    meta=dict(physical_model=model,reference_N=1_000_000,reference_dt=.0025,
        source_reference_meta=original,source_reference_sha256=sha256(raw),
        diagnostics=result['diagnostics'],source_commit='17aa4cb3924a63940a957a7d53e96409106a8996',
        reconstruction='original full-covariance KDE; common full-sample fit for 8 reference blocks')
    arrays=dict(reference=result['density'],tail_mask=result['tail_mask'],
                relative_se=result['relative_se'],meta=np.asarray(json.dumps(meta)))
    arrays.update({f'axis{k}':axis for k,axis in enumerate(grid.centers)})
    temp=out.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(out)
    return dict(model=model['name'],status='complete',seconds=time.perf_counter()-started,
                mass=result['diagnostics']['reference_mass'],reference_N=1_000_000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    tasks=[(m,str(args.raw),str(args.out)) for m in benchmark_cases() if m['id'] in ('rayleigh','bouc_wen')]
    records=[]
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for future in cf.as_completed([pool.submit(work,x) for x in tasks]):
            record=future.result();records.append(record);print(json.dumps(record),flush=True)
    (args.out/'reference_preparation_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Prepared',len(records),'million-path reference fields',flush=True)

if __name__=='__main__':main()
