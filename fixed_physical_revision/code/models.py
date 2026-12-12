"""Predeclared benchmark parameters for the Section 2 two-branch SIPF study.

These are a new reproducible experiment, not a transcription of unprovided
parameter arrays from the old manuscript. All quantities are nondimensional.
Noise convention: D=G G.T; the active PF correction is -0.5*sigma**2*score.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

MODEL_ORDER = ('ou1d', 'ou2d', 'rayleigh', 'bouc_wen')
METHODS = ('conventional', 'peak_tail', 'sipf', 'mcs', 'is_only')

def benchmark_cases():
    all_cases = []
    for lam, sigma in itertools.product((.3, .5, .8), (.15, .2, .25, .3)):
        all_cases.append(dict(id='ou1d', dim=1, params={'lambda':lam, 'sigma':sigma},
            T=10., initial_mean=[0.], initial_std=[.1], Npf=10000, Nis=50000,
            score_grid=401, evaluation_domain=[[-2.,2.]], evaluation_grid=[801],
            fusion_thresholds=[.1,.001]))
    for K, C, sigma in itertools.product((.8,1.2), (.35,.7), (.15,.25,.35)):
        all_cases.append(dict(id='ou2d', dim=2, params={'K':K,'C':C,'sigma':sigma},
            T=8., initial_mean=[0.,0.], initial_std=[.1,.1], Npf=30000, Nis=50000,
            score_grid=129, evaluation_domain=[[-3.,3.],[-3.,3.]], evaluation_grid=[161,161],
            fusion_thresholds=[.1,.002]))
    ray_base = dict(omega=1.1,zeta=.5,epsilon=1.,D=.5)
    ray_changes = [{}, {'omega':.9}, {'omega':1.3}, {'zeta':.35}, {'zeta':.65},
        {'epsilon':.75}, {'epsilon':1.25}, {'D':.3}, {'D':.7},
        {'zeta':.35,'epsilon':1.25,'D':.7}, {'omega':1.3,'zeta':.35},
        {'omega':.9,'zeta':.65,'epsilon':.75,'D':.3}]
    for changes in ray_changes:
        all_cases.append(dict(id='rayleigh',dim=2,params=ray_base|changes,T=3.,
            initial_mean=[0.,0.],initial_std=[.18,.18],Npf=30000,Nis=50000,
            score_grid=129,evaluation_domain=[[-4.,4.],[-4.,4.]],evaluation_grid=[161,161],
            fusion_thresholds=[.02,.002]))
    bw_base=dict(m=1.,c=.6,k=1.,alpha=.35,A=1.,beta=.5,gamma=.5,n=2.,Dv=.08)
    bw_changes=[{}, {'c':.4}, {'c':.8}, {'k':.8}, {'k':1.2}, {'A':.8}, {'A':1.2},
        {'Dv':.04}, {'Dv':.12}, {'beta':.4,'gamma':.6}, {'beta':.6,'gamma':.4},
        {'c':.4,'k':1.2,'A':1.2,'beta':.6,'gamma':.4,'Dv':.12}]
    for j,changes in enumerate(bw_changes):
        all_cases.append(dict(id='bouc_wen',dim=3,params=bw_base|changes,T=2.,
            initial_mean=[0.,0.,0.],initial_std=[.24,.24,.24] if j==11 else [.18,.18,.18],
            Npf=30000,Nis=50000,score_grid=65,
            evaluation_domain=[[-2.5,2.5],[-3.,3.],[-2.,2.]],evaluation_grid=[81,101,81],
            fusion_thresholds=[.05,.001]))
    for key in MODEL_ORDER:
        group=[x for x in all_cases if x['id']==key]
        for index,model in enumerate(group):
            model['case']=index
            model['name']=f'{key}_case{index:02d}'
            model['Ntotal']=model['Npf']+model['Nis']
    return all_cases

def get_case(model_id,case=0):
    return copy.deepcopy(next(x for x in benchmark_cases() if x['id']==model_id and x['case']==case))

def drift(points,model):
    x=np.asarray(points,dtype=float)
    p=model['params']; key=model['id']; out=np.empty_like(x)
    if key=='ou1d':
        out[:,0]=-p['lambda']*x[:,0]
        return out
    xx,v=x[:,0],x[:,1]
    out[:,0]=v
    if key=='ou2d':
        out[:,1]=-p['K']*xx-p['C']*v
    elif key=='rayleigh':
        out[:,1]=-2*p['zeta']*p['omega']*v-p['omega']**2*xx+p['epsilon']*(1-v*v)*v
    elif key=='bouc_wen':
        h=x[:,2]
        out[:,1]=(-p['c']*v-p['k']*xx-p['alpha']*h)/p['m']
        out[:,2]=p['A']*v-p['beta']*np.abs(v)*np.abs(h)**(p['n']-1)*h-p['gamma']*v*np.abs(h)**p['n']
    else:
        raise ValueError(key)
    return out

def noise_amplitude(model):
    p=model['params']
    if model['id'] in ('ou1d','ou2d'): return p['sigma']
    return np.sqrt(2*(p['D'] if model['id']=='rayleigh' else p['Dv']))

def reporting_times(model):
    T=model['T']
    return [T/4,T/2,T] if model['case']==0 else [T]


