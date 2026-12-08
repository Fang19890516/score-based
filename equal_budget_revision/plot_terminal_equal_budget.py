#!/usr/bin/env python3
"""Draw terminal SIPF density/error heatmaps from executed representative PDFs.

No SDE trajectories or synthetic result fields are generated. Bouc-Wen heatmaps
are p_xv marginals, obtained by integrating the full joint density over h before
computing errors. All logs are natural, with floor=1e-12*reference peak and a
common reference active mask p_ref>=1e-6*reference peak, as in analysis_tools.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import MaxNLocator,ScalarFormatter
import numpy as np

MM=1/25.4
PINNED_COMMIT='171b12bdc68bd4b5140ec0bfe8919cd39491c676'

def configure():
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':7,
        'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':6,'ytick.labelsize':6,
        'axes.linewidth':.55,'axes.grid':False,'axes.spines.top':False,
        'axes.spines.right':False,'xtick.direction':'out','ytick.direction':'out',
        'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2,
        'ytick.major.size':2,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'mathtext.fontset':'dejavusans','figure.facecolor':'white','axes.facecolor':'white'})

def edges(a):
    a=np.asarray(a,float)
    if a.ndim!=1 or len(a)<2 or not np.all(np.diff(a)>0):
        raise ValueError('Expected increasing cell-centre axis')
    return np.r_[a[0]-.5*(a[1]-a[0]),.5*(a[:-1]+a[1:]),a[-1]+.5*(a[-1]-a[-2])]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read_terminal(path,model,references=None):
    with np.load(path,allow_pickle=False) as d:
        metadata=json.loads(str(d['model_json']))
        allocation=json.loads(str(d['allocation_json']))
        expected=dict(budget=100000,is_fraction=.5,Npf=50000,Nis=50000)
        if allocation!=expected:raise ValueError(f'Wrong selected allocation: {path}')
        if metadata['id']!=model or metadata['case']!=0 or metadata['Npf']!=50000 or metadata['Nis']!=50000 or metadata['Ntotal']!=100000:
            raise ValueError('Expected selected baseline case 00 with 50k PT and 50k IS')
        for j,((lo,hi),n) in enumerate(zip(metadata['evaluation_domain'],metadata['evaluation_grid'])):
            cell_edges=np.linspace(lo,hi,n+1)
            centers=(cell_edges[:-1]+cell_edges[1:])/2
            if not np.array_equal(d[f'axis{j}'],centers):raise ValueError('Noncanonical evaluation grid')
        t=np.asarray(d['times'],float)
        if not np.array_equal(t,[metadata['T']]):raise ValueError('Expected a terminal-only representative')
        x=np.asarray(d['axis0'],float);v=np.asarray(d['axis1'],float)
        ref=np.asarray(d['reference'][-1],float)
        num=np.asarray(d['sipf'][-1],float)
        reference_verification=None
        if references is not None:
            source=Path(references)/f'{model}_case00.npz'
            with np.load(source,allow_pickle=False) as z:
                reference_metadata=json.loads(str(z['meta']))
                if reference_metadata['reference_N']!=1000000:raise ValueError('Expected one million reference paths')
                if not np.array_equal(ref,z['reference']):raise ValueError('Representative reference differs from prepared million-path KDE')
            reference_verification=dict(path=str(source.resolve()),sha256=sha256(source),reference_N=1000000)
        if model=='bouc_wen':
            h=np.asarray(d['axis2'],float)
            weights=np.diff(edges(h))
            ref=np.tensordot(ref,weights,axes=([-1],[0]))
            num=np.tensordot(num,weights,axes=([-1],[0]))
    if ref.shape!=(len(x),len(v)) or num.shape!=ref.shape:
        raise ValueError(f'Incompatible PDF shapes for {model}')
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(num)):
        raise ValueError(f'Non-finite density for {model}')
    if ref.min()<0 or num.min()<0:raise ValueError('Negative density')
    peak=float(ref.max());floor=1e-12*peak
    active=ref>=1e-6*peak
    logerror=np.log(np.maximum(num,floor))-np.log(np.maximum(ref,floor))
    absolute=np.abs(num-ref)
    # Shared crop contains both reference and SIPF active regions, so visible
    # spurious SIPF structures cannot be omitted by a reference-only crop.
    visible=active|(num>=1e-6*peak)
    ii=np.flatnonzero(visible.any(axis=1));jj=np.flatnonzero(visible.any(axis=0))
    sx=slice(max(0,ii[0]-2),min(len(x),ii[-1]+3))
    sv=slice(max(0,jj[0]-2),min(len(v),jj[-1]+3))
    wx=np.diff(edges(x));wv=np.diff(edges(v));dv=wx[:,None]*wv[None,:]
    peak_ref=np.unravel_index(np.argmax(ref),ref.shape)
    peak_num=np.unravel_index(np.argmax(num),num.shape)
    peak_abs=np.unravel_index(np.argmax(absolute),absolute.shape)
    low=np.unravel_index(np.argmin(np.where(active,logerror,np.inf)),logerror.shape)
    high=np.unravel_index(np.argmax(np.where(active,logerror,-np.inf)),logerror.shape)
    xy=lambda index:[float(x[index[0]]),float(v[index[1]])]
    stats=dict(model=model,time=float(t[-1]),reference_peak=peak,log_floor=floor,
        allocation=allocation,reference_verification=reference_verification,
        reference_peak_coordinates=xy(peak_ref),sipf_peak_coordinates=xy(peak_num),
        absolute_max_coordinates=xy(peak_abs),absolute_max_reference_relative_density=float(ref[peak_abs]/peak),
        log_min_coordinates=xy(low),log_min_reference_relative_density=float(ref[low]/peak),
        log_max_coordinates=xy(high),log_max_reference_relative_density=float(ref[high]/peak),
        integrated_absolute_error=float(np.sum(absolute*dv)),
        core_absolute_error_fraction=float(np.sum((absolute*dv)[ref>=.01*peak])/np.sum(absolute*dv)),
        reference_mass=float(np.sum(ref*dv)),sipf_mass=float(np.sum(num*dv)),
        full_field_absolute_max=float(absolute.max()),
        log_error_min=float(logerror[active].min()),log_error_max=float(logerror[active].max()),
        active_log_RMSE=float(np.sqrt(np.mean(logerror[active]**2))),
        active_grid_cells=int(active.sum()),total_grid_cells=int(ref.size),
        display_x=[float(x[sx][0]),float(x[sx][-1])],
        display_v=[float(v[sv][0]),float(v[sv][-1])],
        full_shape=list(ref.shape),marginal_over_h=model=='bouc_wen',
        source_path=str(path.resolve()),source_sha256=sha256(path))
    return dict(x=x[sx],v=v[sv],reference=ref[sx,sv],sipf=num[sx,sv],
        absolute=absolute[sx,sv],log_error=logerror[sx,sv],active=active[sx,sv],
        time=float(t[-1]),stats=stats)

def make_figure(rows,out):
    fig=plt.figure(figsize=(183*MM,132*MM))
    left=.075;width=.196;gap=.035
    row_y=[.615,.160];height=.265
    cbar_y=[.545,.090];cbar_h=.014
    heads=['Reference PDF','SIPF PDF','Absolute PDF error','Signed log-PDF error']
    div=LinearSegmentedColormap.from_list('blue_white_vermilion',
                  ['#0072B2','#FFFFFF','#D55E00'],N=256)
    div.set_bad('#D9D9D9')
    field_save={}
    for r,(model,data) in enumerate(rows):
        x=data['x'];v=data['v'];ref=data['reference'];num=data['sipf']
        vmax=max(float(ref.max()),float(num.max()))
        emax=max(float(data['absolute'].max()),np.finfo(float).tiny)
        logmax=max(float(np.max(np.abs(data['log_error'][data['active']]))),1e-12)
        data['stats']['display_log_colour_limit']=logmax
        data['stats']['display_pdf_colour_limit']=vmax
        data['stats']['display_absolute_colour_limit']=emax
        arrays=[ref,num,data['absolute'],np.ma.masked_where(~data['active'],data['log_error'])]
        artists=[]
        for col,a in enumerate(arrays):
            ax=fig.add_axes([left+col*(width+gap),row_y[r],width,height])
            kws=dict(cmap='cividis',vmin=0,vmax=vmax)
            if col==2:kws=dict(cmap='magma',vmin=0,vmax=emax)
            if col==3:kws=dict(cmap=div,norm=TwoSlopeNorm(vmin=-logmax,vcenter=0,vmax=logmax))
            im=ax.pcolormesh(edges(x),edges(v),a.T,shading='flat',rasterized=True,**kws)
            artists.append(im)
            ax.set_xlim(edges(x)[0],edges(x)[-1]);ax.set_ylim(edges(v)[0],edges(v)[-1])
            ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.set_xlabel('$x$',labelpad=1)
            if col==0:ax.set_ylabel('$v$',labelpad=1)
            else:ax.tick_params(axis='y',labelleft=False)
            ax.text(-.15,1.06,chr(97+r*4+col),transform=ax.transAxes,
                    fontsize=8,fontweight='bold',va='bottom')
            if r==0:ax.set_title(heads[col],pad=8,fontsize=6.8)
        # Horizontal bars avoid squeezing the four heatmaps at publication width.
        caxes=[fig.add_axes([left,cbar_y[r],width*2+gap,cbar_h]),
               fig.add_axes([left+2*(width+gap),cbar_y[r],width,cbar_h]),
               fig.add_axes([left+3*(width+gap),cbar_y[r],width,cbar_h])]
        for k,(a,cax) in enumerate(zip([artists[0],artists[2],artists[3]],caxes)):
            cb=fig.colorbar(a,cax=cax,orientation='horizontal')
            cb.ax.tick_params(labelsize=5.7,width=.5,length=1.8,pad=1)
            if k<2:
                cb.locator=MaxNLocator(3)
                cb.formatter=ScalarFormatter(useMathText=True)
                cb.formatter.set_powerlimits((-2,2));cb.update_ticks()
            else:cb.set_ticks([-logmax,0,logmax],labels=[f'{-logmax:.2g}','0',f'{logmax:.2g}'])
            cb.outline.set_linewidth(.4)
        title=(rf'Rayleigh: joint $p(x,v,T)$, $T={data["time"]:g}$'
               if model=='rayleigh' else rf'Bouc–Wen: marginal $p_{{xv}}(x,v,T)$, $T={data["time"]:g}$')
        fig.text(left,row_y[r]+height+(.080 if r==0 else .055),title,
                 ha='left',va='center',fontsize=7)
        for key in ('x','v','reference','sipf','absolute','log_error','active'):
            field_save[f'{model}_{key}']=data[key]
    fig.text(.5,.995,r'Equal budget $B=100{,}000$; SIPF: $50{,}000$ PT + $50{,}000$ IS; reference: $10^6$ MCS–KDE paths',
             ha='center',va='top',fontsize=6.5)
    fig.text(.5,.015,r'Log error: $\ln p_{\mathrm{SIPF}}-\ln p_{\mathrm{ref}}$; grey cells lie outside the reference-active mask.',
             ha='center',va='bottom',fontsize=6)
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'fig_terminal_equal_budget.{ext}',dpi=450,facecolor='white')
    plt.close(fig)
    np.savez_compressed(out/'terminal_equal_budget_fields.npz',**field_save)
    manifest=dict(source_commit=PINNED_COMMIT,selected_budget=100000,selected_IS_fraction=.5,physical_PT_count=50000,IS_count=50000,reference_trajectory_count=1_000_000,
        spatial_selection='baseline case 0, repeat 0, terminal time',
        reference_role='reference only; no ordinary MCS estimator plotted',
        log_definition='natural log; floor=1e-12*reference peak; active=reference>=1e-6*reference peak',
        log_colour_limits='symmetric full maximum absolute active-cell discrepancy; no colour clipping',
        display_crop='union of reference and SIPF >=1e-6 reference peak, plus two grid cells',
        density_order='ij; pcolormesh receives field.T with reconstructed cell edges',
        bouc_wen='p_xv marginal; integrate over h with cell widths before error/log computation',
        rows=[d['stats'] for _,d in rows],size_mm=[183,132],body_font='Liberation Sans',
        rasterization='only numerical heatmap pixels rasterized; axes, labels and bars editable')
    (out/'terminal_equal_budget_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--representatives',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--references',type=Path,help='Optional prepared million-path reference fields for exact source verification')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);configure()
    rows=[(m,read_terminal(args.representatives/f'{m}_B100000_r50.npz',m,args.references))
           for m in ('rayleigh','bouc_wen')]
    manifest=make_figure(rows,args.out)
    caption=('Terminal nonlinear reconstruction at the globally selected equal-used-sample allocation B=100,000 and IS fraction 50%. '
        'SIPF uses 50,000 physical PT particles and 50,000 IS paths. The baseline parameter case (case 00), repeat 0, is shown for each model. '
        'Top: Rayleigh joint density p(x,v,T) at T=3. Bottom: Bouc-Wen marginal p_xv(x,v,T) at T=2, obtained by integrating the full three-dimensional density over h. '
        'Columns show the independent million-path MCS-KDE reference, SIPF, absolute density error and signed natural-log discrepancy. '
        'The reference and SIPF share a density color scale within each row. Log errors use a peak-relative floor 1e-12 and the reference-active region p_ref>=1e-6 times its peak; grey cells are inactive. '
        'Bouc-Wen errors and active masks are computed after marginalization. Symmetric log color limits include all active-cell extrema without clipping. '
        'Displayed domains include the union of reference and SIPF active regions, padded by two cells; crop details and full-grid statistics are in the manifest. '
        'These representative spatial fields complement the full-joint, twelve-case error distributions in the boxplot figure.')
    (args.out/'terminal_equal_budget_caption.txt').write_text(caption+'\n')
    print(json.dumps(manifest['rows'],indent=2))

if __name__=='__main__':main()
