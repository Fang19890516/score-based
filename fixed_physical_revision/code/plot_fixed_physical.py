"""Figures and a numerical report for the complete fixed-physical-count study.

All plots use measured production records. A box is the observed min--max over
three independent, paired physical seeds, not an interquartile interval. All
three observations are shown. No configuration or seed is selected or omitted.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ["ou1d", "ou2d", "rayleigh", "bouc_wen"]
TITLES = {"ou1d": "1D OU", "ou2d": "2D OU", "rayleigh": "Rayleigh", "bouc_wen": "Bouc–Wen"}
CONFIGS = ["pf", "pt", "sipf_r20", "sipf_r50", "sipf_r80"]
LABELS = {"pf": "PF", "pt": "PT", "sipf_r20": "SIPF 20%", "sipf_r50": "SIPF 50%", "sipf_r80": "SIPF 80%"}
TICKS = ["PF", "PT", "20%", "50%", "80%"]
NIS = {"pf": 0, "pt": 0, "sipf_r20": 25000, "sipf_r50": 100000, "sipf_r80": 400000}
N_PHYSICAL = 100000
COLORS = {"pf": "#9CA7AE", "pt": "#65A997", "sipf_r20": "#C995BA",
          "sipf_r50": "#A75999", "sipf_r80": "#76386F"}
MARKERS = {"pf": "o", "pt": "^", "sipf_r20": "s", "sipf_r50": "D", "sipf_r80": "v"}
METRICS = ["E_p", "E_logp", "total_seconds"]
COMPONENTS = ["physical_propagation_seconds", "physical_kde_seconds",
              "auxiliary_propagation_seconds", "is_kde_seconds", "fusion_seconds"]
YLABELS = {"E_p": r"Relative PDF error, $E_p$", "E_logp": r"Log-PDF RMSE, $E_{\log p}$",
           "total_seconds": "Total method time (s)"}
JITTER = {0: -.145, 1: 0., 2: .145}


def require(test, message):
    if not test:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_checkpoint_metadata(relative):
    relative = Path(relative).with_suffix(".json")
    candidates = [ROOT/relative, ROOT/"provenance"/"source_records"/relative]
    path = next((path for path in candidates if path.is_file()), None)
    require(path is not None, f"Missing measured ensemble metadata: {relative}")
    return json.loads(path.read_text())


def load_records():
    csv_path = RESULTS / "fixed_physical_runs.csv"
    protocol_path = RESULTS / "fixed_physical_protocol.json"
    require(csv_path.is_file() and protocol_path.is_file(), "Production results are missing")
    protocol = json.loads(protocol_path.read_text())
    require(protocol.get("status") == "complete" and protocol.get("expected_records") == 60
            and protocol.get("completed_records") == 60, "Refusing to plot an incomplete 60-record production campaign")
    signature = protocol["signature"]
    require(signature.get("Nphysical") == N_PHYSICAL and signature.get("repeats") == 3
            and signature.get("case") == 0 and signature.get("configurations") == CONFIGS,
            "The prescribed fixed-physical-count experiment changed")
    require(signature.get("timing_shared_cost_amortized") is False
            and signature.get("timing_components") == COMPONENTS,
            "All five measured time components must be included without amortization")
    for name, expected in signature["source_hashes"].items():
        require(sha256(ROOT/"code"/name) == expected, f"Frozen numerical source changed: {name}")
    for model, expected in signature["reference_sha256"].items():
        require(sha256(ROOT/"data"/"references"/f"{model}_case00_reference.npz") == expected,
                f"Common density reference changed: {model}")
    frame = pd.read_csv(csv_path, float_precision="round_trip")
    required = {"model", "case", "repeat", "configuration", "method", "status", "Nphysical", "Nis", "Ntotal",
                "r_true", "physical_seed", "auxiliary_seed", "common_physical_id", "E_p", "E_logp",
                "density_file", "density_sha256", "request_hash", "total_seconds", *COMPONENTS}
    require(required <= set(frame), "Production CSV lacks required columns")
    expected_ids = {(model, repeat, config) for model in MODELS for repeat in range(3) for config in CONFIGS}
    identities = set(map(tuple, frame[["model", "repeat", "configuration"]].to_numpy()))
    require(len(frame) == 60 and len(identities) == 60 and identities == expected_ids,
            "The 60 predeclared configuration/seed identities are incomplete or duplicated")
    require((frame["case"] == 0).all() and (frame.Nphysical == N_PHYSICAL).all(),
            "All models must use case 00 and exactly 100000 physical particles")
    require(set(frame.status) <= {"complete", "failed"}, "Unknown production status")
    raw_paths = list((RESULTS/"runs").glob("*.json"))
    require(len(raw_paths) == 60, "Exactly 60 raw production JSON records are required")
    raw_records = [json.loads(path.read_text()) for path in raw_paths]
    raw = {(r["model"], int(r["repeat"]), r["configuration"]): r for r in raw_records}
    require(set(raw) == expected_ids, "Raw results differ from the production CSV")
    references = {}
    for model in MODELS:
        with np.load(ROOT/"data"/"references"/f"{model}_case00_reference.npz", allow_pickle=False) as archive:
            references[model] = np.array(archive["density"], float)
    diagnostics, verified = [], 0
    checkpoint_cache = {}
    for row in frame.to_dict(orient="records"):
        config = row["configuration"]
        M = NIS[config]
        require(int(row["Nis"]) == M and int(row["Ntotal"]) == N_PHYSICAL+M
                and np.isclose(row["r_true"], M/(N_PHYSICAL+M), rtol=0, atol=1e-15),
                "An actual sample count or true importance-sampling fraction is wrong")
        require(row["method"] == ("SIPF" if M else config.upper()), "Method/configuration mismatch")
        record = raw[(row["model"], int(row["repeat"]), config)]
        require(record["request_hash"] == row["request_hash"] == fingerprint(record["request"])
                and record["request"]["protocol_hash"] == fingerprint(signature),
                "Original result requests do not match the frozen production protocol")
        require(record["status"] == row["status"], "CSV/raw status mismatch")
        if row["status"] != "complete":
            require(all(pd.isna(row[key]) for key in METRICS), "Failed attempts cannot receive completed errors or runtimes")
            diagnostics.append({"model": row["model"], "repeat": row["repeat"], "configuration": config,
                                "status": "failed", "error": record.get("error")})
            continue
        require(all(np.isfinite(row[key]) and row[key] > 0 for key in METRICS),
                "Successful errors and total method times must be finite and positive")
        require(all(np.isfinite(row[key]) and row[key] >= 0 for key in COMPONENTS)
                and np.isclose(row["total_seconds"], sum(row[key] for key in COMPONENTS), rtol=1e-12, atol=1e-9),
                "Total time does not include every measured component exactly once")
        with np.load(ROOT/row["density_file"], allow_pickle=False) as archive:
            density = np.array(archive["density"], float)
        require(hashlib.sha256(np.ascontiguousarray(density).tobytes()).hexdigest() == row["density_sha256"]
                == record["density_sha256"], "Saved reported density changed")
        reference = references[row["model"]]
        require(density.shape == reference.shape and np.isfinite(density).all() and np.all(density >= 0),
                "Density must occupy the entire common reporting grid")
        active = reference >= 1e-6*reference.max()
        floor = 1e-12*reference.max()
        ep = np.sqrt(np.sum((density-reference)**2)/np.sum(reference**2))
        elog = np.sqrt(np.mean((np.log(np.maximum(density[active],floor))-
                               np.log(np.maximum(reference[active],floor)))**2))
        require(np.isclose(ep,row["E_p"],rtol=1e-12,atol=1e-12)
                and np.isclose(elog,row["E_logp"],rtol=1e-12,atol=1e-12),
                "Full-common-domain recomputed errors differ from recorded values")
        require(int(active.sum()) == int(row["active_cells"]), "Reference-active mask changed")
        metadata_path = record["physical_cache"]
        if metadata_path not in checkpoint_cache:
            checkpoint_cache[metadata_path] = read_checkpoint_metadata(metadata_path)
        physical = checkpoint_cache[metadata_path]
        require(physical["request_hash"] == record["common_physical_id"] == row["common_physical_id"]
                and physical["metadata"]["Nphysical"] == N_PHYSICAL
                and physical["metadata"]["seed"] == int(row["physical_seed"]),
                "Physical ensemble identity/count/seed mismatch")
        if M:
            require(int(row["auxiliary_seed"]) == int(row["physical_seed"])+2000000+M,
                    "Auxiliary ensemble seed does not follow the independent prescribed rule")
            metadata_path = record["auxiliary_cache"]
            if metadata_path not in checkpoint_cache:
                checkpoint_cache[metadata_path] = read_checkpoint_metadata(metadata_path)
            auxiliary = checkpoint_cache[metadata_path]
            require(auxiliary["request_hash"] == record["auxiliary_id"] == row["auxiliary_id"]
                    and auxiliary["metadata"]["Nis"] == M
                    and auxiliary["metadata"]["seed"] == int(row["auxiliary_seed"]),
                    "Actual auxiliary ensemble identity/count/seed mismatch")
            require(record["engine_metadata"]["Nphysical"] == N_PHYSICAL
                    and record["engine_metadata"]["Nis"] == M
                    and record["engine_metadata"]["reporting_density_normalized"] is True,
                    "Fused reporting metadata does not match this actual allocation")
            require(np.isclose(row["ess_fraction"],row["ess"]/M,rtol=1e-10,atol=1e-12)
                    and np.isfinite(row["ess"]) and 0 < row["ess"] <= M*(1+1e-10),
                    "Importance-sampling ESS diagnostics are inconsistent")
            for key in COMPONENTS:
                expected_time = physical["timings"][key]+auxiliary["timings"][key]
                if key == "fusion_seconds":
                    expected_time += row["fusion_seconds"]
                require(np.isclose(row[key],expected_time,rtol=1e-12,atol=1e-9),
                        "SIPF does not charge full physical and actual auxiliary work")
        verified += 1
        values = {key: record.get(key) for key in ["ess", "ess_fraction", "raw_weight_mean", "raw_weight_mean_se",
            "log_mean_weight", "log_raw_weight_mean_se", "max_normalized_weight", "clipped_paths", "clipped_weight_count",
            "nonfinite_paths", "support_clipped_count", "state_clipping", "likelihood_clipping", "nonfinite_logweights",
            "nonfinite_terminal_states", "weighted_density_mass", "fusion_calibration_bound_active", "fusion_log_alpha_bound"]}
        values.update(model=row["model"],repeat=int(row["repeat"]),configuration=config,Nphysical=N_PHYSICAL,Nis=M,
                      Ntotal=N_PHYSICAL+M,r_true=M/(N_PHYSICAL+M),status="complete",mass=float(row["mass"]),
                      reference_mass=float(row["reference_mass"]),active_zero_cells=int(row["active_zero_cells"]),
                      auxiliary_ESS=float(row["ess"])if M else None,
                      auxiliary_ESS_fraction=float(row["ess_fraction"])if M else None,
                      ess_interpretation="auxiliary IS weights"if M else"equal-weight physical particles; no IS ensemble")
        diagnostics.append(values)
    # The PT core is paired across all allocations and is charged in full each
    # time. PF and PT share an initial seed while using their distinct fields.
    pairings = []
    for model in MODELS:
        for repeat in range(3):
            block = frame[(frame.model == model)&(frame.repeat == repeat)]
            require(block.physical_seed.nunique() == 1, "Paired methods use different physical seeds")
            peak_tail = block[block.configuration != "pf"]
            require(peak_tail.common_physical_id.nunique() == 1,
                    "PT and SIPF do not share their exact physical core")
            for key in COMPONENTS[:2]:
                require(np.allclose(peak_tail[key],peak_tail[key].iloc[0],rtol=1e-12,atol=1e-9),
                        "The full common PT core cost was changed or prorated")
            pairings.append({"model":model,"repeat":repeat,"physical_seed":int(block.physical_seed.iloc[0]),
                             "common_pt_core_id":peak_tail.common_physical_id.iloc[0]})
    require(len({p["common_pt_core_id"] for p in pairings}) == 12,"Expected 12 distinct paired PT cores")
    auxiliary_rows = frame[frame.Nis>0]
    require(auxiliary_rows.auxiliary_id.nunique() == 36,"All 36 auxiliary ensembles must be independently executed")
    return frame,protocol,diagnostics,pairings,verified,csv_path,protocol_path


def summarize(frame):
    records=[]
    for model in MODELS:
        for config in CONFIGS:
            group=frame[(frame.model==model)&(frame.configuration==config)].sort_values("repeat")
            require(len(group)==3,"Each plotted configuration requires three seeds")
            complete=bool(group.status.eq("complete").all())
            record=dict(model=model,configuration=config,method="SIPF"if NIS[config]else config.upper(),
                        status="complete"if complete else"failed",successes=int(group.status.eq("complete").sum()),
                        Nphysical=N_PHYSICAL,Nis=NIS[config],Ntotal=N_PHYSICAL+NIS[config],
                        r_true=NIS[config]/(N_PHYSICAL+NIS[config]))
            for metric in METRICS:
                record[metric+"_values"]=group[metric].tolist()if complete else[]
                record[metric+"_center"]=(float(group[metric].median())if metric=="total_seconds"else float(group[metric].mean()))if complete else None
                record[metric+"_min"]=float(group[metric].min())if complete else None
                record[metric+"_max"]=float(group[metric].max())if complete else None
            record["mass_mean"]=float(group.mass.mean())if complete else None
            for key in ["ess","ess_fraction","raw_weight_mean","raw_weight_mean_se","log_mean_weight","max_normalized_weight"]:
                valid=group[key].dropna()
                for label,function in [("median",pd.Series.median),("min",pd.Series.min),("max",pd.Series.max)]:
                    record[key+"_"+label]=float(function(valid))if len(valid)else None
            records.append(record)
    return records


def format_tick(value,_position=None):
    if .001<=value<10000:
        return f"{value:g}"
    power=int(math.floor(math.log10(value)+1e-12));mantissa=value/10.**power
    return rf"$10^{{{power}}}$"if math.isclose(mantissa,1.,rel_tol=1e-8)else rf"${mantissa:g}\times10^{{{power}}}$"


def logarithmic_axis(ax,axis,values):
    values=np.asarray(values,float)
    require(np.isfinite(values).all()and np.all(values>0),"Logarithmic plots require positive finite raw values")
    lo,hi=float(values.min()/1.35),float(values.max()*1.35)
    powers=range(math.floor(math.log10(lo))-1,math.ceil(math.log10(hi))+2)
    ticks=[10.**p for p in powers if lo<=10.**p<=hi]
    if len(ticks)<2:
        ticks=sorted(m*10.**p for p in powers for m in [1,1.2,1.5,2,3,5,7]if lo<=m*10.**p<=hi)
    if len(ticks)>5:
        indices=np.unique(np.rint(np.linspace(0,len(ticks)-1,5)).astype(int));ticks=[ticks[i]for i in indices]
    if axis=="x":
        kept=[]
        for value in ticks:
            if not kept or math.log(value/kept[-1])>=.16*math.log(hi/lo):kept.append(value)
        ticks=kept;ax.set_xscale("log");ax.set_xlim(lo,hi);target=ax.xaxis
    else:ax.set_yscale("log");ax.set_ylim(lo,hi);target=ax.yaxis
    target.set_major_locator(FixedLocator(ticks));target.set_major_formatter(FuncFormatter(format_tick))
    target.set_minor_locator(NullLocator())
    return[lo,hi]


def style():
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "font.size":6.7,"axes.labelsize":7.,"axes.titlesize":7.7,"xtick.labelsize":6.,"ytick.labelsize":6.1,
        "axes.linewidth":.65,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "mathtext.fontset":"dejavusans","savefig.facecolor":"white"})


def tidy(ax,letter):
    ax.spines[["top","right"]].set_visible(False);ax.spines[["left","bottom"]].set_color("#333333")
    ax.tick_params(direction="out",length=2.3,width=.65,pad=2.1);ax.grid(False)
    ax.text(-.18,1.04,letter,transform=ax.transAxes,fontsize=9,fontweight="bold",ha="left",va="bottom")


def header(fig):
    fig.text(.985,.984,r"Fixed physical ensemble: $N_{\rm phys}=100{,}000$; case 00; three paired seeds",
             ha="right",va="top",fontsize=6.6,color="#444444")
    fig.text(.985,.956,"Total paths: PF/PT 100,000; SIPF 20/50/80%: 125,000 / 200,000 / 500,000",
             ha="right",va="top",fontsize=6.0,color="#555555")


def save(fig,stem):
    FIGURES.mkdir(parents=True,exist_ok=True)
    for suffix in["pdf","svg","png"]:fig.savefig(FIGURES/f"{stem}.{suffix}",dpi=600)


def scatter_box_figure(frame,records):
    fig,axes=plt.subplots(3,4,figsize=(180/25.4,153/25.4),dpi=180)
    fig.subplots_adjust(left=.100,right=.985,bottom=.150,top=.895,wspace=.55,hspace=.44)
    header(fig);points=[];boxes=[];panels=[]
    for col,model in enumerate(MODELS):
        model_records=[r for r in records if r["model"]==model]
        for row,metric in enumerate(METRICS):
            ax=axes[row,col];letter=chr(ord('a')+row*4+col);tidy(ax,letter)
            values=[v for r in model_records if r["status"]=="complete"for v in r[metric+"_values"]]
            limits=logarithmic_axis(ax,"y",values)
            ax.set_xlim(-.6,4.6);ax.set_xticks(range(5),TICKS)
            ax.tick_params(axis="x",length=0,pad=4)
            if row==0:ax.set_title(TITLES[model],pad=8)
            if col==0:ax.set_ylabel(YLABELS[metric],labelpad=4)
            for index,config in enumerate(CONFIGS):
                record=next(r for r in model_records if r["configuration"]==config)
                if record["status"]!="complete":
                    ax.text(index,.95,f"{3-record['successes']}/3\nfailed",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=5.3,color="#67405F")
                    continue
                ymin,ymax=record[metric+"_min"],record[metric+"_max"]
                ax.add_patch(Rectangle((index-.29,ymin),.58,ymax-ymin,facecolor=COLORS[config],
                                       alpha=.34,edgecolor="#202020",linewidth=.65,zorder=2))
                center=record[metric+"_center"]
                ax.plot([index-.29,index+.29],[center,center],color="#202020",linewidth=.85,zorder=3)
                group=frame[(frame.model==model)&(frame.configuration==config)].sort_values("repeat")
                for observation in group.to_dict(orient="records"):
                    x=index+JITTER[int(observation["repeat"])];y=float(observation[metric])
                    ax.scatter([x],[y],s=10,facecolor=COLORS[config],edgecolor="#202020",linewidth=.4,zorder=4)
                    points.append(dict(panel=letter,model=model,configuration=config,repeat=int(observation["repeat"]),
                                       metric=metric,x=float(x),y=y))
                boxes.append(dict(panel=letter,model=model,configuration=config,metric=metric,
                                  lower=ymin,upper=ymax,center=center,center_definition="median"if metric=="total_seconds"else"mean"))
            panels.append(dict(panel=letter,model=model,metric=metric,y_scale="log",y_limits=limits))
    handles=[Patch(facecolor=COLORS[c],edgecolor="#202020",linewidth=.5,alpha=.55,label=LABELS[c])for c in CONFIGS]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.055),ncol=5,frameon=False,fontsize=6.5,
               handlelength=1.25,handletextpad=.4,columnspacing=1.2)
    fig.text(.54,.024,"Boxes: three-seed min–max; dots: every seed; bars: error means / time medians",
             ha="center",va="center",fontsize=6.0,color="#444444")
    fig.canvas.draw();save(fig,"Fixed_Physical_SIPF_Scatter_Boxes");plt.close(fig)
    completed=sum(r["status"]=="complete"for r in records)
    require(len(boxes)==3*completed and len(points)==9*completed,"Scatter box counts do not match all raw observations")
    return panels,boxes,points


def work_precision_figure(records):
    fig,axes=plt.subplots(2,4,figsize=(180/25.4,118/25.4),dpi=180)
    fig.subplots_adjust(left=.100,right=.985,bottom=.20,top=.88,wspace=.55,hspace=.43)
    header(fig);points=[];panels=[]
    for col,model in enumerate(MODELS):
        model_records=[r for r in records if r["model"]==model]
        valid=[r for r in model_records if r["status"]=="complete"]
        for row,metric in enumerate(METRICS[:2]):
            ax=axes[row,col];letter=chr(ord('a')+row*4+col);tidy(ax,letter)
            xlimits=logarithmic_axis(ax,"x",[r["total_seconds"+s]for r in valid for s in["_min","_max"]])
            ylimits=logarithmic_axis(ax,"y",[r[metric+s]for r in valid for s in["_min","_max"]])
            if row==0:ax.set_title(TITLES[model],pad=8)
            else:ax.set_xlabel("Total method time (s)",labelpad=4)
            if col==0:ax.set_ylabel(YLABELS[metric],labelpad=4)
            sipf=[r for r in model_records if r["configuration"].startswith("sipf")]
            ax.plot([r["total_seconds_center"]if r["status"]=="complete"else np.nan for r in sipf],
                    [r[metric+"_center"]if r["status"]=="complete"else np.nan for r in sipf],
                    color="#BCA0B8",linewidth=.7,zorder=1)
            for r in model_records:
                if r["status"]!="complete":continue
                config=r["configuration"];x=r["total_seconds_center"];y=r[metric+"_center"]
                xerr=np.maximum(0.,np.array([[x-r["total_seconds_min"]],[r["total_seconds_max"]-x]]))
                yerr=np.maximum(0.,np.array([[y-r[metric+"_min"]],[r[metric+"_max"]-y]]))
                ax.errorbar([x],[y],xerr=xerr,yerr=yerr,fmt=MARKERS[config],color=COLORS[config],
                            markersize=4.,markeredgecolor="#202020",markeredgewidth=.45,
                            elinewidth=.65,capsize=1.8,capthick=.65,zorder=3)
                points.append(dict(panel=letter,model=model,configuration=config,time_median=x,error_mean=y,
                                   time_range=[r["total_seconds_min"],r["total_seconds_max"]],
                                   error_range=[r[metric+"_min"],r[metric+"_max"]]))
            panels.append(dict(panel=letter,model=model,metric=metric,x_scale="log",y_scale="log",x_limits=xlimits,y_limits=ylimits))
    handles=[Line2D([0],[0],linestyle="none",marker=MARKERS[c],color=COLORS[c],markersize=4,
                    markeredgecolor="#202020",markeredgewidth=.45,label=LABELS[c])for c in CONFIGS]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.076),ncol=5,frameon=False,fontsize=6.5,
               handlelength=1.2,handletextpad=.4,columnspacing=1.2)
    fig.text(.54,.030,"Bars: three-seed min–max; SIPF time includes the full PT core and actual auxiliary count",
             ha="center",va="center",fontsize=6.0,color="#444444")
    fig.canvas.draw();save(fig,"Fixed_Physical_SIPF_Work_Precision");plt.close(fig)
    require(len(points)==2*sum(r["status"]=="complete"for r in records),"A work-precision configuration was omitted or duplicated")
    return panels,points


def paired_statistics(frame):
    rows=[]
    for model in MODELS:
        for config in CONFIGS[2:]:
            sipf=frame[(frame.model==model)&(frame.configuration==config)].set_index("repeat").sort_index()
            for baseline in["pf","pt"]:
                base=frame[(frame.model==model)&(frame.configuration==baseline)].set_index("repeat").sort_index()
                row=dict(model=model,configuration=config,baseline=baseline,Nphysical=N_PHYSICAL,Nis=NIS[config],
                         Ntotal=N_PHYSICAL+NIS[config],r_true=NIS[config]/(N_PHYSICAL+NIS[config]))
                if sipf.status.eq("complete").all()and base.status.eq("complete").all():
                    for metric in METRICS:
                        ratio=sipf[metric]/base[metric]
                        for label,function in[("median",pd.Series.median),("min",pd.Series.min),("max",pd.Series.max)]:
                            row[metric+"_paired_ratio_"+label]=float(function(ratio))
                        row[metric+"_paired_reduction_percent_median"]=float((100*(1-ratio)).median())
                rows.append(row)
    return rows


def number(value,precision=6):
    return "—"if value is None or pd.isna(value)else f"{value:.{precision}g}"


def write_report(frame,records,diagnostics,paired,protocol):
    flattened=[{key:value for key,value in r.items()if not key.endswith("_values")}for r in records]
    pd.DataFrame(flattened).to_csv(RESULTS/"fixed_physical_plot_summary.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(RESULTS/"fixed_physical_weight_mass_diagnostics.csv",index=False)
    pd.DataFrame(paired).to_csv(RESULTS/"fixed_physical_paired_comparisons.csv",index=False)
    lines=["# Fixed-physical-count PF/PT/SIPF comparison","",
        "Each of four baseline systems uses 100,000 physical particles and three paired physical seeds. "
        "PF and peak-tail PF (PT) propagate their own fields from the same seed. Each SIPF result reuses "
        "the exact PT physical ensemble and adds a separately executed controlled ensemble. The true IS "
        "fraction is r=N_IS/(N_phys+N_IS), rather than N_IS/N_phys.","",
        "| Configuration | Physical paths | Auxiliary IS paths | Total paths | True IS fraction |",
        "|---|---:|---:|---:|---:|"]
    for config in CONFIGS:
        M=NIS[config];lines.append(f"| {LABELS[config]} | 100,000 | {M:,} | {N_PHYSICAL+M:,} | {100*M/(N_PHYSICAL+M):g}% |")
    lines += ["","This comparison fixes the physical ensemble; total used-sample budgets differ. All allocations "
        "are shown. It does not rank methods at equal total sample cost or select an allocation using the observed results.","",
        "The plotted boxes span the three observed seed minima and maxima. They are not interquartile ranges "
        "or confidence intervals. All three observations are drawn with deterministic horizontal offsets. "
        "The central bar gives the mean error or median time. Vertical axes are logarithmic.","",
        "| System | Configuration | Mean PDF error | Mean log-PDF error | Median total time (s) | Mean PDF mass | Median ESS / N_IS |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {TITLES[r['model']]} | {LABELS[r['configuration']]} | {number(r['E_p_center'])} | "
                     f"{number(r['E_logp_center'])} | {number(r['total_seconds_center'])} | {number(r['mass_mean'])} | "
                     f"{number(r['ess_fraction_median']if r['Nis']else None)} |")
    lines += ["","The mean log-PDF error is lowest at the 80% allocation in the 2D OU, Rayleigh, and Bouc-Wen "
        "cases, and at 50% in the 1D OU case. All three allocations remain visible; no common optimum is inferred "
        "from these four cases. Conventional PF retains the smallest ordinary PDF error in both OU cases. "
        "The SIPF ordinary PDF errors are slightly smaller than PT for the two nonlinear cases.","",
        "| System | IS fraction | Median paired log-PDF error reduction vs PF | Median paired log-PDF error reduction vs PT | Median paired time / PT |",
        "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for config in CONFIGS[2:]:
            vs_pf=next(r for r in paired if r["model"]==model and r["configuration"]==config and r["baseline"]=="pf")
            vs_pt=next(r for r in paired if r["model"]==model and r["configuration"]==config and r["baseline"]=="pt")
            lines.append(f"| {TITLES[model]} | {100*NIS[config]/(N_PHYSICAL+NIS[config]):g}% | "
                         f"{number(vs_pf.get('E_logp_paired_reduction_percent_median'),5)}% | "
                         f"{number(vs_pt.get('E_logp_paired_reduction_percent_median'),5)}% | "
                         f"{number(vs_pt.get('total_seconds_paired_ratio_median'),5)} |")
    lines += ["","Paired comparisons are saved for every SIPF allocation against PF and PT. Each ratio is formed "
        "within a physical seed and then summarized across the three seeds. A reduction is 100(1-E_SIPF/E_baseline). "
        "Positive reductions denote smaller errors; negative reductions denote larger errors.","",
        "Total method time is the sum of directly measured physical propagation, terminal physical KDE, actual-count "
        "controlled propagation, likelihood normalization/weighted KDE, and fusion. Every SIPF allocation is charged "
        "the full measured PT-core cost. It is not prorated or amortized across allocations. The total is a sum of "
        "measured components, not a separate fresh end-to-end simultaneous execution. Checkpoint serialization, "
        "reference generation, error evaluation, JIT warm-up, and plotting are excluded by the frozen protocol.","",
        "Both errors are independently recomputed from every saved density on the complete common reporting grid. "
        "PDF error is the relative L2 error over all reporting cells. Log-PDF RMSE uses the same reference-active "
        "cells p_ref >= 10^-6 max(p_ref), with density floor 10^-12 max(p_ref), for every method. No method-specific "
        "coverage mask is used. The unchanged SIPF fusion explicitly normalizes its final blend; PF/PT terminal "
        "KDEs are reported directly. This estimator difference is retained and disclosed.","",
        "Weight/mass diagnostics retain every seed: ESS and ESS fraction, raw likelihood-ratio mean and its "
        "standard error, maximum normalized weight, zero-density cells, clipping/nonfinite counters, and "
        "overlap-calibration-bound activation. These diagnostics are not used to omit unfavorable runs. "
        "There are only four baseline parameter cases, one per system, so this experiment does not reproduce "
        "the earlier 48-parameter-case allocation study. Time step is the prescribed 0.01; no formal time-convergence "
        "claim is made.",""]
    auxiliary=pd.DataFrame(diagnostics)
    auxiliary=auxiliary[(auxiliary.Nis>0)&(auxiliary.status=="complete")]
    if len(auxiliary):
        flags=auxiliary.fusion_calibration_bound_active.eq(True).sum()
        lines += [f"Across the 36 auxiliary runs, ESS/N_IS ranges from {auxiliary.auxiliary_ESS_fraction.min():.6g} "
                  f"to {auxiliary.auxiliary_ESS_fraction.max():.6g}. Raw likelihood-ratio means range from "
                  f"{auxiliary.raw_weight_mean.min():.6g} to {auxiliary.raw_weight_mean.max():.6g}. "
                  f"The overlap-calibration bound is active in {flags} of 36 runs. PF/PT have no auxiliary "
                  "ESS; any equal-weight physical ESS retained in raw engine diagnostics is distinguished from it.",""]
    (RESULTS/"fixed_physical_plot_report.md").write_text("\n".join(lines))


def main():
    frame,protocol,diagnostics,pairings,verified,csv_path,protocol_path=load_records()
    records=summarize(frame);style()
    scatter_panels,boxes,raw_points=scatter_box_figure(frame,records)
    precision_panels,precision_points=work_precision_figure(records)
    paired=paired_statistics(frame);write_report(frame,records,diagnostics,paired,protocol)
    caption=("PF, peak-tail PF (PT), and SIPF with a fixed physical ensemble of 100,000 particles. Columns show "
        "the 1D OU, 2D OU, Rayleigh, and Bouc-Wen baseline systems. Rows give relative terminal PDF error, "
        "reference-active-domain log-PDF RMSE, and total method time. The last three groups are SIPF with true "
        "IS fractions of 20%, 50%, and 80%, requiring 25,000, 100,000, and 400,000 additional controlled paths. "
        "Thus total counts are 125,000, 200,000, and 500,000 for SIPF, compared with 100,000 for PF/PT. Boxes "
        "span the observed minima and maxima over three paired physical seeds; all individual observations "
        "are shown. Central bars give error means and time medians. Boxes are neither quartile intervals nor "
        "confidence intervals. Vertical axes are logarithmic. SIPF time sums measured full PT-core, actual-count "
        "auxiliary, weighted-KDE, and fusion costs without amortizing the shared core. The unchanged SIPF fusion "
        "normalizes its final reporting blend. All prescribed configurations are retained.")
    manifest=dict(source_records=len(frame),independent_physical_seed_blocks=len(pairings),
        distinct_physical_ensembles=24,distinct_auxiliary_ensembles=36,physical_count=N_PHYSICAL,
        allocations={c:dict(Nis=NIS[c],Ntotal=N_PHYSICAL+NIS[c],r_true=NIS[c]/(N_PHYSICAL+NIS[c]))for c in CONFIGS},
        source_hashes={str(csv_path.relative_to(ROOT)):sha256(csv_path),str(protocol_path.relative_to(ROOT)):sha256(protocol_path),
                       "code/plot_fixed_physical.py":sha256(__file__)},
        all_configurations_retained=True,statistics=dict(box="three-seed observed min-max",error_center="mean",time_center="median"),
        scatter_figure=dict(size_mm=[180,153],panels=scatter_panels,boxes=boxes,raw_points=raw_points),
        work_precision_figure=dict(size_mm=[180,118],panels=precision_panels,points=precision_points),
        paired_pt_cores=pairings,summary=records,caption=caption,
        work_precision_caption="Work-precision comparison for the same fixed-physical-count experiment. Markers give error means and median component-summed total times; bars span three paired-seed ranges. Symbols and colors identify the five configurations. Lines connect the three SIPF allocations in increasing IS fraction. Both axes are logarithmic; the full PT core is charged to each SIPF allocation.")
    (RESULTS/"fixed_physical_figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    tex_caption=lambda text:text.replace("%",r"\%")
    (RESULTS/"fixed_physical_captions.tex").write_text(
        "% Scatter-box figure caption\n\\caption{"+tex_caption(caption)+"}\n\\label{fig:fixed_physical_scatter}\n\n"
        "% Work-precision figure caption\n\\caption{"+tex_caption(manifest["work_precision_caption"])+"}\n\\label{fig:fixed_physical_work_precision}\n")
    validation=dict(all_60_prescribed_identities=True,frozen_sources_and_references_verified=True,
        physical_counts_and_true_is_fractions_verified=True,paired_pt_core_ids_and_unamortized_costs_verified=True,
        independently_executed_auxiliary_ids=36,saved_density_hashes_verified=True,
        full_common_domain_errors_recomputed=verified,full_component_time_sums_verified=True,
        scatter_panels=len(scatter_panels),range_boxes=len(boxes),individual_seed_points=len(raw_points),
        work_precision_panels=len(precision_panels),work_precision_points=len(precision_points),
        boxes_are_observed_seed_ranges_not_quartiles=True)
    (RESULTS/"fixed_physical_plot_validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(json.dumps(validation))


if __name__=="__main__":main()
