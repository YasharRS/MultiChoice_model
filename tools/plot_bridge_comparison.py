"""Static scientific figures from saved CPU/verified GPU comparisons; no simulations."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot(run_root,calibration=None,test=None):
    root=Path(run_root);out=root/"figures";out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    files=[];sources={}
    def finish(fig,name,note):
        fig.text(.5,.012,note,ha="center",fontsize=9,color="#475569",wrap=True)
        fig.tight_layout(rect=(0,.045,1,.95))
        for suffix in ("png","svg"):
            p=out/(name+"."+suffix);fig.savefig(p,dpi=180,bbox_inches="tight",facecolor="white");files.append(p)
        plt.close(fig)
    def confusion(ax,summary,title):
        counts=np.asarray(summary["confusion_matrix"],dtype=int)
        fractions=counts/np.maximum(1,counts.sum(axis=1,keepdims=True))
        ax.imshow(fractions,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                ax.text(j,i,f"{counts[i,j]}\n{fractions[i,j]:.0%}",ha="center",va="center",fontsize=8,
                        color="white" if fractions[i,j]>.55 else "#0f172a")
        ax.set_xticks(range(counts.shape[1]),summary["prediction_columns"],rotation=25,ha="right")
        ax.set_yticks(range(counts.shape[0]),summary["classes"])
        ax.set(xlabel="Circuit response",ylabel="True image class",title=title)
    fig,axes=plt.subplots(2,1,figsize=(13,8))
    for k,ax in zip((3,4),axes):
        path=root/"cpu"/f"{k}class"/"report.json";d=json.loads(path.read_text());sources[str(path)]=digest(path)
        rows=d["candidates"];short=[];values=[];colors=[]
        for r in rows:
            short.append(("Gsum" if r["representation"]=="global_sum" else "Gany" if r["representation"]=="global_presence" else "R3x3")+"\n"+r["family"]+"/"+("time" if r["temporal"] else "shared"))
            values.append(r.get("metrics",{}).get("balanced_accuracy",np.nan))
            colors.append("#2563eb" if r["family"]=="linear" else "#0d9488")
        bars=ax.bar(np.arange(len(rows)),values,color=colors)
        winners={n["id"] for n in d["nominees"]}
        for bar,r,v in zip(bars,rows,values):
            if r["id"] in winners:bar.set_edgecolor("#111827");bar.set_linewidth(2.5)
            if np.isfinite(v):ax.text(bar.get_x()+bar.get_width()/2,v+.015,f"{v:.1%}",ha="center",fontsize=8)
        ax.axhline(1/k,color="#64748b",linestyle=":",label="Uniform-choice reference")
        ax.set(ylim=(0,1.05),ylabel="Balanced accuracy",title=f"{k} classes | clean TRAIN CPU screen | {len(d['split']['indices']['screen'])} held-out images")
        ax.set_xticks(np.arange(len(rows)),short,fontsize=8);ax.legend(loc="upper left",frameon=False)
    fig.suptitle("Frozen spike evidence mappings: CPU screening, not TEST or Wang accuracy",fontsize=15,y=1.0)
    finish(fig,"cpu_mapping_comparison","Blue: linear; teal: soft pooling. Black borders: nominated family winners. All 30 bins retained; tied/zero evidence counts as wrong.")
    if calibration:
        path=Path(calibration)/"comparison.json";d=json.loads(path.read_text())
        if d["status"]!="verified":raise ValueError("Cannot plot unverified calibration scores")
        sources[str(path)]=digest(path);fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,k in enumerate((3,4)):
            job=next((j for j in d["jobs"] if j["task"]==f"{k}class"),None)
            for col,family in enumerate(("soft","linear")):
                ax=axes[row,col]
                if job is None:ax.text(.5,.5,"No eligible run",ha="center");ax.axis("off");continue
                entries=[g for g in job["grid"] if ("-"+family+"-") in g["connector"]]
                matrix=np.full((3,4),np.nan)
                for entry in entries:
                    if entry["status"]=="complete":matrix[[250.,500.,1000.].index(entry["window_ms"]),[2.,8.,16.,32.].index(entry["gain"])]=entry["metrics"]["balanced_accuracy"]
                im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap="viridis",aspect="auto")
                for i in range(3):
                    for j in range(4):ax.text(j,i,"invalid" if np.isnan(matrix[i,j]) else f"{matrix[i,j]:.0%}",ha="center",va="center",color="white" if np.isnan(matrix[i,j]) or matrix[i,j]<.6 else "black")
                ax.set_xticks(range(4),[2,8,16,32]);ax.set_yticks(range(3),[250,500,1000]);ax.set(xlabel="Gain multiplier",ylabel="Assumed evidence duration (ms)",title=f"{k} classes | {family} | TRAIN Wang accuracy")
                fig.colorbar(im,ax=ax,fraction=.035)
        fig.suptitle("TRAIN-only connector / gain / duration grid",fontsize=15,y=1.0)
        finish(fig,"train_wang_grid","Grid scores use one native draw/image. Final nomination uses separate three-slot confirmation. Invalid settings have no accuracy.")
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for k,ax in zip((3,4),axes):
            job=next((j for j in d["jobs"] if j["task"]==f"{k}class"),None)
            if job is None:ax.axis("off");continue
            chosen=job["selection"]["selected"];m=chosen["metrics"]
            confusion(ax,m,f"{k} classes | confirmed TRAIN | BA {m['balanced_accuracy']:.1%}\nGain {chosen['gain']:g}, window {chosen['window_ms']:g} ms")
        fig.suptitle("Selected connector: three-slot TRAIN confirmation",fontsize=15,y=1.0)
        finish(fig,"train_confirmation_confusion","Rows include every confirmation draw, including ties/timeouts. Paired random streams; these are not independent human trials.")
    if test:
        path=Path(test)/"comparison.json";d=json.loads(path.read_text())
        if d["status"]!="verified":raise ValueError("Cannot plot unverified TEST scores")
        sources[str(path)]=digest(path);fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,k in enumerate((3,4)):
            job=next((j for j in d["jobs"] if j["task"]==f"{k}class"),None)
            if job is None:
                for ax in axes[row]:ax.text(.5,.5,f"{k}-class TEST not launched\nTRAIN technical gate / budget stop",ha="center",va="center");ax.axis("off")
                continue
            entries=sorted(job["evaluation_by_noise"].items(),key=lambda p:float(p[0]));x=np.arange(len(entries));labels=["Clean" if float(n)==0 else n for n,_ in entries]
            accuracy=[v["accuracy"] for _,v in entries];missing=[(v["ties"]+v["no_decisions"])/v["n"] for _,v in entries]
            ax=axes[row,0];ax.plot(x,accuracy,"o-",label="Accuracy (all trials)",color="#2563eb");ax.plot(x,missing,"s-",label="No unique decision",color="#dc2626");ax.axhline(1/k,color="#64748b",ls=":")
            ax.set(ylim=(-.03,1.03),ylabel="Fraction of all trials",title=f"{k} classes | frozen selected model TEST");ax.set_xticks(x,labels);ax.legend(frameon=False)
            ax=axes[row,1];names=entries[0][1]["classes"];colors=("#2563eb","#f97316","#16a34a","#9333ea")
            for pool,name in enumerate(names):ax.plot(x,[v["active_window_input_mean_hz_by_pool"][pool] for _,v in entries],"o-",label=name,color=colors[pool])
            ax.set(ylabel="Mean additional sensory input (Hz)",title="Active-window input; no per-image normalization");ax.set_xticks(x,labels);ax.legend(frameon=False)
            for ax in axes[row]:ax.set_xlabel("Gray-pixel replacement fraction")
        fig.suptitle("Verified connected-model TEST: outcomes and actual sensory drive",fontsize=15,y=1.0)
        finish(fig,"connected_test_comparison","No SNN or human fitting. Missing decisions remain in accuracy denominators. Previously inspected TEST images are not a new blind test.")
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,k in enumerate((3,4)):
            job=next((j for j in d["jobs"] if j["task"]==f"{k}class"),None)
            if job is None:
                for ax in axes[row]:ax.axis("off")
                continue
            highest=max(job["evaluation_by_noise"],key=float)
            for ax,label,summary in zip(axes[row],("Clean",f"Highest noise ({highest})"),
                    (job["evaluation_by_split"]["test_clean"],job["evaluation_by_noise"][highest])):
                confusion(ax,summary,f"{k} classes | {label} | BA {summary['balanced_accuracy']:.1%}")
        fig.suptitle("Verified TEST confusion: class preferences and missing decisions",fontsize=15,y=1.0)
        finish(fig,"test_confusion","Counts and within-class percentages. No unique decision remains an explicit response column; no TEST-based model changes.")
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for k,ax in zip((3,4),axes):
            job=next((j for j in d["jobs"] if j["task"]==f"{k}class"),None)
            if job is None:ax.axis("off");continue
            entries=sorted(job["evaluation_by_noise"].items(),key=lambda p:float(p[0]))
            for index,name in enumerate(entries[0][1]["classes"]):
                ax.plot([float(n) for n,_ in entries],[m["recall"][index] for _,m in entries],"o-",label=name)
            ax.set(ylim=(-.03,1.03),xlabel="Gray-pixel replacement fraction",ylabel="Recall (all trials)",title=f"{k} classes | TEST recall by true class")
            ax.legend(frameon=False)
        finish(fig,"test_class_recall","All clean and noisy TEST images use the same frozen mapping, gain and time window. Ties and timeouts are counted as errors.")
    manifest=dict(schema="bridge_comparison_figures_v1",sources=sources,files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files})
    (out/"figures_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--calibration",type=Path);p.add_argument("--test",type=Path)
    a=p.parse_args();print(json.dumps(plot(a.run_root,a.calibration,a.test)))
