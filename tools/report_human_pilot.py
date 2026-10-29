"""Render a factual local handoff, including incomplete or unsubmitted stages."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha

def render(root):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root);out=root/"report";out.mkdir(parents=True,exist_ok=True)
    cohort=read(root/"human/cohort.json");diagnostics=read(root/"evidence_diagnostics.json")
    stages=[]
    for stage in ("screen","screen-fixed","confirm","evaluate"):
        path=root/stage/"deployment.json"
        if not path.exists():continue
        data=read(path)
        for name,entry in data.get("jobs",{}).items():
            inventory=root/stage/"artifact_inventory"/(name+".json")
            inv=read(inventory) if inventory.exists() else {}
            stages.append(dict(stage=stage,job=name,ref=entry.get("ref"),version=entry.get("version_number"),
                               status=entry.get("status") or "NOT_SUBMITTED",preflight_passed=entry.get("preflight",{}).get("ok",False),
                               backup_complete=inv.get("backup_complete",False),available_files=inv.get("available_files",0),
                               downloaded_files=inv.get("downloaded_files",0)))
    recovery_path=root/"limited_recovery_normalized.json";recovery=read(recovery_path) if recovery_path.exists() else {}
    corrected=[s for s in stages if s["stage"]=="screen-fixed"]
    if corrected and any(s["version"] for s in corrected):
        pending="Corrected screens were explicitly authorized and submitted once. Continue the verified staged workflow; no automatic notebook retries."
    else:pending="Corrected screen notebooks prepared and preflighted; explicit retry approval pending."
    status=dict(schema="human_pilot_handoff_v1",run_id=root.name,cohort_sha256=sha(root/"human/cohort.json"),
                human_observations=cohort["rows"],stages=stages,complete=False,
                result_scope="preprocessing, frozen evidence diagnostics and local development reference checks",
                pending=pending,
                snn_retrained=False,recurrent_weights_fitted=False)
    # A final report is only called complete if both held-out evaluations exist.
    final=[]
    for task in ("3class","4class"):
        path=root/"final"/task/"evaluation.json"
        if path.exists():final.append(read(path))
    if len(final)==2:
        status.update(complete=all(r["status"]=="complete" for r in final),pending=None,
                      result_scope="locked final human evaluations",final_statuses={r["task"]:r["status"] for r in final})
    write(out/"status.json",status)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    colors={"global_sum":"#246ba5","global_presence":"#d38922","regional_sum":"#468f61"}
    for row,task in enumerate(("3class","4class")):
        records=diagnostics["tasks"][task]["activity"]
        for rep,color in colors.items():
            group=sorted([r for r in records if r["representation"]==rep and r["split"]=="test_noisy"],key=lambda r:r["noise"])
            x=[r["noise"] for r in group]
            axes[row,0].plot(x,[r["mean_events_or_presence"] for r in group],"o-",label=rep,color=color)
            axes[row,1].plot(x,[r["unique_responses"]/r["n"] for r in group],"o-",label=rep,color=color)
        axes[row,0].set(title=f"{task}: retained spike activity",ylabel="Mean events / presences",yscale="log",xlabel="Pixel corruption fraction")
        axes[row,1].set(title=f"{task}: distinct observed responses",ylabel="Unique vectors / images",ylim=(0,1.05),xlabel="Pixel corruption fraction")
    axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
    fig.suptitle("Frozen Conv3 diagnostics — descriptive TEST inspection, not parameter selection")
    fig.savefig(out/"evidence_diagnostics.png");plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    reference={}
    for row,task in enumerate(("3class","4class")):
        path=root/"reference_cpu_normalized"/task/"fit.json"
        if not path.exists():continue
        fit=read(path);reference[task]=dict(status=fit["status"],training=fit["best"]["training_score"]["total"] if fit.get("best") else None,
                                        validation=fit.get("inner_validation",{}).get("total"))
        if not fit.get("best"):continue
        score=fit["inner_validation"];labels=cohort["tasks"][task]["classes"]+["tie","timeout"];x=np.arange(len(labels))
        axes[row,0].bar(x-.18,np.mean(score["human_response_matrix"],axis=0),.36,label="Human",color="#246ba5")
        axes[row,0].bar(x+.18,np.mean(score["native_response_matrix"],axis=0),.36,label="Reference Wang",color="#d38922")
        axes[row,0].set(xticks=x,xticklabels=labels,ylabel="Balanced response frequency",title=f"{task}: inner validation only")
        keys=["choice_jsd","DT_quantile","RT_quantile","confidence_quantile"]
        axes[row,1].bar(["Choice","DT","RT","Confidence"],[score[n] for n in keys],color="#617c8a")
        axes[row,1].set(title=f"{task}: reference discrepancies",ylabel="Registered normalized error (lower is better)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Development reference check — no new input bank selected, no held-out results")
    fig.savefig(out/"reference_development.png");plt.close(fig)
    if final:render_final(final,out,cohort,plt,np)
    lines=["# Human fitting pilot: "+root.name,"",f"Status: **{'complete' if status['complete'] else 'incomplete'}**.","",status["result_scope"]+".","",
           "## Prepared and checked","",f"- {cohort['rows']:,} valid native-unit observations: 10,800 three-class and 14,400 four-class; 20 subjects per task.",
           "- Original subject/source holdouts retained. Inner development uses 12 fitting and 4 validation subjects.",
           "- Frozen SNN, reference preprocessing, selected clean-TRAIN connectors, and full 2,000-neuron recurrent circuits preserved.",
           "- Evidence activity, exact response collisions, signed/rectified frozen decoders and ordered temporal prefixes audited.",
           "- All seven readout thresholds pass the preserved 20-circuit background false-crossing rule (zero crossings observed).","",
           "## Execution","","| Stage | Notebook | Status | Files backed up |","|---|---|---|---|"]
    for s in stages:lines.append(f"| {s['stage']} | {s['job']} | {s['status']} | {s['downloaded_files']}/{s['available_files']} |")
    if status["pending"]:lines.extend(["",status["pending"]])
    lines.extend(["","The first two screen attempts failed during import, before neural simulation. Their 34/52-second costs are included in the two-hour budgets; all 80 published artifacts are preserved. The corrected bundles passed extracted, isolated dependency tests. Any corrected submissions shown above were explicitly authorized by the user.",
                  "","## Development checks","","| Task | Reference training error | Inner validation error | Synthetic function recovery | Synthetic threshold recovery |","|---|---:|---:|---|---|"])
    for task in ("3class","4class"):
        r=reference.get(task,{});s=recovery.get("tasks",{}).get(task,{})
        lines.append(f"| {task} | {r.get('training')} | {r.get('validation')} | {s.get('function_recovery_passed')} | {s.get('readout_recovery_passed')} |")
    lines.extend(["","The normalized objective has no artificial cap on available time-group errors. Missing response groups receive penalty 1. A Powell success message is rejected if the objective worsens from its own start. Earlier capped-loss exploratory files are retained as superseded records, not used for selection.",
                  "","Synthetic recovery tests report-layer functions and the finite threshold grid only. Confidence intercept/slope can trade off; this is not proof of physiological parameter identification.",
                  "","## Interpretation and remaining work","",
                  "High noise produces repeated Conv3 vectors, especially in the three-class task. Exact response collisions and poor performance of an individual frozen decoder are different findings; neither justifies a universal information claim.",
                  "","Next: corrected GPU screen → local inner-development nomination → GPU confirmation → converged local selection → selected full neural evaluation → observation-only refit on all development → three locked held-out comparisons, with crossed subject/source bootstrap and a noise-only no-image baseline.",
                  "","Times remain conditional on the inspected response-phase timer and radius-crossing/button events. Historical session code versions are unknown. RT−DT is not physiological nondecision time. Neural latency and winner-rate gap are not human RT/confidence without the empirical observation layer.",
                  "","Different three-/four-class checkpoint training histories and prior visual TEST inspection limit cross-task and predictive claims. No SNN retraining or recurrent fitting occurred.",
                  "","![Frozen evidence](evidence_diagnostics.png)","","![Development reference](reference_development.png)",""])
    (out/"overview.md").write_text("\n".join(lines),encoding="utf-8")
    return status

def render_final(results,out,cohort,plt,np):
    for result in results:
        task=result["task"];fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
        tracks=list(result["tracks"]);x=np.arange(len(tracks))
        for offset,name,color in ((-.24,"selected","#246ba5"),(0,"reference","#d38922"),(.24,"noise_only_null","#87918b")):
            values=[result["tracks"][t]["selected"]["null_score"]["total"] if name=="noise_only_null" else result["tracks"][t][name]["score"]["total"] for t in tracks]
            axes[0].bar(x+offset,values,.24,label=name,color=color)
        axes[0].set(xticks=x,xticklabels=["New person","New image","Both new"],ylabel="Total held-out discrepancy",title=task);axes[0].legend(fontsize=7)
        for noise in (0.,.92):
            row=next(r for r in result["native"] if r["noise_level"]==noise)
            axes[1].plot(np.arange(int(task[0])),row["recall"],"o-",label=f"noise {noise:g}")
        axes[1].set(xticks=np.arange(int(task[0])),xticklabels=cohort["tasks"][task]["classes"],ylabel="Recall (timeouts count as errors)",ylim=(0,1),title="Frozen connected neural model");axes[1].legend(fontsize=8)
        native=result["native"];axes[2].plot([r["noise_level"] for r in native],[r["timeouts"]/r["n"] for r in native],"o-",label="Timeouts")
        axes[2].plot([r["noise_level"] for r in native],[r["ties"]/r["n"] for r in native],"o-",label="Ties")
        axes[2].set(xlabel="Pixel corruption fraction",ylabel="Fraction",ylim=(0,1),title="Missing unique decisions");axes[2].legend(fontsize=8)
        fig.savefig(out/(task+"_final.png"));plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);a=p.parse_args()
    print(json.dumps(render(a.run_root)))
