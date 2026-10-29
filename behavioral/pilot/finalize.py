"""Refit observation layers, lock them, then evaluate three reserved partitions."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from .common import read,write,sha,fingerprint
from .cohort import permitted_rows
from .fitting import read_endpoints,bounded_attempts
from .observation import make_target,make_native,moments,parameter_report
from .comparison import fit_null,evaluate,crossed_bootstrap,neural_summary,repeat_summary

TRACKS=("holdout_subject","holdout_source","holdout_subject_and_source")

def inputs(root,task):
    root=Path(root);proof_path=root/"evaluate/verified/comparison.json";proof=read(proof_path)
    cohort_sha=sha(root/"human/cohort.json")
    if proof["status"]!="verified" or proof["cohort_sha256"]!=cohort_sha:raise ValueError("Final evaluation needs a complete verified native bank")
    entry=next(j for j in proof["jobs"] if j["task"]==task);endpoints=Path(entry["endpoint_path"])
    if sha(endpoints)!=entry["endpoint_sha256"]:raise ValueError("Native evaluation endpoints changed")
    confirm_path=root/"confirm/cpu"/task/"selection.json";confirm=read(confirm_path)
    if confirm["status"]!="complete" or confirm["cohort_sha256"]!=cohort_sha:raise ValueError("No valid locked confirmation selection")
    selected=confirm["selected"]
    if selected["status"]!="converged":raise ValueError("Selection did not use a converged observation fit")
    # Check that the evaluated input was locked before the final neural run.
    manifest=read(root.parent.parent.parent/"Multichoice_model/dist/kaggle_human_pilot"/root.name/"evaluate/jobs_manifest.json")
    job=next(j for j in manifest["jobs"] if j["tasks"]==[task])
    if job["selection_sha256"]!=sha(confirm_path):raise ValueError("Input selection changed after evaluation submission")
    setting=selected["setting"];h=selected["threshold_hz"]
    native=read_endpoints(endpoints)
    if {r["candidate"] for r in native}!={setting["id"]}:raise ValueError("Final bank contains another input candidate")
    chosen=[r for r in native if r["threshold_hz"]==h]
    reference_path=root/"reference"/(task+"_endpoints.jsonl")
    reference=[r for r in read_endpoints(reference_path) if r["threshold_hz"]==25]
    return dict(chosen=chosen,reference=reference,selected=selected,path=endpoints,reference_path=reference_path,
                bindings=dict(cohort_sha256=cohort_sha,confirmation_sha256=sha(confirm_path),native_bank_sha256=sha(proof_path),
                              endpoints_sha256=sha(endpoints),reference_endpoints_sha256=sha(reference_path),
                              observation_sha256=sha(Path(__file__).with_name("observation.py")),
                              worker_sha256=sha(Path(__file__).with_name("fit_worker.py"))))

def calibrate(root,task,seconds=2700):
    """This function never requests held-out human responses."""
    root=Path(root);context=inputs(root,task);out=root/"final"/task;out.mkdir(parents=True,exist_ok=True)
    path=out/"calibration.json"
    if path.exists():raise FileExistsError("Never overwrite locked calibrations")
    development=permitted_rows(root/"human",task,"all_development");sources={r["source_id"] for r in development};k=int(task[0])
    target=make_target(development,k);started=time.monotonic();deadline=started+seconds
    result=dict(schema="human_pilot_final_calibration_v1",task=task,status="starting",bindings=context["bindings"],
        selected_input=context["selected"]["setting"],selected_threshold_hz=context["selected"]["threshold_hz"],
        calibration_partition="all_development",heldout_outcomes_used=False,norms=target.norms,models={},
        empirical_null=fit_null(development))
    def progress(detail):
        p=dict(status="running",task=task,stage="observation_refit",elapsed_seconds=time.monotonic()-started,
               remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(out/"progress.json",p);print("HUMAN_LOCAL "+json.dumps(p),flush=True)
    for name,key in (("selected","chosen"),("reference","reference")):
        rows=[r for r in context[key] if r["source_id"] in sources and r["noise_level"]>0 and r["phase"]!="repeat_check"]
        view=make_native(rows,k)
        try:
            initial=moments(target,view)
            best,attempts=bounded_attempts(root/"human",task,context["path"] if name=="selected" else context["reference_path"],
                rows[0]["candidate"],rows[0]["threshold_hz"],sources,target.norms,initial,out/"fits"/name,deadline,
                lambda detail:progress(dict(model=name,**detail)),training_role="all_development")
            entry=dict(status="converged" if best else "failed",attempt_statuses=[dict(status=a["status"],converged=a["converged"]) for a in attempts])
            if best:entry.update(theta=best["theta"],parameters=parameter_report(best["theta"]),training_score=best["training_score"])
        except (ValueError,TimeoutError) as exc:entry=dict(status="failed",error=str(exc))
        result["models"][name]=entry;write(out/"calibration_partial.json",result)
    result.update(status="locked" if all(m["status"]=="converged" for m in result["models"].values()) else "incomplete",
                  wall_seconds=time.monotonic()-started)
    result["lock_sha256"]=fingerprint(result);write(path,result)
    write(out/"progress.json",dict(status=result["status"],task=task,stage="observation_refit"))
    return result

def evaluate_locked(root,task,bootstrap=200,seconds=2700):
    root=Path(root);context=inputs(root,task);out=root/"final"/task;calibration_path=out/"calibration.json";locked=read(calibration_path)
    if locked["status"]!="locked" or locked["bindings"]!=context["bindings"]:raise ValueError("Held-out evaluation requires unchanged, converged locked calibrations")
    copy=dict(locked);expected=copy.pop("lock_sha256")
    if fingerprint(copy)!=expected:raise ValueError("Calibration lock differs")
    output=out/"evaluation.json"
    if output.exists():raise FileExistsError("Never overwrite completed held-out evaluation")
    started=time.monotonic();deadline=started+seconds;k=int(task[0]);norms=locked["norms"]
    result=dict(schema="human_pilot_final_evaluation_v1",task=task,status="complete",calibration_sha256=sha(calibration_path),bindings=context["bindings"],tracks={},
                native=neural_summary([r for r in context["chosen"] if r["phase"]=="evaluate"],k),
                repeat_checks=repeat_summary([r for r in context["chosen"] if r["phase"]=="repeat_check"],k),
                interpretation=["Empirical summary matching, not exact per-image likelihood.",
                    "Observation noise and 64 integration points are not additional neural repeats.",
                    "DT/RT definitions are conditional on inspected experiment source; historical capture commits are unknown.",
                    "Completion time is not physiological nondecision time; neural time/gap are not calibrated human reports.",
                    "Three/four-class SNN checkpoints have different training histories; visual TEST images were inspected previously."])
    for index,track in enumerate(TRACKS):
        human=permitted_rows(root/"human",task,track);sources={r["source_id"] for r in human};models={};record={}
        for name,key in (("selected","chosen"),("reference","reference")):
            rows=[r for r in context[key] if r["source_id"] in sources and r["noise_level"]>0 and r["phase"]!="repeat_check"]
            theta=locked["models"][name]["theta"];models[name]=(rows,theta)
            record[name]=evaluate(human,rows,theta,norms,k,locked["empirical_null"] if name=="selected" else None)
        def progress(detail):
            value=dict(status="running",task=task,stage="heldout_evaluation",track=track,
                       elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),**detail)
            write(out/"progress.json",value);print("HUMAN_LOCAL "+json.dumps(value),flush=True)
        record["uncertainty"]=crossed_bootstrap(human,models,norms,k,locked["empirical_null"],bootstrap,seed=index,progress=progress,deadline=deadline)
        if record["uncertainty"]["status"]!="complete":result["status"]="partial_uncertainty"
        result["tracks"][track]=record;write(out/"evaluation_partial.json",result)
    result["wall_seconds"]=time.monotonic()-started;write(output,result)
    write(out/"progress.json",dict(status=result["status"],task=task,stage="heldout_evaluation"))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--task",choices=("3class","4class"),required=True)
    p.add_argument("--action",choices=("calibrate","evaluate"),required=True);p.add_argument("--seconds",type=float,default=2700);p.add_argument("--bootstrap",type=int,default=200)
    a=p.parse_args();r=calibrate(a.run_root,a.task,a.seconds) if a.action=="calibrate" else evaluate_locked(a.run_root,a.task,a.bootstrap,a.seconds)
    print(json.dumps(dict(task=a.task,status=r["status"])))
