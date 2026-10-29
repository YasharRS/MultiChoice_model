"""Summarize independently verified frozen-connector results and preservation."""
from __future__ import annotations
import argparse,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from bridge.comparison_data import load_regional


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def review(root,calibration,test):
    root=Path(root).resolve();calibration=Path(calibration).resolve();test=Path(test).resolve()
    for name in ("final_summary.json","final_review.txt"):
        if (root/name).exists():raise FileExistsError(root/name)
    cal=read(calibration/"comparison.json");evaluation=read(test/"comparison.json")
    if cal["status"]!="verified":raise ValueError("TRAIN comparison must be independently verified")
    if not cal["run_id"]==evaluation["run_id"]==root.name:raise ValueError("Run identity differs")
    inventories=[];used={"3class":0.,"4class":0.}
    for stage in sorted(root.iterdir()):
        for ip in sorted((stage/"artifact_inventory").glob("*.json")):
            inv=read(ip)
            if not inv.get("backup_complete"):raise ValueError("Unpreserved published outputs: "+str(ip))
            remote_file=next(f for f in inv["files"] if f["name"]=="remote_job_manifest.json")
            if sha(remote_file["local_path"])!=remote_file["sha256"]:raise ValueError("Remote manifest changed")
            remote=read(remote_file["local_path"]);k=remote.get("n_choices") or int(remote["tasks"][0][0])
            elapsed=float(remote.get("notebook_wall_seconds",remote.get("wall_seconds",0)))
            if elapsed>3600:raise ValueError("Notebook runtime exceeded one hour")
            used[f"{k}class"]+=elapsed
            inventories.append(dict(stage=stage.name,ref=inv["ref"],version=inv["version_number"],
                status=inv["session_status"],files=inv["downloaded_files"],bytes=inv["downloaded_bytes"],
                wall_seconds=elapsed,inventory_sha256=sha(ip),superseded=stage.name=="calibrate"))
    if any(v>7200 for v in used.values()):raise ValueError("Account runtime exceeded two hours")
    proof=root.parents[1]/"kaggle_connected_wang/20261029t111828z/frozen_checkpoint_verification.json"
    frozen={}
    for task,entry in read(proof)["tasks"].items():
        actual=sha(entry["path"])
        if actual!=entry["expected_sha256"]:raise ValueError("Frozen SNN checkpoint changed")
        frozen[task]=dict(path=entry["path"],sha256=actual,unchanged=True)
    tasks={}
    for job in cal["jobs"]:
        task=job["task"];cpu=read(root/"cpu"/task/"report.json")
        data=load_regional(root/"extract/artifact_inventory"/f"regional-{task[0]}choice.json",task)
        activity={}
        for split in ("train_clean","test_clean","test_noisy"):
            counts=data["arrays"]["global_sum"][split]
            totals=np.asarray(counts.sum(axis=(1,2)))
            channels=np.count_nonzero(counts.sum(axis=1),axis=1)
            rows=data["samples"][split];levels=sorted({row["noise_level"] for row in rows})
            activity[split]={}
            for level in levels:
                indices=np.asarray([i for i,row in enumerate(rows) if row["noise_level"]==level])
                activity[split][str(level)]=dict(n=len(indices),zero_conv3_trials=int(np.sum(totals[indices]==0)),
                    mean_first_events=float(totals[indices].mean()),median_first_events=float(np.median(totals[indices])),
                    mean_active_channels=float(channels[indices].mean()),units="first-spike event counts, not Hz",
                    per_class_zero_counts=[sum(totals[i]==0 for i in indices if rows[i]["label"]==c) for c in range(len(data["classes"]))])
                activity[split][str(level)]["per_class_zero_counts"]=list(map(int,activity[split][str(level)]["per_class_zero_counts"]))
        ev=next((j for j in evaluation["jobs"] if j["task"]==task),None)
        item=dict(classes=job["selection"]["selected"]["metrics"]["classes"],
            cpu_candidates=[{key:c.get(key) for key in ("id","family","representation","temporal","alpha","status","parameters","metrics","prefix_metrics","gpu_eligible")} for c in cpu["candidates"]],
            cpu_nominees=[c["id"] for c in cpu["nominees"]],train_selection=job["selection"],
            test_status=ev["status"] if ev else "not_launched",test_errors=ev.get("errors",[]) if ev else [],
            verified_calibration_batches=job["verified_batches"],test_ref=ev["ref"] if ev else None,
            frozen_conv3_first_event_activity=activity)
        if ev and ev["status"]=="verified":
            item.update(test_by_split=ev["evaluation_by_split"],test_by_noise=ev["evaluation_by_noise"],
                repeat_metrics=ev["repeats"],verified_test_batches=ev["verified_batches"])
            for summary in item["test_by_split"].values():
                summary["unique_decision_fraction"]=(summary["n"]-summary["ties"]-summary["no_decisions"])/summary["n"]
        tasks[task]=item
    result=dict(schema="frozen_bridge_comparison_final_review_v1",run_id=root.name,
        reviewed_at=datetime.now(timezone.utc).isoformat(),status=evaluation["status"],
        snn_training=False,human_fitting=False,test_used_for_selection=False,
        neural_time_is_human_rt=False,rate_gap_is_calibrated_confidence=False,
        frozen_checkpoints=frozen,tasks=tasks,account_notebook_wall_seconds=used,
        published_file_count=sum(i["files"] for i in inventories),published_bytes=sum(i["bytes"] for i in inventories),
        preserved_versions=inventories,all_available_published_files_backed_up=True,
        comparison_sources={str(p):sha(p) for p in (calibration/"comparison.json",test/"comparison.json")},
        limitations=["TEST images were previously inspected; this is a diagnostic reuse, not a fresh blind test.",
            "One native draw per TEST image; repeat checks cover only four fixed sources per class.",
            "Native random streams are paired/reused across conditions; trials are not independent Monte Carlo samples.",
            "The selected 250/500/1000 ms windows are assumed neural embeddings, not measured image-display durations.",
            "Three-class robust and four-class historical SNN weights have different training histories.",
            "No human response, reaction-time or confidence parameter was fitted.",
            "Initial cross-platform Ridge refits failed a strict numerical guard; frozen CPU weights fixed transfer. Superseded attempts are preserved and excluded from scientific comparisons."])
    lines=["Frozen Conv3 -> full Wang: "+result["status"],"Run "+root.name,
        "Selection used clean TRAIN only. Conv1/2/3 and all 2,000-neuron recurrent dynamics remained fixed.",""]
    for task,item in tasks.items():
        chosen=item["train_selection"]["selected"];m=chosen["metrics"]
        lines += [task+"; class order: "+", ".join(item["classes"]),
            f"  Selected: {chosen['connector']}; gain={chosen['gain']:g}; window={chosen['window_ms']:g} ms.",
            f"  TRAIN confirmation: BA={m['balanced_accuracy']:.4%}; recall={m['recall']}; responses={m['response_counts']}; technical gate={item['train_selection']['technical_gate_passed']}.",
            "  TEST verification: "+item["test_status"]]
        for split,m in item.get("test_by_split",{}).items():
            lines += [f"  {split}: {m['accuracy']:.4%} ({round(m['accuracy']*m['n'])}/{m['n']}); recall={m['recall']}; responses={m['response_counts']}; unique={m['unique_decision_fraction']:.4%}.",
                f"    Zero additional input: {m['zero_input_trial_count']}/{m['n']}; mean additional rates by pool (Hz): {m['active_window_input_mean_hz_by_pool']}."]
        for level,m in item.get("test_by_noise",{}).items():
            raw=item["frozen_conv3_first_event_activity"]["test_clean" if float(level)==0 else "test_noisy"][level]
            lines.append(f"    noise={level}: BA={m['balanced_accuracy']:.4%}; ties={m['ties']}; no_decisions={m['no_decisions']}/{m['n']}; zero input={m['zero_input_trial_count']}/{m['n']}; zero Conv3 events={raw['zero_conv3_trials']}/{raw['n']}.")
        lines.append("")
    lines += [f"All {result['published_file_count']} published files ({result['published_bytes']} bytes) preserved across {len(inventories)} exact submitted versions.",
        "Account notebook wall time, including superseded attempts: "+str(used),"","Interpretation limits:"]+result["limitations"]
    (root/"final_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (root/"final_review.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run-root","calibration","test"):parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args();result=review(args.run_root,args.calibration,args.test)
    print(json.dumps(dict(status=result["status"],tasks=list(result["tasks"]),published_files=result["published_file_count"],wall_seconds=result["account_notebook_wall_seconds"])))
