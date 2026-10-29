"""Replay all allowed thresholds on the already verified frozen baseline."""
from pathlib import Path
import json
import numpy as np
from tools.collect_kaggle_wang_results import Inventory
from .common import read,write,sha,BASE_RUN,THRESHOLDS
from .protocol import bank
from decision.readout import causal_rates,threshold_readout

def prepare(base,cohort_root,output):
    base=Path(base);output=Path(output)
    if output.exists():raise FileExistsError(output)
    proof=read(base/"test/verified_comparison/comparison.json")
    if proof["status"]!="verified":raise ValueError("Reference baseline is not independently verified")
    repo=Path(__file__).resolve().parents[2];manifest=read(repo/"dist/kaggle_bridge_comparison"/BASE_RUN/"test/jobs_manifest.json")
    state=read(base/"test/deployment.json");cohort=read(Path(cohort_root)/"cohort.json");output.mkdir(parents=True)
    result=dict(schema="human_pilot_reference_v1",status="verified",base_comparison_sha256=sha(base/"test/verified_comparison/comparison.json"),tasks={})
    for job in manifest["jobs"]:
        task=job["tasks"][0];k=job["n_choices"];known=next(j for j in proof["jobs"] if j["task"]==task)
        inv=Inventory(base/"test/artifact_inventory"/(job["job"]+".json"),job,state["jobs"][job["job"]],base/"test")
        rows=[r for r in known["trials"] if r["stage"]=="evaluating" and r["split"]=="test_noisy"]
        records=[]
        for batch in sorted({r["batch"] for r in rows}):
            path=f"comparison_outputs/batches/batch_{batch:04d}/activity.npz"
            with np.load(inv.get(path),allow_pickle=False) as a:rates=causal_rates(a["pool_counts"]);t=a["time_ms"]
            for h in THRESHOLDS:
                r=threshold_readout(rates,t,threshold_hz=h)
                for old in (x for x in rows if x["batch"]==batch):
                    slot=old["slot"];source=old["source_id"];name=old["class_name"]
                    role="inner_fit" if source in cohort["tasks"][task]["sources"]["inner_fit"][name] else "inner_validation" if source in cohort["tasks"][task]["sources"]["inner_validation"][name] else "final_holdout"
                    number=lambda n:float(r[n][slot]) if np.isfinite(r[n][slot]) else None
                    if h==25:
                        if int(r["choice"][slot])!=old["choice"]:raise ValueError("Reference readout changed")
                        latency=number("neural_latency_ms")
                        if latency is not None and abs(latency-old["neural_latency_ms"])>1e-8:raise ValueError("Reference neural timing changed")
                    records.append(dict(task=task,candidate=bank(task)[-1]["id"],setting=bank(task)[-1],phase="evaluate",threshold_hz=h,
                        source_id=source,noise_level=old["noise_level"],label=old["label"],role=role,batch=batch,slot=slot,repeat=0,
                        choice=int(r["choice"][slot]),tie=bool(r["tie"][slot]),timeout=bool(r["timeout"][slot]),
                        L_s=None if number("neural_latency_ms") is None else number("neural_latency_ms")/1000,gap_hz=number("confidence_rate_gap_hz")))
        path=output/(task+"_endpoints.jsonl")
        with path.open("w",encoding="utf-8") as f:
            for row in records:f.write(json.dumps(row,separators=(",",":"))+"\n")
        result["tasks"][task]=dict(path=str(path.resolve()),sha256=sha(path),native_paths=len(records)//7,thresholds=list(THRESHOLDS))
        print("HUMAN_REFERENCE "+task+" "+str(len(records)//7)+" native paths",flush=True)
    write(output/"reference.json",result);return result
