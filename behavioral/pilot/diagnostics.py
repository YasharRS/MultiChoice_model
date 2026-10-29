"""Descriptive information checks; no decoder is learned on noisy/TEST images."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import hashlib
import numpy as np
from bridge.comparison_data import load_regional
from bridge.evidence import EvidenceModel,encoded,evidence_metrics
from .common import read,write,sha,artifact,load_model,BASE_RUN,PREFIXES

def frozen_inputs(base,task):
    base=Path(base);k=int(task[0]);inventory=base/"extract/artifact_inventory"/f"regional-{k}choice.json"
    data=load_regional(inventory,task)
    ci=base/"calibrate-frozen/artifact_inventory"/f"calibrate-frozen-{k}choice.json"
    selection=read(artifact(ci,"comparison_outputs/selection.json"))
    if not selection["technical_gate_passed"] or not selection["refit_on_all_clean_train"]:raise ValueError("Frozen connector did not pass its TRAIN gate")
    relative="comparison_outputs/"+selection["model_relative_path"]
    model=load_model(ci,relative)
    spec=dict(task=task,classes=data["classes"],regional_inventory=str(inventory),regional_source=dict(ref=read(inventory)["ref"],version=1,manifest_sha256=data["provenance"]["regional_manifest_sha256"]),
        model_source=dict(ref=read(ci)["ref"],version=1,path=relative,sha256=selection["model_sha256"],metadata_sha256=sha(artifact(ci,relative[:-4]+".json")),selection_sha256=sha(artifact(ci,"comparison_outputs/selection.json"))),
        model_inventory=str(ci),checkpoint_sha256=data["provenance"]["checkpoint_sha256"],selection=selection)
    return data,model,spec

def collision_summary(array,labels,k):
    groups=defaultdict(lambda:np.zeros(k,dtype=int))
    for row,c in zip(array,labels):groups[hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()][c]+=1
    return dict(unique_responses=len(groups),n=len(labels),observed_identical_response_accuracy_bound=float(sum(v.max() for v in groups.values())/len(labels)),
        bound_scope="empirical deterministic-decoder bound for these exact observed vectors, not a universal information bound")

def score_signed(scores,labels,k):
    choices=scores.argmax(axis=1);unique=(scores==scores.max(axis=1,keepdims=True)).sum(axis=1)==1
    return dict(accuracy=float(np.mean((choices==labels)&unique)),recall=[float(np.mean((choices[labels==c]==c)&unique[labels==c])) for c in range(k)],ties=int((~unique).sum()))

def diagnose(base,output):
    base=Path(base);output=Path(output)
    if output.exists():raise FileExistsError(output)
    result=dict(schema="human_pilot_evidence_diagnostics_v1",base_run=BASE_RUN,no_noisy_decoder_training=True,no_human_fitting=True,tasks={})
    for task in ("3class","4class"):
        print("HUMAN_DIAG "+task,flush=True);data,selected,spec=frozen_inputs(base,task);k=len(data["classes"])
        task_report=dict(frozen_inputs=spec,activity=[],fixed_clean_train_readouts=[])
        for split in ("train_clean","test_clean","test_noisy"):
            samples=data["samples"][split]
            for level in sorted({r["noise_level"] for r in samples}):
                ids=[i for i,r in enumerate(samples) if r["noise_level"]==level];labels=np.asarray([samples[i]["label"] for i in ids])
                for representation in ("global_sum","global_presence","regional_sum"):
                    key="regional_sum" if representation=="regional_sum" else "global_sum"
                    x=encoded(data["arrays"][key][split][ids],representation)
                    totals=x.sum(axis=(1,2));flat=x.sum(axis=1,dtype=np.float64)
                    means=np.stack([flat[labels==c].mean(axis=0) for c in range(k)])
                    within=float(np.mean([np.square(flat[i]-means[c]).sum() for i,c in enumerate(labels)]))
                    between=float(np.mean(np.square(means-means.mean(axis=0)).sum(axis=1)))
                    task_report["activity"].append(dict(split=split,noise=level,representation=representation,zero_trials=int(np.sum(totals==0)),
                        mean_events_or_presence=float(totals.mean()),between_over_within=between/max(within,1e-12),
                        **collision_summary(x,labels,k)))
        cpu=read(base/"cpu"/task/"report.json")
        for candidate in cpu["candidates"]:
            if candidate["status"]!="validated":continue
            p=Path(candidate["model_path"])
            if sha(p)!=candidate["model_sha256"]:raise ValueError("Existing clean-TRAIN probe changed")
            model=EvidenceModel.load(p);key="regional_sum" if model.representation=="regional_sum" else "global_sum"
            for split in ("test_clean","test_noisy"):
                samples=data["samples"][split]
                for level in sorted({r["noise_level"] for r in samples}):
                    ids=[i for i,r in enumerate(samples) if r["noise_level"]==level];labels=np.asarray([samples[i]["label"] for i in ids])
                    x=encoded(data["arrays"][key][split][ids],model.representation).astype(np.float64)/model.rms
                    raw=np.einsum("ntf,tkf->ntk",x,model.weights,optimize=True) if model.temporal else np.einsum("ntf,kf->ntk",x,model.weights,optimize=True)
                    positive=np.maximum(raw,0)
                    task_report["fixed_clean_train_readouts"].append(dict(id=candidate["id"],split=split,noise=level,
                        signed=score_signed(raw.sum(axis=1),labels,k),rectified_prefixes={str(n):evidence_metrics(positive,labels,k,n) for n in PREFIXES},
                        mean_class_evidence=positive.mean(axis=(0,1)).tolist()))
        result["tasks"][task]=task_report
    write(output,result);return result
