"""Causal spike-only evidence mappings. No test-data fitting or classifier probabilities."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .data import fingerprint,sha256

REPRESENTATIONS=("global_sum","global_presence","regional_sum")
ALPHAS=(.01,.1,1.,10.,100.)


def encoded(array,representation):
    a=np.asarray(array)
    if a.ndim not in (3,5) or a.shape[1]!=30 or a.shape[2]!=400:
        raise ValueError("Expected 30 ordered bins and 400 channels")
    if representation=="regional_sum":
        if a.ndim!=5 or a.shape[3:]!=(3,3):raise ValueError("Regional features need 3x3 cells")
        return a.reshape(len(a),30,3600)
    if a.ndim!=3:raise ValueError("Global features need spatially pooled events")
    if representation=="global_sum":return a
    if representation=="global_presence":return (a>0).astype(np.uint8)
    raise ValueError("Unknown spatial representation")


def evidence_metrics(evidence,labels,k,prefix=30):
    scores=np.asarray(evidence)[:,:prefix].sum(axis=1)
    labels=np.asarray(labels,dtype=int)
    if scores.shape!=(len(labels),k) or np.any(labels<0) or np.any(labels>=k):raise ValueError("Labels/evidence misaligned")
    maximum=scores.max(axis=1);unique=((scores==maximum[:,None]).sum(axis=1)==1)&(maximum>0)
    choices=np.where(unique,scores.argmax(axis=1),-1)
    matrix=np.zeros((k,k+1),dtype=int)
    np.add.at(matrix,(labels,np.where(unique,choices,k)),1)
    totals=matrix.sum(axis=1)
    if np.any(totals==0):raise ValueError("Validation needs every class")
    recall=np.diag(matrix[:,:k])/totals
    return dict(n=len(labels),accuracy=float(np.trace(matrix[:,:k])/len(labels)),balanced_accuracy=float(recall.mean()),
                recall=recall.tolist(),confusion_matrix=matrix.tolist(),unresolved=int((~unique).sum()),
                choices=choices.tolist())


@dataclass
class EvidenceModel:
    classes:tuple
    family:str
    representation:str
    temporal:bool
    weights:np.ndarray
    rms:np.ndarray
    positive_scale95:float
    fit_manifest:dict
    alpha:float|None=None

    def transform(self,array,chunk=32):
        x=encoded(array,self.representation);k=len(self.classes)
        result=np.empty((len(x),30,k),dtype=np.float64)
        for start in range(0,len(x),chunk):
            part=x[start:start+chunk].astype(np.float64)/self.rms
            raw=np.einsum("ntf,tkf->ntk",part,self.weights,optimize=True) if self.temporal else np.einsum("ntf,kf->ntk",part,self.weights,optimize=True)
            result[start:start+chunk]=np.maximum(raw,0)
        if not np.isfinite(result).all():raise ValueError("Nonfinite evidence")
        return result

    @property
    def parameters(self):return int(self.weights.size)

    def gain_hz(self,multiplier):return float(40*multiplier/self.positive_scale95)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.with_suffix(".json").exists():raise FileExistsError("Model snapshots are immutable")
        np.savez_compressed(path,weights=self.weights,rms=self.rms)
        info=dict(schema="spike_evidence_mapping_v1",classes=list(self.classes),family=self.family,
                  representation=self.representation,temporal=self.temporal,alpha=self.alpha,
                  positive_scale95=self.positive_scale95,fit_manifest=self.fit_manifest,
                  parameters=self.parameters,npz_sha256=sha256(path),zero_input_output="zero",bias=False)
        path.with_suffix(".json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        return info

    @classmethod
    def load(cls,path):
        path=Path(path);meta=json.loads(path.with_suffix(".json").read_text())
        if meta["schema"]!="spike_evidence_mapping_v1" or sha256(path)!=meta["npz_sha256"]:raise ValueError("Model hash/schema mismatch")
        with np.load(path,allow_pickle=False) as arrays:w=arrays["weights"].copy();rms=arrays["rms"].copy()
        model=cls(tuple(meta["classes"]),meta["family"],meta["representation"],meta["temporal"],w,rms,meta["positive_scale95"],meta["fit_manifest"],meta["alpha"])
        f=3600 if model.representation=="regional_sum" else 400;k=len(model.classes)
        shape=(30,k,f) if model.temporal else (k,f)
        if w.shape!=shape or rms.shape!=((30,f) if model.temporal else (f,)) or not np.isfinite(w).all() or not np.isfinite(rms).all() or np.any(rms<=0) or model.positive_scale95<=0:
            raise ValueError("Invalid model arrays")
        return model


def fit_evidence(array,labels,classes,*,family,representation,temporal,source_ids,provenance,alpha=None):
    x=encoded(array,representation);labels=np.asarray(labels,dtype=int);classes=tuple(classes);k=len(classes);f=x.shape[2]
    if len(labels)!=len(x) or len(source_ids)!=len(x) or any(not np.any(labels==c) for c in range(k)):
        raise ValueError("Training rows/classes misaligned")
    if len(set(source_ids))!=len(source_ids) or np.any(labels<0) or np.any(labels>=k):raise ValueError("Unique clean source groups required")
    fit=dict(source_ids=list(source_ids),labels=labels.tolist(),provenance=provenance,
             source_ids_sha256=fingerprint(list(source_ids)),row_count=len(labels),training_data="clean_TRAIN_only",
             rectification="max(0,instantaneous_linear_evidence)",time_shared=not temporal)
    if family=="soft":
        stat=x if temporal else x.sum(axis=1,dtype=np.float64)
        means=np.stack([stat[labels==c].mean(axis=0,dtype=np.float64) for c in range(k)])
        w=np.maximum(means-(means.sum(axis=0,keepdims=True)-means)/(k-1),0)
        denom=w.sum(axis=-1,keepdims=True)
        w=np.divide(w,denom,out=np.zeros_like(w),where=denom>0)
        w=w.transpose(1,0,2) if temporal else w
        rms=np.ones((30,f) if temporal else (f,));alpha=None
    elif family=="linear":
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import lsqr
        if alpha not in ALPHAS:raise ValueError("Unregistered Ridge alpha")
        design=csr_matrix(x.reshape(len(x),-1) if temporal else x.sum(axis=1,dtype=np.float64),dtype=np.float64)
        scale=np.sqrt(np.asarray(design.power(2).mean(axis=0)).ravel());scale[scale==0]=1
        design=design.multiply(1/scale).tocsr()
        weights=[];fits=[]
        for c in range(k):
            print("EVIDENCE_CLASS_START "+str(c),flush=True)
            target=np.where(labels==c,1.,-1./(k-1))
            solved=lsqr(design,target,damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=2000)
            fits.append(dict(class_index=c,istop=int(solved[1]),iterations=int(solved[2]),residual=float(solved[3])))
            if solved[1] not in (1,2):raise RuntimeError("Ridge did not converge: "+json.dumps(fits[-1]))
            weights.append(solved[0]);print("EVIDENCE_CLASS_COMPLETE "+json.dumps(fits[-1]),flush=True)
        w=np.asarray(weights).reshape(k,30,f).transpose(1,0,2) if temporal else np.asarray(weights)
        rms=scale.reshape(30,f) if temporal else scale;fit["linear_fits"]=fits
    else:raise ValueError("Unknown evidence family")
    model=EvidenceModel(classes,family,representation,temporal,w,rms,1.,fit,alpha)
    evidence=model.transform(array)
    if any(not np.any(evidence[:,:,c]>0) for c in range(k)):raise ValueError("No positive training evidence for a class")
    model.positive_scale95=float(np.quantile(evidence[evidence>0],.95))
    return model


def prepare_comparison_split(samples,classes,seed=0):
    if any(r["split"]!="train_clean" or r["noise_level"]!=0 for r in samples):raise ValueError("Only clean TRAIN may be split")
    groups={}
    for i,r in enumerate(samples):
        if r["class_name"]!=classes[r["label"]]:raise ValueError("Category order differs")
        if r["source_id"] in groups:raise ValueError("Expected unique clean source images")
        groups[r["source_id"]]=i
    rng=np.random.default_rng(seed);roles={"fit":[],"screen":[],"gpu":[]};folds=[[] for _ in range(5)]
    for c in range(len(classes)):
        ids=sorted(i for i,r in enumerate(samples) if r["label"]==c)
        order=[ids[i] for i in rng.permutation(len(ids))];hold=int(np.ceil(.2*len(ids)))
        screen=order[:hold//2];gpu=order[hold//2:hold];fit=order[hold:]
        if len(gpu)<10:raise ValueError("Insufficient independent GPU validation sources")
        roles["fit"].extend(fit);roles["screen"].extend(screen);roles["gpu"].extend(gpu)
        for j,index in enumerate(fit):folds[j%5].append(index)
    return dict(schema="bridge_comparison_split_v1",seed=seed,indices={r:sorted(v) for r,v in roles.items()},
                folds=[sorted(v) for v in folds],classes=list(classes),sample_manifest_sha256=fingerprint(samples),
                gpu_calibration_indices=[i for c in range(len(classes)) for i in
                    [j for j in roles["gpu"] if samples[j]["label"]==c][:10]])


def candidate_key(row):
    return (-row["metrics"]["balanced_accuracy"],row["parameters"],
            1 if row["representation"]=="regional_sum" else 0,-(row.get("alpha") or 0),row["id"])
