"""Outcome-independent plans, causal contrast, and capacity-checked native slots."""
from __future__ import annotations
import math
import numpy as np
from .common import NOISES,rank,fingerprint

def contrast(evidence,multiplier):
    e=np.asarray(evidence,dtype=np.float64)
    if e.ndim!=3 or e.shape[1]!=30 or not np.isfinite(e).all() or np.any(e<0) or multiplier not in (1.,1.5,2.,3.):raise ValueError("Invalid causal evidence/contrast")
    if multiplier==1:return e.copy()
    mean=e.mean(axis=2,keepdims=True)
    return np.maximum(0,mean+multiplier*(e-mean))

def bank(task):
    result=[dict(id=f"g{g:g}-c{c:g}-w{w:g}",gain=g,contrast=c,window_ms=w) for g in (8.,32.) for c in (1.,2.) for w in (500.,1000.)]
    w=1000. if task=="3class" else 500.
    result.append(dict(id=f"g16-c1-w{w:g}",gain=16.,contrast=1.,window_ms=w,reference=True))
    return result

def select_sources(cohort,task,stage):
    manifest=cohort["tasks"][task];classes=manifest["classes"]
    fit_n,val_n=(3,2) if stage=="screen" else (5,3)
    chosen=[]
    for label,name in enumerate(classes):
        for role,n in (("inner_fit",fit_n),("inner_validation",val_n)):
            ids=manifest["sources"][role][name]
            if len(ids)<n:raise ValueError("Insufficient independent inner sources")
            chosen.extend(dict(source_id=s,label=label,role=role) for s in ids[:n])
    return chosen

def repeat_packs(items,repeats,forbidden=None):
    """Bipartite max-flow: never reuse a native slot for the same image.

    A slot can be used once in each batch; assignments need no SciPy on Kaggle.
    Construction is deterministic and final padding is explicit.
    """
    forbidden=forbidden or {};n=len(items);b=math.ceil(n*repeats/20)
    source=n+20;sink=source+1;size=sink+1
    capacity=np.zeros((size,size),dtype=np.int32)
    for i,item in enumerate(items):
        capacity[source,i]=repeats
        for slot in range(20):
            if slot not in forbidden.get(item["source_id"],[]):capacity[i,n+slot]=1
    for slot in range(20):capacity[n+slot,sink]=b
    residual=capacity.copy();flow=0
    while True:
        parent=[-1]*size;parent[source]=source;queue=[source]
        for node in queue:
            for nxt in np.flatnonzero(residual[node]>0):
                if parent[nxt]<0:parent[nxt]=node;queue.append(int(nxt))
            if parent[sink]>=0:break
        if parent[sink]<0:break
        amount=10**9;node=sink
        while node!=source:amount=min(amount,int(residual[parent[node],node]));node=parent[node]
        node=sink
        while node!=source:
            prev=parent[node];residual[prev,node]-=amount;residual[node,prev]+=amount;node=prev
        flow+=amount
    if flow!=n*repeats:raise ValueError("Independent-slot plan cannot fit the declared batch budget")
    packs=[[None]*20 for _ in range(b)];counters=[0]*n
    for slot in range(20):
        assigned=[i for i in range(n) if capacity[i,n+slot]-residual[i,n+slot]>0]
        for j,i in enumerate(assigned):
            packs[j][slot]=dict(items[i],repeat=counters[i]);counters[i]+=1
    if counters!=[repeats]*n:raise AssertionError("Incomplete native repetitions")
    return packs

def make_plan(cohort,data,task,stage,selected=None):
    """This function sees identity/roles only, never any human outcome."""
    k=len(data["classes"]);lookup={(r["source_id"],float(r["noise_level"])):i for i,r in enumerate(data["samples"]["test_noisy"])}
    batches=[]
    def add(items,setting,phase):batches.append(dict(index=len(batches),items=items,setting=setting,phase=phase))
    if stage in ("screen","confirm"):
        sources=select_sources(cohort,task,stage)
        initial=select_sources(cohort,task,"screen")
        forbidden={r["source_id"]:[i] for i,r in enumerate(initial)}
        candidates=bank(task) if stage=="screen" else selected
        if not candidates or (stage=="confirm" and len(candidates)!=2):raise ValueError("Expected two frozen nominees")
        for setting in candidates:
            for noise in NOISES:
                items=[dict(s,split="test_noisy",index=lookup[s["source_id"],noise],noise_level=noise,repeat=0) for s in sources]
                packs=[items+[None]*(20-len(items))] if stage=="screen" else repeat_packs(items,3,forbidden)
                for pack in packs:add(pack,setting,stage)
    elif stage=="evaluate":
        if not selected or len(selected)!=1:raise ValueError("Final input selection must be frozen")
        setting=selected[0]
        items=[dict(split=s,index=i,source_id=r["source_id"],label=r["label"],role="final",repeat=0,noise_level=r["noise_level"]) for s in ("test_clean","test_noisy") for i,r in enumerate(data["samples"][s])]
        order=np.random.default_rng(0).permutation(len(items));items=[items[i] for i in order]
        for start in range(0,len(items),20):add(items[start:start+20]+[None]*max(0,20-len(items[start:start+20])),setting,"evaluate")
        clean=data["samples"]["test_clean"];high=data["samples"]["test_noisy"];noise=max(r["noise_level"] for r in high)
        ids=[s for c in range(k) for s in sorted(r["source_id"] for r in clean if r["label"]==c)[:4]]
        forbidden={it["source_id"]:[i%20] for i,it in enumerate(items) if it["split"]=="test_clean" and it["source_id"] in ids}
        # Same five native slots for clean/high-noise pairs.
        base=[dict(source_id=s,label=next(r["label"] for r in clean if r["source_id"]==s),role="repeat_check") for s in ids]
        packs=repeat_packs(base,5,forbidden)
        for split,rows,level in (("test_clean",clean,0.),("test_noisy",high,noise)):
            ix={r["source_id"]:i for i,r in enumerate(rows) if r["noise_level"]==level}
            for pack in packs:add([dict(it,split=split,index=ix[it["source_id"]],noise_level=level) if it else None for it in pack],setting,"repeat_check")
    else:raise ValueError(stage)
    expected={"screen":45,"confirm":40 if k==3 else 50,"evaluate":39 if k==3 else 52}[stage]
    if len(batches)!=expected:raise ValueError("Native plan exceeds declared coverage: "+str(len(batches)))
    result=dict(schema="human_pilot_native_plan_v1",task=task,stage=stage,seed=1729,batch_size=20,batches=batches,
        human_outcomes_included=False,native_random_policy="independent slots; fixed native seed; CRN paired across settings/noise")
    result["plan_sha256"]=fingerprint(result)
    return result
