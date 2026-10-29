"""Outcome-independent folds and pre-search human-to-human discrepancy bounds."""
from collections import Counter
from pathlib import Path
import numpy as np
from behavioral.pilot.common import rank,write,sha,fingerprint
from behavioral.pilot.observation import make_target,summary_distance

def folds(rows,kind,n=5):
    if kind not in ("subject","source"):raise ValueError("Expected subject or source grouping")
    result={}
    if kind=="subject":
        ids=sorted({r["subject_id"] for r in rows},key=lambda s:rank(s,"research:subject"))
        if len(ids)<n:raise ValueError("Insufficient subjects for grouped validation")
        for i,part in enumerate(np.array_split(ids,n)):
            for value in part:result[str(value)]=i
    else:
        labels={r["source_id"]:r["true_label_vision"] for r in rows}
        for label in sorted(set(labels.values())):
            ids=sorted((s for s,c in labels.items() if c==label),key=lambda s:rank(s,"research:source"))
            if len(ids)<n:raise ValueError("Each class needs at least five independent sources")
            for i,part in enumerate(np.array_split(ids,n)):
                for value in part:result[str(value)]=i
    return result

def human_ceiling(rows,k,output,repetitions=200,progress=None):
    output=Path(output)
    if output.exists():raise FileExistsError("Never replace the pre-search human benchmark")
    subjects=sorted({r["subject_id"] for r in rows})
    if len(subjects)!=20:raise ValueError("The registered study requires 20 subjects per task")
    reference=make_target(rows,k);rng=np.random.default_rng(0)
    sources={c:sorted({r["source_id"] for r in rows if r["true_label_vision"]==c}) for c in range(k)}
    records=[]
    for iteration in range(repetitions):
        shuffled=rng.permutation(subjects);left=set(shuffled[:10]);right=set(shuffled[10:]);targets=[]
        for allowed in (left,right):
            counts=Counter()
            for ids in sources.values():counts.update(rng.choice(ids,len(ids),replace=True).tolist())
            sample=[dict(r,_resample_weight=counts[r["source_id"]]) for r in rows if r["subject_id"] in allowed]
            targets.append(make_target(sample,k,reference.norms))
        a,b=targets;score=summary_distance(a,b.groups,b.matrix,b.continuous)
        score["time_quantile"]=(score["DT_quantile"]+score["RT_quantile"])/2
        records.append({key:score[key] for key in ("total","choice_jsd","DT_quantile","RT_quantile","time_quantile","confidence_quantile")})
        if progress and (iteration+1)%10==0:progress(dict(phase="human_benchmark",done=iteration+1,total=repetitions))
    thresholds={key:float(np.quantile([r[key] for r in records],.95)) for key in records[0]}
    result=dict(schema="pooled_human_benchmark_v1",subjects=20,human_trials=len(rows),repetitions=repetitions,seed=0,
        method="Random disjoint 10/10 subject split; independently resampled within-class sources; all noise levels kept together",
        thresholds_95=thresholds,norms=reference.norms,records=records,
        acceptance="Each choice/time/confidence error must be within its fixed human-to-human 95th percentile; reference/null comparisons and image relationships remain required",
        independent_final_test=False)
    write(output,result);return result
