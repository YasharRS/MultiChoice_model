"""A new 20/20 cohort derived from, and bound to, the preserved native audit."""
from __future__ import annotations
import csv,math,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from behavioral.contract import PINNED_ANALYSIS_COMMIT,VISION_CLASSES,TIMING_CONTRACT
from .common import read,write,sha,rank,fingerprint,NOISES

def prepare(audit_root,output):
    audit_root=Path(audit_root);output=Path(output)
    if output.exists():raise FileExistsError(output)
    audit=read(audit_root/"audit.json");split=read(audit_root/"split_manifest.json")
    if audit["repository"]["pinned_commit"]!=PINNED_ANALYSIS_COMMIT or audit["rows_total"]!=26640:raise ValueError("Human audit version differs")
    for name in ("trials.csv","split_manifest.json"):
        if sha(audit_root/name)!=audit["outputs"][name]["sha256"]:raise ValueError("Preserved human observations changed")
    with (audit_root/"trials.csv").open(encoding="utf-8",newline="") as f:original=list(csv.DictReader(f))
    tasks={};selected=set();excluded=[]
    all_dev_sources={r["source_id"]:r["class_name"] for r in original if r["source_split"]=="development_source"}
    inner_sources={}
    for name in sorted(set(all_dev_sources.values())):
        ids=sorted((s for s,c in all_dev_sources.items() if c==name),key=lambda s:rank(s,"pilot:inner-source:"+name))
        count=math.ceil(.2*len(ids));inner_sources[name]=dict(inner_validation=ids[:count],inner_fit=ids[count:])
    for task in ("3class","4class"):
        rows=[r for r in original if r["task"]==task]
        dev=sorted({r["subject_id"] for r in rows if r["subject_split"]=="development_subject"},key=lambda s:rank(s,"subject:"+task))[:16]
        hold=sorted({r["subject_id"] for r in rows if r["subject_split"]=="holdout_subject"},key=lambda s:rank(s,"subject:"+task))[:4]
        if len(dev)!=16 or len(hold)!=4 or set(dev)&set(hold):raise ValueError("Cohort group counts differ")
        inner=sorted(dev,key=lambda s:rank(s,"pilot:inner-subject:"+task));selected.update(dev+hold)
        excluded.extend(sorted({r["subject_id"] for r in rows}-set(dev+hold)))
        sources={role:{name:inner_sources[name][role] for name in VISION_CLASSES[task]} for role in ("inner_fit","inner_validation")}
        tasks[task]=dict(classes=list(VISION_CLASSES[task]),development_subjects=dev,holdout_subjects=hold,
                         inner_fit_subjects=inner[4:],inner_validation_subjects=inner[:4],sources=sources)
    numeric=("decision_time_s","reaction_time_s","confidence_0_100","noise_level")
    rows=[]
    for source in original:
        if source["subject_id"] not in selected:continue
        r=dict(source);t=tasks[r["task"]]
        for name in numeric:r[name]=float(r[name]) if r[name]!="" else None
        for name in ("true_label_vision","choice_vision"):r[name]=int(float(r[name])) if r[name]!="" else None
        r["correct"]=r["choice_vision"]==r["true_label_vision"]
        k=len(t["classes"]);d,rt,c=(r[n] for n in numeric[:3])
        valid=(r["noise_level"] in NOISES and r["vision_match_status"]=="matched" and
            all(v is not None and math.isfinite(v) for v in (d,rt,c)) and d>0 and rt>=d and 0<=c<=100 and
            r["choice_vision"] is not None and 0<=r["choice_vision"]<k and r["class_name"]==t["classes"][r["true_label_vision"]])
        r["pilot_valid"]=bool(valid)
        sub="inner_fit" if r["subject_id"] in t["inner_fit_subjects"] else "inner_validation" if r["subject_id"] in t["inner_validation_subjects"] else "final_holdout"
        src="final_holdout" if r["source_split"]=="holdout_source" else "inner_validation" if r["source_id"] in t["sources"]["inner_validation"][r["class_name"]] else "inner_fit"
        r["pilot_subject_role"]=sub;r["pilot_source_role"]=src
        r["pilot_role"]="inner_fit" if sub==src=="inner_fit" else "inner_validation" if sub==src=="inner_validation" else "inner_cross" if "final_holdout" not in (sub,src) else "final_holdout"
        rows.append(r)
    if len(rows)!=25200 or len({r["trial_id"] for r in rows})!=25200:raise ValueError("Expected 25,200 unique observations")
    # Outcomes from held-out subjects or sources never set preprocessing cutoffs.
    cutoffs={}
    for task,t in tasks.items():
        fit=[r for r in rows if r["task"]==task and r["pilot_role"]=="inner_fit" and r["pilot_valid"]]
        if not fit:raise ValueError("No valid inner-fit observations; check audit schema")
        cutoffs[task]={name:np.quantile([r[name] for r in fit],[.01,.99]).tolist() for name in numeric[:2]}
        t["rows"]=sum(r["task"]==task for r in rows);t["valid_rows"]=sum(r["task"]==task and r["pilot_valid"] for r in rows)
        t["role_counts"]=dict(Counter(r["pilot_role"] for r in rows if r["task"]==task))
    for r in rows:
        flags=[]
        for name,(lo,hi) in cutoffs[r["task"]].items():
            if r[name] is not None and not lo<=r[name]<=hi:flags.append(name+"_outside_fit_1_99pct")
        r["pilot_flags"]="|".join(flags);r["pilot_used_for_joint_fit"]=r["pilot_valid"] and r["pilot_role"]=="inner_fit"
    output.mkdir(parents=True)
    with (output/"trials.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(schema="human_pilot_cohort_v1",seed=0,rows=len(rows),tasks=tasks,excluded_subjects=excluded,
        source_audit_sha256=sha(audit_root/"audit.json"),source_trials_sha256=sha(audit_root/"trials.csv"),
        source_split_sha256=sha(audit_root/"split_manifest.json"),source_commit=PINNED_ANALYSIS_COMMIT,
        original_reservations=split,fit_only_time_flag_cutoffs=cutoffs,time_unit="seconds",confidence_scale=[0,100],
        timing_contract=TIMING_CONTRACT,raw_values_rescaled=False,automatic_outlier_exclusion=False,
        trials_sha256=sha(output/"trials.csv"),rows_per_task={task:t["rows"] for task,t in tasks.items()})
    write(output/"cohort.json",result)
    return result

def load_rows(root,task=None,role=None):
    root=Path(root);manifest=read(root/"cohort.json")
    if sha(root/"trials.csv")!=manifest["trials_sha256"]:raise ValueError("Preprocessed trial table changed")
    with (root/"trials.csv").open(encoding="utf-8",newline="") as f:rows=list(csv.DictReader(f))
    result=[]
    for r in rows:
        if task and r["task"]!=task:continue
        if role and r["pilot_role"]!=role:continue
        if r["pilot_valid"]!="True":continue
        for name in ("decision_time_s","reaction_time_s","confidence_0_100","noise_level"):r[name]=float(r[name])
        for name in ("true_label_vision","choice_vision"):r[name]=int(r[name])
        r["correct"]=r["correct"]=="True";result.append(r)
    return result

def permitted_rows(root,task,role,sources=None):
    if role not in ("inner_fit","inner_validation","all_development","holdout_subject","holdout_source","holdout_subject_and_source"):raise ValueError("Unknown human split")
    rows=load_rows(root,task)
    if role.startswith("inner_"):rows=[r for r in rows if r["pilot_role"]==role]
    else:rows=[r for r in rows if r["evaluation_partition"]==("fit_candidate" if role=="all_development" else role)]
    if sources is not None:
        allowed=set(sources);rows=[r for r in rows if r["source_id"] in allowed]
    return rows
