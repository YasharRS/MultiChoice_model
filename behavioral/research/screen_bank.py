"""Reuse a verified neural bank with all-20 internal source/subject CV.

Coarse moments rank candidates cheaply. Only a separately converged refinement
may supply the final observation parameters. No neural simulation is performed.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native
from .study import folds,human_ceiling
from .calibration import fit,score

METRICS=("total","choice_jsd","DT_quantile","RT_quantile","time_quantile","confidence_quantile")

def nominate_physical(cases,count=2):
    """Profile readout views without spending both slots on one neural circuit."""
    ranked=sorted((c for c in cases if 'aggregate' in c),key=lambda c:(c['aggregate']['total'],c['setting']['gain'],c['setting']['contrast'],c['setting']['window_ms'],abs(c['threshold_hz']-25)))
    nominees=[];physical=set()
    for case in ranked:
        identity=case['setting'].get('physical_candidate_id',case['setting']['id'])
        if identity not in physical:
            physical.add(identity);nominees.append({key:case[key] for key in ('setting','threshold_hz','confidence','aggregate')})
        if len(nominees)==count:break
    return nominees


def run(human_root,bank_proof,task,output,*,refine=False,seconds=7200,shortlist_from=None):
    human_root,bank_proof,output=map(Path,(human_root,bank_proof,output));output.mkdir(parents=True,exist_ok=True)
    proof=read(bank_proof)
    if proof["status"]!="verified" or proof["cohort_sha256"]!=sha(human_root/"cohort.json"):raise ValueError("Require a verified neural bank and unchanged human inputs")
    entry=next(j for j in proof["jobs"] if j["task"]==task);path=Path(entry["endpoint_path"])
    if sha(path)!=entry["endpoint_sha256"]:raise ValueError("Neural endpoint hash differs")
    rows=load_rows(human_root,task);k=int(task[0]);expected=10800 if k==3 else 14400
    if len(rows)!=expected or len({r["subject_id"] for r in rows})!=20:raise ValueError("Expected full pooled 20-subject data")
    started=time.monotonic();deadline=started+seconds
    def progress(**detail):
        phase=detail.pop("phase","pooled_internal_cv")
        value=dict(status="running",task=task,phase=phase,elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(output/"progress.json",value);print("RESEARCH_CPU "+json.dumps(value,separators=(",",":")),flush=True)
    benchmark=output/"human_benchmark.json"
    if not benchmark.exists():human_ceiling(rows,k,benchmark,progress=lambda r:progress(**r))
    native=[r for r in read_endpoints(path) if r["noise_level"]>0 and r["phase"]!="repeat_check"]
    sources={r["source_id"] for r in native};human=[r for r in rows if r["source_id"] in sources]
    maps={kind:folds(human,kind) for kind in ("source","subject")}
    binding=dict(cohort_sha256=sha(human_root/"cohort.json"),trials_sha256=sha(human_root/"trials.csv"),bank_sha256=sha(bank_proof),
        endpoint_sha256=sha(path),folds=maps,observation_sha256=sha(Path(__file__).parents[1]/"pilot/observation.py"),
        calibration_sha256=sha(Path(__file__).with_name("calibration.py")),screen_sha256=sha(__file__))
    eligibility=entry.get('threshold_eligibility')
    confidence_kinds=tuple(entry.get('allowed_confidence',('parametric','histogram')))
    if not confidence_kinds or len(set(confidence_kinds))!=len(confidence_kinds) or any(c not in ('parametric','histogram') for c in confidence_kinds):raise ValueError('Invalid locked confidence calibration family')
    if 'allowed_confidence' in entry:binding['allowed_confidence']=list(confidence_kinds)
    if eligibility is not None:binding['threshold_eligibility']=eligibility
    allowed=None
    if refine:
        if shortlist_from is None:raise ValueError("Refinement requires an explicit coarse shortlist")
        previous=read(shortlist_from)
        for key in ("cohort_sha256","trials_sha256","endpoint_sha256","folds","observation_sha256","calibration_sha256"):
            if previous["binding"][key]!=binding[key]:raise ValueError("Coarse shortlist provenance differs")
        ids={c["setting"]["id"] for c in previous["nominees"]};allowed=set()
        for candidate in ids:
            for confidence in confidence_kinds:
                valid=[c for c in previous["cases"] if c["setting"]["id"]==candidate and c["confidence"]==confidence and "aggregate" in c]
                if valid:
                    best=min(valid,key=lambda c:c["aggregate"]["total"])
                    allowed.add((candidate,best["threshold_hz"],confidence))
        if not allowed:raise ValueError("No valid coarse candidates to refine")
        binding["coarse_shortlist_sha256"]=sha(shortlist_from)
    write(output/"cv_protocol.json",dict(schema="pooled_internal_cv_v1",binding=binding,subjects=20,full_human_trials=len(rows),
        covered_human_trials=len(human),covered_sources=len(sources),source_fraction=len(sources)/len({r["source_id"] for r in rows}),
        former_holdouts_reused=True,independent_final_test=False,validation="five source folds and five subject folds; no per-subject model parameters"))
    settings={r["candidate"]:r["setting"] for r in native};cases=[]
    for candidate,setting in settings.items():
        thresholds=sorted({r["threshold_hz"] for r in native if r["candidate"]==candidate})
        for h in thresholds:
            if eligibility is not None and not eligibility.get(candidate,{}).get(str(h),False):
                for confidence in confidence_kinds:
                    background_failed=entry.get('background_crossings',{}).get(candidate,{}).get(str(h),0)>1
                    cases.append(dict(setting=setting,threshold_hz=h,confidence=confidence,
                        status='ineligible_background_crossing' if background_failed else 'ineligible_preferred_control',folds=[],
                        reason='More than one of twenty no-sensory circuits crossed this readout threshold' if background_failed else 'The registered preferred-input control did not meet its required response/accuracy/recall criteria'))
                continue
            ns=[r for r in native if r["candidate"]==candidate and r["threshold_hz"]==h]
            for confidence in confidence_kinds:
                if allowed is not None and (candidate,h,confidence) not in allowed:continue
                case=dict(setting=setting,threshold_hz=h,confidence=confidence,folds=[])
                for kind,mapping in maps.items():
                    field="source_id" if kind=="source" else "subject_id"
                    for fold in range(5):
                        if time.monotonic()>=deadline:raise TimeoutError("Pooled CV stage deadline; completed folds retained")
                        train=[r for r in human if mapping[r[field]]!=fold];validation=[r for r in human if mapping[r[field]]==fold]
                        nf=[r for r in ns if mapping[r["source_id"]]!=fold] if kind=="source" else ns
                        nv=[r for r in ns if mapping[r["source_id"]]==fold] if kind=="source" else ns
                        target=make_target(train,k);val=make_target(validation,k,target.norms)
                        destination=output/"folds"/candidate/f"h{h:g}-{confidence}-{kind}-{fold}.json"
                        identity=fingerprint(dict(binding=binding,candidate=candidate,threshold=h,confidence=confidence,kind=kind,fold=fold,refine=refine))
                        if destination.exists():
                            record=read(destination)
                            if record["input_sha256"]!=identity:raise ValueError("Immutable CV fold inputs changed")
                        else:
                            progress(candidate=candidate,threshold_hz=h,confidence=confidence,grouping=kind,fold=fold,cases_done=len(cases))
                            record=dict(input_sha256=identity,grouping=kind,fold=fold,training_trials=len(train),validation_trials=len(validation))
                            try:
                                calibrated=fit(target,make_native(nf,k),confidence,refine=refine,deadline=deadline,
                                    progress=lambda r:progress(candidate=candidate,threshold_hz=h,confidence=confidence,grouping=kind,fold=fold,**r))
                                record.update(status=calibrated["status"],calibration=calibrated)
                                if calibrated["status"] in ("converged","moment_coarse_only"):
                                    record["validation"]=score(val,make_native(nv,k),calibrated)
                            except ValueError as exc:record.update(status="not_fittable",reason=str(exc))
                            write(destination,record)
                        case["folds"].append(record)
                valid=[f for f in case["folds"] if "validation" in f]
                if len(valid)==10:
                    case["status"]="converged" if refine else "coarse_only"
                    case["aggregate"]={key:float(np.mean([r["validation"][key] for r in valid])) for key in METRICS}
                else:case["status"]="incomplete_or_invalid"
                cases.append(case);write(output/"cases_partial.json",dict(binding=binding,cases=cases))
    eligible=[c for c in cases if "aggregate" in c]
    result=dict(schema="pooled_neural_bank_cv_v1",status="complete",task=task,binding=binding,cases=cases,
        ranking_method="mean of five source and five subject validation folds; lower discrepancy wins",
        calibration_status="converged" if refine else "coarse_only",independent_final_test=False,wall_seconds=time.monotonic()-started)
    nominees=nominate_physical(eligible)
    result['nomination_unit']='physical_candidate_id, falling back to legacy candidate id; readout views share one slot'
    result["nominees"]=nominees
    if not nominees:result.update(status="failed",reason="No candidate has all ten valid calibration folds")
    write(output/"comparison.json",result);write(output/"progress.json",dict(status=result["status"],task=task,cases_done=len(cases),wall_seconds=result["wall_seconds"]))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("human-root","bank-proof","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--task",choices=("3class","4class"),required=True);p.add_argument("--refine",action="store_true");p.add_argument("--seconds",type=float,default=7200);p.add_argument("--shortlist-from",type=Path)
    a=p.parse_args();r=run(a.human_root,a.bank_proof,a.task,a.output,refine=a.refine,seconds=a.seconds,shortlist_from=a.shortlist_from)
    print(json.dumps(dict(status=r["status"],task=a.task,nominees=r["nominees"])))
