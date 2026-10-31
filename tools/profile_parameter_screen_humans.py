"""Compare predictive policies without handicapping either intrinsic circuit.

The matched-readout causal comparison remains intact. Each physical circuit's
own coarse TRAIN-fold policy is refined here; already-converged conditional
fits are reused by reference, never relabeled as new fits. Total local fitting
time shares the original45minute cap, with60seconds charged for overhead.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time,shutil,math
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.screen_bank import run,nominate_physical
from tools.fit_parameter_screen_humans import summarize


def policy_plan(coarse,refined):
    nominees=nominate_physical(coarse['cases'])
    if len(nominees)!=2 or {n['setting']['physical_candidate_id'] for n in nominees}!={
            c['setting']['physical_candidate_id'] for c in refined['cases']}:
        raise ValueError('The same two measured intrinsic circuits are required')
    selected={n['setting']['id'] for n in nominees}
    available={c['setting']['id'] for c in refined['cases'] if c.get('status')=='converged'}
    return nominees,[n for n in nominees if n['setting']['id'] not in available],selected


def same_protocol(first,second):
    for key in ('cohort_sha256','trials_sha256','bank_sha256','endpoint_sha256','folds',
                'observation_sha256','calibration_sha256','screen_sha256'):
        if first[key]!=second[key]:raise ValueError('Conditional human/native/calibration protocol changed: '+key)


def prior_profile_cost(receipt_path,source_fit):
    if receipt_path is None:return 0.
    receipt=read(receipt_path);seconds=float(receipt['charged_seconds'])
    if (receipt.get('schema')!='local_profile_failed_attempt_cost_v1' or not math.isfinite(seconds) or seconds<=0
            or receipt['source_matched_fit_sha256']!=sha(Path(source_fit)/'result.json')
            or sha(receipt['failed_progress_path'])!=receipt['failed_progress_sha256']):
        raise ValueError('Preserved failed attempt and its existing-stage cost required')
    return seconds


def profile(human_root,bank_path,source_fit,benchmark,output,prior_attempt_receipt=None):
    # Relative Windows paths can exceed MAX_PATH before '..' is collapsed.
    # Keep a short refinement folder and use canonical absolute output paths.
    human_root,bank_path,source_fit,benchmark,output=(Path(p).resolve() for p in (human_root,bank_path,source_fit,benchmark,output))
    if output.exists():raise FileExistsError('Keep every predictive policy comparison immutable')
    source=read(source_fit/'result.json');coarse=read(source_fit/'coarse/comparison.json');refined=read(source_fit/'refined/comparison.json')
    if (source.get('schema')!='paired_intrinsic_R3_human_fit_v1' or source.get('status')!='complete'
            or source['source_bank_sha256']!=sha(bank_path) or source['refined_sha256']!=sha(source_fit/'refined/comparison.json')
            or source['benchmark_sha256']!=sha(benchmark)):
        raise ValueError('Completed matched comparison and unchanged neural bank/bounds required')
    locked=source_fit/'shared_readout_shortlist.json'
    if sha(locked)!=source['shortlist_sha256']:raise ValueError('Original coarse selection record changed')
    selection=read(locked)
    if any(coarse[key]!=selection[key] for key in coarse if key!='nominees'):
        raise ValueError('Retained coarse results differ from the completed matched-fit selection')
    same_protocol(coarse['binding'],refined['binding'])
    nominees,missing,selected=policy_plan(coarse,refined)
    previous_profile_seconds=prior_profile_cost(prior_attempt_receipt,source_fit)
    charged=float(coarse['wall_seconds'])+float(refined['wall_seconds'])+60.+previous_profile_seconds
    if not math.isfinite(charged) or charged<60:raise ValueError('Finite retained prior fitting costs required')
    remaining=2700.-charged
    if remaining<=0 and missing:raise TimeoutError('The original local stage has no budget for additional policy fits')
    output.mkdir(parents=True);started=time.monotonic();deadline=started+max(0,remaining)
    sources=[(source_fit/'refined/comparison.json',refined)]
    write(output/'progress.json',dict(status='running',task=source['task'],phase='predictive_policy_comparison',
        prior_local_seconds_charged=charged,remaining_seconds=max(0,remaining),missing_policies=[n['setting']['id'] for n in missing]))
    if missing:
        shortlist=dict(coarse,nominees=missing,purpose='Predictive policy refinement; do not restrict the original to the alternative circuit threshold')
        shortlist_path=output/'shortlist.json';write(shortlist_path,shortlist)
        target=output/'refine';target.mkdir();shutil.copyfile(benchmark,target/'human_benchmark.json')
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=max(0,deadline-time.monotonic())):
            seconds=deadline-time.monotonic()
            if seconds<=0:raise TimeoutError('Queue waiting consumed the remaining original local fitting budget')
            run(human_root,bank_path,source['task'],target,refine=True,seconds=seconds,shortlist_from=shortlist_path)
        additional=read(target/'comparison.json');same_protocol(refined['binding'],additional['binding'])
        sources.append((target/'comparison.json',additional))
    cases=[];bindings={}
    for path,value in sources:
        for case in value['cases']:
            if case['setting']['id'] not in selected:continue
            cases.append(case);bindings[(case['setting']['id'],case['confidence'])]=dict(path=str(path.resolve()),sha256=sha(path))
    result=summarize(cases,read(benchmark)['thresholds_95'])
    for model in result['models'].values():model['source_cv']=bindings[model['setting']['id'],model['confidence']]
    policies={name:dict(threshold_hz=c['threshold_hz'],margin_hz=c['setting']['readout_margin_hz'],
                       gate_fraction=c['setting']['readout_gate_fraction']) for name,c in result['models'].items()}
    same=len({json.dumps(v,sort_keys=True) for v in policies.values()})==1
    result.update(schema='profiled_intrinsic_R3_predictive_fit_v1',task=source['task'],source_bank_sha256=sha(bank_path),
        source_matched_fit=str((source_fit/'result.json').resolve()),source_matched_fit_sha256=sha(source_fit/'result.json'),
        source_coarse_sha256=sha(source_fit/'coarse/comparison.json'),benchmark_sha256=sha(benchmark),
        selected_policy_nominees=nominees,readout_per_model=policies,same_readout_for_both_circuits=same,
        prior_local_seconds_charged=charged,additional_wall_seconds=time.monotonic()-started,
        previous_failed_profile_seconds_charged=previous_profile_seconds,
        original_local_stage_budget_seconds=2700.,new_neural_simulations=0,
        interpretation='Predictive comparison after the same internal coarse policy search for each physical circuit. A difference can include readout-policy changes; the separate matched comparison isolates circuit effects on choices/latencies. Same20 humans, exploratory R3, no full-fit acceptance.',
        policy_preselection_not_global_optimization=True,full_human_fit_acceptance_met=False,goal_achieved=False)
    write(output/'result.json',result)
    write(output/'progress.json',dict(status=result['status'],task=source['task'],phase='predictive_policy_comparison',
        wall_seconds=time.monotonic()-started,goal_complete=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','bank-path','source-fit','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prior-attempt-receipt',type=Path)
    a=p.parse_args()
    try:r=profile(a.human_root,a.bank_path,a.source_fit,a.benchmark,a.output,a.prior_attempt_receipt)
    except Exception as exc:
        if not isinstance(exc,FileExistsError):write(a.output/'progress.json',dict(status='failed_or_incomplete',
            phase='predictive_policy_comparison',error=type(exc).__name__+': '+str(exc),goal_complete=False))
        raise
    print(json.dumps(dict(task=r['task'],status=r['status'],readout_per_model=r['readout_per_model'],delta=r.get('delta_candidate_minus_original'))))
