"""Local, bounded pooled-human fitting of verified intrinsic Wang candidates."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target
from behavioral.pilot.comparison import fit_null,null_loss,neural_summary
from behavioral.research.screen_bank import run


def reference_candidate(prior,profiled_default=False):
    if not profiled_default:return prior.get('original')
    selected=prior.get('selected')
    if selected is None or selected['setting'].get('physical_candidate_id')!='original-circuit':raise ValueError('Profiled comparator must retain original Wang dynamics')
    from decision.extended import ExtendedCircuit
    if ExtendedCircuit.from_dict(selected['setting']['circuit'])!=ExtendedCircuit():raise ValueError('Profiled comparator changed recurrent dynamics')
    return selected


def default_case(case,profiled=False):
    return case['setting']['id']=='original-circuit' or profiled and case['setting'].get('physical_candidate_id')=='original-circuit'


def fit_task(human_root,bank_proof,task,output,benchmark,seconds=2700,reference_result=None,profiled_default_reference=False,joint_reference=False):
    human_root,bank_proof,output,benchmark=map(Path,(human_root,bank_proof,output,benchmark))
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+seconds
    def stamp(phase,**extra):
        write(output/'progress.json',dict(task=task,status='running',phase=phase,elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0,deadline-time.monotonic()),**extra))
    proof=read(bank_proof)
    if proof['status']!='verified':raise ValueError('Require a fully verified native bank')
    if joint_reference and (not proof.get('joint_search') or task not in proof.get('reference_settings',{})):raise ValueError('Joint comparison requires its registered unchanged reference setting')
    stage=output/'coarse';stage.mkdir(exist_ok=True)
    if not (stage/'human_benchmark.json').exists():shutil.copyfile(benchmark,stage/'human_benchmark.json')
    stamp('coarse_internal_cv');coarse=run(human_root,bank_proof,task,stage,seconds=max(1,min(900,deadline-time.monotonic())))
    if coarse['status']!='complete':
        result=dict(status='no_fittable_circuit_candidate',coarse=str(stage/'comparison.json'),goal_achieved=False)
        write(output/'result.json',result);write(output/'progress.json',dict(status=result['status'],task=task));return result
    # Give the preserved original circuit the same converged observation fit,
    # even when it is not one of the two promising intrinsic parameter sets.
    shortlist=dict(coarse);shortlist['nominees']=list(coarse['nominees'])
    reference=[case for case in coarse['cases'] if default_case(case,joint_reference) and 'aggregate' in case]
    if reference:
        best=min(reference,key=lambda c:c['aggregate']['total']);shortlist['nominees'].append({key:best[key] for key in ('setting','threshold_hz','confidence','aggregate')})
        # The extra reference uses the same readout-family profiling. Do not
        # attribute a gate-only change to intrinsic circuit optimization.
        seen=set();shortlist['nominees']=[v for v in shortlist['nominees'] if not (v['setting']['id'] in seen or seen.add(v['setting']['id']))]
    shortlist_path=output/'refine_shortlist.json';write(shortlist_path,shortlist)
    refined=output/'refined';refined.mkdir(exist_ok=True)
    if not (refined/'human_benchmark.json').exists():shutil.copyfile(benchmark,refined/'human_benchmark.json')
    stamp('converged_internal_cv');fitted=run(human_root,bank_proof,task,refined,refine=True,
        seconds=max(1,deadline-time.monotonic()),shortlist_from=shortlist_path)
    valid=[c for c in fitted['cases'] if c.get('status')=='converged' and 'aggregate' in c]
    if not valid:raise ValueError('No converged intrinsic candidate calibration; completed folds preserved')
    best=min(valid,key=lambda c:c['aggregate']['total'])
    entry=next(j for j in proof['jobs'] if j['task']==task);native=[r for r in read_endpoints(entry['endpoint_path']) if r['noise_level']>0]
    source_ids={r['source_id'] for r in native};humans=[r for r in load_rows(human_root,task) if r['source_id'] in source_ids]
    protocol=read(stage/'cv_protocol.json');null_folds=[];k=int(task[0])
    for kind,mapping in protocol['binding']['folds'].items():
        field='source_id' if kind=='source' else 'subject_id'
        for fold in range(5):
            train=[r for r in humans if mapping[r[field]]!=fold];test=[r for r in humans if mapping[r[field]]==fold]
            norms=make_target(train,k).norms;score=null_loss(make_target(test,k,norms),fit_null(train));score['time_quantile']=(score['DT_quantile']+score['RT_quantile'])/2
            null_folds.append(dict(grouping=kind,fold=fold,score=score))
    metrics=('total','choice_jsd','time_quantile','confidence_quantile');null={key:float(np.mean([r['score'][key] for r in null_folds])) for key in metrics}
    original=[c for c in valid if default_case(c,joint_reference)];reference=min(original,key=lambda c:c['aggregate']['total']) if original else None
    reference_provenance=None
    if reference is None and reference_result is not None:
        prior=read(reference_result)
        reference=reference_candidate(prior,profiled_default_reference)
        if prior['task']!=task or prior['status']!='complete' or reference is None:raise ValueError('Prior original-circuit comparator is incomplete')
        for name in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256'):
            if prior['coverage']['binding'][name]!=protocol['binding'][name]:raise ValueError('Prior comparator uses different human folds or objective')
        for name in ('gain','contrast','window_ms','evidence_case','mapping_sha256'):
            expected=proof['reference_settings'][task] if joint_reference else best['setting']
            if reference['setting'][name]!=expected[name]:raise ValueError('Original comparator sensory input differs')
        reference_provenance=dict(path=str(Path(reference_result).resolve()),sha256=sha(reference_result),
            source_component='selected_profiled_original_circuit' if profiled_default_reference else 'original',
            profiled_default_readout=profiled_default_reference)
    if joint_reference and reference is not None:
        expected=proof['reference_settings'][task]
        if any(reference['setting'][key]!=expected[key] for key in ('circuit','gain','contrast','window_ms','evidence_case','mapping_sha256')):raise ValueError('Joint comparator changed the registered reference model')
    bounds=read(benchmark)['thresholds_95'];accept={key:best['aggregate'][key]<=bounds[key] for key in metrics if key!='total'}
    chosen=[r for r in native if r['candidate']==best['setting']['id'] and r['threshold_hz']==best['threshold_hz']]
    result=dict(schema='intrinsic_wang_human_fit_v1',status='complete',task=task,selected={key:best[key] for key in ('setting','threshold_hz','confidence','aggregate')},
        original=None if reference is None else {key:reference[key] for key in ('setting','threshold_hz','confidence','aggregate')},
        original_comparator_provenance=reference_provenance,
        noise_only_null=dict(aggregate=null,folds=null_folds),registered_human_bounds={key:bounds[key] for key in metrics},
        within_human_bounds=accept,better_than_null=best['aggregate']['total']<null['total'],
        better_than_original=None if reference is None else best['aggregate']['total']<reference['aggregate']['total'],
        initial_criteria_met=all(accept.values()) and best['aggregate']['total']<null['total'] and reference is not None and best['aggregate']['total']<reference['aggregate']['total'],
        native=neural_summary(chosen,k),coverage=protocol,bank_sha256=sha(bank_proof),benchmark_sha256=sha(benchmark),
        wall_seconds=time.monotonic()-started,goal_achieved=False,
        remaining='Full noisy stimulus coverage, repeated independent neural trials, confidence relationships and final all-20 refit still required.')
    if joint_reference:result['comparison_scope']='Joint input and circuit optimization versus registered original global-temporal/Wang control; both use the same causal readout family and control eligibility.'
    if deadline-time.monotonic()>10:
        from behavioral.research.selected_report import refit_selected
        stamp('selected_pooled_observation_refit')
        pooled=refit_selected(human_root,bank_proof,result,output,deadline=deadline,
            progress=lambda detail:stamp('selected_pooled_observation_refit',**detail))
        result['pooled_refit']=dict(path=str((output/'pooled_refit.json').resolve()),status=pooled['status'],human_trials=pooled['human_trials'],full_human_trials=pooled['full_human_trials'])
    else:result['pooled_refit']=dict(status='not_run_budget')
    result['wall_seconds']=time.monotonic()-started
    write(output/'result.json',result)
    if deadline-time.monotonic()>20:
        from tools.audit_selected_relationships import audit
        stamp('held_out_observation_relationship_audit')
        # The audit binds this immutable result snapshot. Do not modify the
        # selected-fit file after writing its provenance into that report.
        audit(human_root,output,bank_proof,task,output/'relationship_audit')
    write(output/'progress.json',dict(status='complete',task=task,selected=best['setting']['id'],wall_seconds=result['wall_seconds']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','bank-proof','output','benchmark'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=float,default=2700)
    p.add_argument('--reference-result',type=Path)
    p.add_argument('--profiled-default-reference',action='store_true')
    p.add_argument('--joint-reference',action='store_true')
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):
            r=fit_task(a.human_root,a.bank_proof,a.task,a.output,a.benchmark,a.seconds,a.reference_result,a.profiled_default_reference,a.joint_reference)
    except Exception as exc:
        write(a.output/'progress.json',dict(status='failed_or_incomplete',task=a.task,error=type(exc).__name__+': '+str(exc)));raise
    print(json.dumps(dict(status=r['status'],task=a.task,selected=r.get('selected'),initial_criteria_met=r.get('initial_criteria_met'))))
