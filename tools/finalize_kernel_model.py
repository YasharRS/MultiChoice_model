"""Separate kernel follow-up; immutable parent finalize_coupling_model.py SHA256 6176d18b3adb5867ffe9eaf545a9286543948c36c8473526362b022418e451fb.
Nomination for neural replication is not human-fit acceptance.
"""
"""Lock a deployment candidate after independently reviewed nested validation.

Selection uses source-grouped folds inside the pooled cohort; the observation
layer is then refitted on those twenty people's covered trials. These training
scores are not new validation or proof of a good human fit. Neural confirmation
must use independently generated paths with the exact locked readout.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native
from behavioral.research import fast_observation
from tools.fit_kernel_humans import load_bank,choose_inner


def checked_review(fit_path,review_path):
    fit,review=read(fit_path),read(review_path)
    expected={(kind,i) for kind in ('source','subject') for i in range(5)}
    if (fit['status']!='complete' or review['status']!='verified' or
            review['proof']['fit_result_sha256']!=sha(fit_path) or
            review['proof']['bank_sha256']!=fit['binding']['bank_sha256'] or
            {(r['grouping'],r['fold']) for r in fit['folds']}!=expected or len(fit['folds'])!=10 or
            any(r['status']!='converged' for r in fit['folds'])):
        raise ValueError('Ten converged, independently reconstructed outer folds are required')
    if review.get('schema') != 'verified_nested_kernel_human_review_v1':
        raise ValueError('Independently reviewed kernel comparison required')
    aggregate = review['aggregate']; reference = aggregate['reference']; selected = aggregate['selected']
    components = ('choice_jsd', 'time_quantile', 'confidence_quantile')
    if (selected['total'] > .95 * reference['total'] or
            any(selected[key] >= reference[key] or selected[key] >= review['noise_only_null'][key] for key in components)):
        raise ValueError('R10 nomination requires at least5percent relative total improvement and all three components better than reference and null')
    return fit,review


def finalize(fit_path,review_path,human_root,output,seconds=2700):
    fit_path,review_path,human_root,output=map(lambda p:Path(p).resolve(),(fit_path,review_path,human_root,output))
    if output.exists():raise FileExistsError('Preserve every deployment-lock preparation')
    if not 0<seconds<=2700:raise ValueError('At most45minutes for local deployment calibration')
    fit,review=checked_review(fit_path,review_path);binding=fit['binding'];bank_path=Path(binding['bank'])
    if sha(bank_path)!=binding['bank_sha256']:raise ValueError('Reviewed native bank changed')
    bank,human,native,controls,coverage=load_bank(bank_path,human_root);k=int(bank['task'][0])
    if sha(human_root/'trials.csv')!=binding['trials_sha256']:raise ValueError('Human observations changed')
    from tools.background_constraints import eligible_views
    eligible=eligible_views(bank,controls,binding.get('background_constraint'))
    if eligible!=binding['eligible_views']:raise ValueError('Technical control eligibility changed')
    output.mkdir(parents=True);started=time.monotonic();deadline=started+seconds
    provenance={str(p):sha(p) for p in (fit_path,review_path,bank_path,human_root/'trials.csv',human_root/'cohort.json')}
    write(output/'input_bindings.json',provenance)
    def stamp(phase,**details):
        value=dict(status='running',phase=phase,task=bank['task'],elapsed_seconds=time.monotonic()-started,
                   remaining_seconds=max(0,deadline-time.monotonic()))
        value.update(details)
        write(output/'progress.json',value);print('FINAL_CALIBRATION '+json.dumps(value),flush=True)
    try:
        selection=choose_inner(human,native,'source',bank['views'],eligible,k,deadline,stamp,
                               lambda name,value:write(output/name,value))
        write(output/'selection.json',selection)
        target=make_target(human,k);parameters={}
        reference=binding['reference_view']
        pairs=[('reference',reference,'parametric'),('selected',selection['selected_view'],selection['selected_confidence'])]
        for name,v,kind in pairs:
            stamp('refit_all20_covered_trials',model=name,view=bank['views'][v]['id'],confidence=kind)
            cal=fast_observation.fit(target,make_native(native[v],k),kind,refine=True,deadline=deadline,
                progress=lambda detail:stamp('refit_all20_covered_trials',model=name,**detail))
            if cal['status']!='converged':raise ValueError('No converged all20 observation calibration')
            parameters[name]=dict(view=bank['views'][v],confidence=kind,calibration=cal)
            write(output/(name+'_calibration.json'),parameters[name])
        if any(sha(p)!=digest for p,digest in provenance.items()):raise ValueError('Input changed during selection/refitting')
        selected=parameters['selected'];view=selected['view'];candidate=view['setting']
        rows=native[selection['selected_view']];sources=sorted({r['source_id'] for r in rows})
        result=dict(schema='reviewed_coupling_deployment_lock_v1',status='locked_for_independent_native_sampling',task=bank['task'],
            bank=str(bank_path),bank_sha256=sha(bank_path),source_jobs=bank['source_jobs'],source_jobs_sha256=bank['source_jobs_sha256'],
            source_proof=bank['source_proof'],source_proof_sha256=bank['source_proof_sha256'],
            reviewed_cv=str(review_path),reviewed_cv_sha256=sha(review_path),fit_result=str(fit_path),fit_result_sha256=sha(fit_path),
            cohort_sha256=binding['cohort_sha256'],trials_sha256=binding['trials_sha256'],training_rows_sha256=fingerprint(human),
            selection=str(output/'selection.json'),selection_sha256=sha(output/'selection.json'),
            candidate=candidate,readout={key:view[key] for key in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')},
            confidence_kind=selected['confidence'],calibrations=parameters,coverage=coverage,source_ids=sources,
            technical_controls_eligible=True,selection_grouping='source',selection_folds=3,
            selection_is_pooled_training=True,new_validation_performed=False,new_neural_trials=0,
            training_scores_are_acceptance_evidence=False,full_stimulus_evaluation=False,
            independent_final_test=False,all20_refit_on_covered_stimuli_only=True,
            required_next_step='Exact locked sustained/legacy readout on fresh neural repetitions; no silent threshold-gate substitution',
            code_sha256=sha(__file__),fit_code_sha256=binding['code_sha256'],goal_complete=False)
        if binding.get('background_constraint'):
            result.update(background_constraint=binding['background_constraint'],fit_pipeline_tool=binding['pipeline_tool'],
                technical_controls_are_development=True,independent_future_control_confirmation_required=True)
        write(output/'deployment_lock.json',result)
        stamp('complete',status='locked_for_independent_native_sampling');return result
    except Exception as exc:
        stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','review','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=2700):r=finalize(a.fit,a.review,a.human_root,a.output)
    print(json.dumps(dict(status=r['status'],task=r['task'],candidate=r['candidate'],readout=r['readout'],goal_complete=False)))
