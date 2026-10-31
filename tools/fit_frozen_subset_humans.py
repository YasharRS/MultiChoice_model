"""Recalibrate two fixed R10 pipelines with nested, fold-specific observers.

Physical models/readouts stay locked. Confidence families are selected within
outer TRAIN, independently for each pipeline. This conditional subset analysis
does not undo earlier use of these images for pipeline development.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import fit_null,null_loss
from behavioral.research.study import folds
from behavioral.research import fast_observation
from behavioral.research.selected_report import descriptive
from tools.compare_frozen_subset_sampling import load
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,slim
from tools.fit_repeated_wang_humans import METRICS

CONFIDENCE=('parametric','histogram')
TIE_TOLERANCE=.001


def training_selection(human,native,k,grouping,deadline,stamp):
    """Receives only outer TRAIN humans and, for image folds, TRAIN paths."""
    mapping=folds(human,grouping,n=3);records=[]
    for kind in CONFIDENCE:
        scores=[]
        for fold in range(3):
            if time.monotonic()>=deadline:raise TimeoutError('Nested observer selection budget')
            train,nf=partition(human,native,grouping,mapping,fold,False)
            held,nv=partition(human,native,grouping,mapping,fold,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            calibration=fast_observation.fit(target,make_native(nf,k),kind,refine=False)
            scores.append(slim(fast_observation.score(validation,make_native(nv,k),calibration)))
            stamp('confidence_inner_screen',confidence=kind,inner_fold=fold)
        records.append(dict(confidence=kind,aggregate=mean_scores(scores),folds=scores))
    low=min(r['aggregate']['total'] for r in records)
    selected=min((r for r in records if r['aggregate']['total']<=low+TIE_TOLERANCE),
                 key=lambda r:CONFIDENCE.index(r['confidence']))
    return dict(selected_confidence=selected['confidence'],candidates=records,inner_folds=mapping,
        training_rows_sha256=fingerprint(human),native_rows_sha256=fingerprint(native),
        selection='Three inner folds of outer TRAIN; moment-based family screen, bounded refinement on outer TRAIN',
        tie_tolerance=TIE_TOLERANCE,tie_order=list(CONFIDENCE),physical_model_selected=False)


def run(reference_report,candidate_report,human_root,output,*,seconds=2700):
    reference_report,candidate_report,human_root,output=map(lambda p:Path(p).resolve(),
        (reference_report,candidate_report,human_root,output))
    if output.exists():raise FileExistsError('Keep every nested calibration attempt separately')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per task')
    started=time.monotonic();deadline=started+seconds
    lock,human,models,frozen=load(reference_report,candidate_report,human_root)
    k=int(lock['task'][0]);mapping={g:folds(human,g) for g in ('source','subject')}
    binding=dict(reference=str(reference_report),reference_sha256=sha(reference_report),
        candidate=str(candidate_report),candidate_sha256=sha(candidate_report),
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        human_rows_sha256=fingerprint(human),folds=mapping,confidence_families=list(CONFIDENCE),
        code_sha256=sha(__file__),input_checker_sha256=sha(ROOT/'tools/compare_frozen_subset_sampling.py'),
        scoring_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),
        calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        folding_sha256=sha(ROOT/'behavioral/research/study.py'),
        partition_sha256=sha(ROOT/'tools/fit_sustained_readout_humans.py'),
        score_helpers_sha256=sha(ROOT/'tools/fit_coupling_humans.py'),
        descriptive_sha256=sha(ROOT/'behavioral/research/selected_report.py'))
    output.mkdir(parents=True);write(output/'protocol.json',dict(binding=binding,task=lock['task'],
        subjects=20,human_trials=len(human),noisy_images=len(models['reference']['rows'])//10,
        native_paths_per_model=len(models['reference']['rows']),neural_repeats_per_image=10,
        fixed_physical_models=True,new_hypotheses=False,
        interpretation='Nested observer validation conditional on two previously developed fixed pipelines; not independent end-to-end or new-population validation',
        formal_human_fit_acceptance=False))
    def stamp(phase,**detail):
        value=dict(status='running',task=lock['task'],phase=phase,elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(output/'progress.json',value);print('R10_OBSERVER '+json.dumps(value),flush=True)
    records=[]
    for grouping,groups in mapping.items():
        for fold in range(5):
            train,_=partition(human,[],grouping,groups,fold,False)
            held,_=partition(human,[],grouping,groups,fold,True)
            record=dict(grouping=grouping,fold=fold,training_rows_sha256=fingerprint(train),
                heldout_rows_sha256=fingerprint(held),models={},status='converged')
            for name,model in models.items():
                folder=output/f'{grouping}_{fold}'/name
                _,nf=partition(human,model['rows'],grouping,groups,fold,False)
                _,nv=partition(human,model['rows'],grouping,groups,fold,True)
                emit=lambda phase,**details:stamp(phase,grouping=grouping,fold=fold,model=name,**details)
                selection=training_selection(train,nf,k,grouping,deadline,emit)
                write(folder/'selection.json',selection)
                target=make_target(train,k)
                calibration=fast_observation.fit(target,make_native(nf,k),selection['selected_confidence'],
                    refine=True,deadline=deadline,progress=lambda detail:emit('outer_training_calibration',**detail))
                part=dict(status=calibration['status'],confidence=selection['selected_confidence'],calibration=calibration,
                    selection_sha256=sha(folder/'selection.json'),native_training_sha256=fingerprint(nf),
                    native_validation_sha256=fingerprint(nv))
                if calibration['status']=='converged':
                    validation=make_target(held,k,target.norms)
                    part['validation']=slim(fast_observation.score(validation,make_native(nv,k),calibration))
                else:record['status']='incomplete_or_nonconverged'
                record['models'][name]=part;write(folder/'result.json',part)
            validation=make_target(held,k,make_target(train,k).norms)
            null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2
            record['noise_only_null']=slim(null);records.append(record)
            write(output/f'{grouping}_{fold}'/'result.json',record)
            write(output/'partial.json',dict(binding=binding,folds=records,status='partial'))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_fixed_r10_pipeline_observers_v1',status='complete' if complete else 'incomplete_or_nonconverged',
        task=lock['task'],binding=binding,folds=records,physical_model_selection=False,
        confidence_family_selection_nested=True,full_stimulus_evaluation=False,
        independent_end_to_end_validation=False,formal_human_fit_acceptance=False,goal_complete=False,
        native_seeds_paired=models['reference']['layout'].paired_with(models['candidate']['layout']),
        new_neural_trials=0,snn_or_circuit_changed=False)
    if complete:
        result['aggregate']={name:mean_scores([r['models'][name]['validation'] for r in records]) for name in models}
        result['candidate_minus_reference']={m:result['aggregate']['candidate'][m]-result['aggregate']['reference'][m] for m in METRICS}
        result['noise_only_null']=mean_scores([r['noise_only_null'] for r in records])
        write(output/'result_before_pooled_refits.json',result)
        result['pooled_refits']={}
        for name,model in models.items():
            emit=lambda phase,**details:stamp(phase,model=name,**details)
            selection=training_selection(human,model['rows'],k,'source',deadline,emit)
            write(output/name/'pooled_selection.json',selection)
            n=make_native(model['rows'],k);target=make_target(human,k)
            cal=fast_observation.fit(target,n,selection['selected_confidence'],refine=True,deadline=deadline,
                progress=lambda detail:emit('pooled_observation_refit',**detail))
            pooled=dict(status=cal['status'],calibration=cal,selection=selection,not_cross_validated_fit=True)
            if cal['status']=='converged':
                detail,_=descriptive(human,n,cal);pooled.update(descriptive=detail,training=slim(fast_observation.score(target,n,cal)))
            write(output/name/'pooled_refit.json',pooled)
            result['pooled_refits'][name]=cal['status']
        result['pooled_refits_complete']=all(s=='converged' for s in result['pooled_refits'].values())
    result['wall_seconds']=time.monotonic()-started
    write(output/'result.json',result);stamp('complete' if complete else 'incomplete_or_nonconverged')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference-report','candidate-report','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):
            r=run(a.reference_report,a.candidate_report,a.human_root,a.output,seconds=a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():
            write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps({k:r.get(k) for k in ('status','task','candidate_minus_reference')}))
