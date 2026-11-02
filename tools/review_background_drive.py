"""Independently replay TRAIN selection, then score all original held folds."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_observation import make_target,score
from tools.fit_background_drive import checked_inputs,REFERENCE
from tools.screen_collapsing_readout import inner_blocks,choice_metrics
from tools.summarize_pooled_human_fit import METRICS,summarize_records,learn_noimage,predict_noimage,metrics_for_prediction,score_curves,ratios
from tools.summarize_staged_pooled_fit import replay_case,complete_arm,paired_comparison
from tools.review_shared_variability_adaptive import joint_score
from tools.kaggle_parallel_vision import write_json


def independently_select(metrics,eligible):
    base=metrics[REFERENCE]['parametric']['total']
    allowed=[n for n in metrics if eligible[n] and (n==REFERENCE or metrics[n]['parametric']['total']<base-1e-12)]
    low=min(metrics[n]['parametric']['total'] for n in allowed)
    tied=[n for n in allowed if metrics[n]['parametric']['total']<=low+1e-12]
    return REFERENCE if REFERENCE in tied else min(tied)


def same_number(left,right):
    if left is None or right is None:return left is None and right is None
    return math.isfinite(left) and math.isfinite(right) and abs(left-right)<=1e-10


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent review attempt')
    ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan_path'])
    if ledger['status']!='complete' or sha(ledger['plan_path'])!=ledger['plan_sha256']:raise ValueError('Complete bounded selection ledger required')
    for name,d in plan['source_sha256'].items():
        if sha(ROOT/name)!=d:raise ValueError('Selection/scoring source changed')
    if sha(plan['native_bank']['path'])!=plan['native_bank']['sha256']:raise ValueError('Verified native bank changed')
    protocol,bank,cached,native=checked_inputs(plan['native_bank']['path'])
    people_all=read_rows(protocol['dataset']['trials_path']);tasks={};selection_proofs=[];train_proofs=[];held_proofs=[]
    for task in ('3class','4class'):
        k=int(task[0]);people=[r for r in people_all if r['task']==task]
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if attempt['returncode']!=0 or sha(attempt['result_path'])!=attempt['result_sha256']:raise ValueError('Selection result changed')
        fitted=read(attempt['result_path'])
        if fitted['status']!='ownTRAIN_native_parameter_selection_locked' or len(fitted['contexts'])!=10:raise ValueError('Exactly ten locked ownTRAIN decisions required')
        data=dict(classes=protocol['tasks'][task]['classes'],human_rows=len(people),native_repeats_per_image=1,
            selected_settings_by_grouping={},new_observer_fits=0,confidence_arms_share_native_setting=True)
        for grouping in ('source','subject'):
            arms={a:{c:[] for c in ('histogram','parametric')} for a in ('selected','reference')};nulls=[];names=[]
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context=next(c for c in fitted['contexts'] if c['grouping']==grouping and c['fold']==fold['fold'])
                cache=next(c for c in cached[task]['contexts'] if c['grouping']==grouping and c['fold']==fold['fold'])
                train,held,nf,nv=split(people,native[task][REFERENCE]['rows'],fold,grouping)
                if context['train_signature']!=fold['train_signature'] or context['held_outcomes_used']:raise ValueError('Foreign TRAIN context or held-out selection')
                reference=read(context['reference_case']['path'])
                if (context['reference_case']!=cache['reference_case'] or sha(context['reference_case']['path'])!=context['reference_case']['sha256']
                        or reference['calibrations']!=cache['reference_calibrations']):raise ValueError('Reference observer was changed or refitted')
                target=make_target(train,k,norms=fold['norms']);validation=make_target(held,k,norms=fold['norms'])
                if set(cache['sources'])!={r['source_id'] for r in train}:
                    raise ValueError('Cached native selection includes sources outside this TRAIN')
                if (cache['target']['groups']!=[list(g) for g in target.groups]
                        or not np.array_equal(np.asarray(cache['target']['matrix']),target.matrix)
                        or any(not np.array_equal(np.asarray(cache['target']['means'][n]),target.means[n]) for n in ('DT','RT','C'))):
                    raise ValueError('Cached sufficient statistics changed the original human targets')
                blocks=inner_blocks(train,k);subsets=[[r for r in train if r['source_id'] in b] for b in blocks]
                baseline=choice_metrics(train,native[task][REFERENCE]['rows'],fold['norms'],k)
                base_blocks=[choice_metrics(s,native[task][REFERENCE]['rows'],fold['norms'],k) for s in subsets]
                metrics={};eligible={}
                for name,entry in native[task].items():
                    saved=context['selection']['points'][name]
                    pooled=choice_metrics(train,entry['rows'],fold['norms'],k)
                    values=[choice_metrics(s,entry['rows'],fold['norms'],k) for s in subsets]
                    improvements=[1-a['choice_jsd']/b['choice_jsd'] if b['choice_jsd']>0 else 0. for a,b in zip(values,base_blocks)]
                    qualifying=sum(v>=.05 for v in improvements)
                    allowed=name==REFERENCE or (entry['readout_eligible'] and qualifying>=3
                        and all(math.isfinite(pooled[n]) and pooled[n]<=baseline[n]+.001 for n in ('choice_jsd','accuracy_mae')))
                    if bool(allowed)!=saved['eligible'] or qualifying!=saved['qualifying_blocks']:
                        raise ValueError('Independent original-row TRAIN gate differs')
                    if not np.allclose(improvements,saved['improvements'],rtol=0,atol=1e-10):raise ValueError('Inner TRAIN improvements differ')
                    metrics[name]={};_,_,ntrain,_=split(people,entry['rows'],fold,grouping)
                    for kind,calibration in reference['calibrations'].items():
                        if calibration['status']!='converged':raise ValueError('Invalid cached report mapping')
                        actual=score(target,make_native(ntrain,k),calibration);metrics[name][kind]=actual
                        if any(not same_number(actual[m],saved['training'][kind][m]) for m in ('total',*METRICS)):
                            raise ValueError('Original-row mean arithmetic differs from fast TRAIN scoring')
                        train_proofs.append(dict(task=task,grouping=grouping,fold=fold['fold'],candidate=name,confidence=kind,
                            total=actual['total'],new_fit=False,reference_case_sha256=context['reference_case']['sha256']))
                    eligible[name]=bool(allowed)
                selected=independently_select(metrics,eligible)
                if selected!=context['selection']['selected']:raise ValueError('Independent native coefficient selection differs')
                selection_proofs.append(dict(task=task,grouping=grouping,fold=fold['fold'],selected=selected,held_outcomes_used=False));names.append(selected)
                mapping=learn_noimage(train,k);prediction=predict_noimage(mapping,[g[0] for g in validation.groups]);control=metrics_for_prediction(validation,prediction)
                nulls.append(dict(status='converged',fold=fold['fold'],validation_rows=len(held),metrics=control,ratios=ratios(control,fold),
                    curves=score_curves(validation,prediction),native_response_matrix=prediction['matrix'].tolist(),
                    human_response_matrix=validation.matrix.tolist(),condition_groups=[list(g) for g in validation.groups],human_valid_counts=validation.counts))
                evaluated={}
                for arm,name in (('selected',selected),('reference',REFERENCE)):
                    _,_,ntrain,nheld=split(people,native[task][name]['rows'],fold,grouping)
                    for kind,calibration in reference['calibrations'].items():
                        if (name,kind) in evaluated:
                            arms[arm][kind].append(dict(evaluated[name,kind]));continue
                        value=score(validation,make_native(nheld,k),calibration)
                        # Histogram/time calibration was trained on the exact
                        # reference paths. Rebuild that map from reference nf,
                        # then verify its prediction on the candidate's nheld.
                        proof=replay_case(train,held,nf,nheld,dict(calibration=calibration,confidence=kind,validation=value),k)
                        held_proofs.append(dict(task=task,grouping=grouping,fold=fold['fold'],candidate=name,confidence=kind,**proof))
                        record=dict(value,status='converged',fold=fold['fold'],validation_rows=len(held),point=name,
                            observer_trained_on=REFERENCE,observer_reused_without_refit=True,confidence=kind,
                            metrics={m:value[m] for m in METRICS},ratios=ratios(value,fold),
                            missing_model_groups=max(v['missing_model_groups'] for v in value['endpoint_errors'].values()))
                        evaluated[name,kind]=record;arms[arm][kind].append(record)
            grouped={a:{c:summarize_records(records,k) for c,records in values.items()} for a,values in arms.items()}
            grouped['noimage']=summarize_records(nulls,k);grouped['comparison']={}
            for kind in ('histogram','parametric'):
                selected,reference=grouped['selected'][kind],grouped['reference'][kind]
                comparison=paired_comparison(selected,reference,grouped['noimage']);a,b=joint_score(selected),joint_score(reference)
                comparison.update(selected_joint_score=a,reference_joint_score=b,relative_joint_improvement=1-a/b if a is not None and b else None)
                grouped['comparison'][kind]=comparison
            data[grouping]=grouped;data['selected_settings_by_grouping'][grouping]=dict(Counter(names))
        tasks[task]=data
    complete=len(selection_proofs)==20 and all(complete_arm(tasks[t][g][a][c]) for t in tasks for g in ('source','subject') for a in ('selected','reference') for c in ('histogram','parametric'))
    report=dict(schema='background_drive_human_R1_comparison_v1',status='complete' if complete else 'partial',tasks=tasks,
        independent_selection_review=dict(status='verified',contexts=len(selection_proofs),proof=selection_proofs),
        independent_TRAIN_review=dict(status='verified',scores_replayed=len(train_proofs),proof=train_proofs),
        independent_arithmetic_review=dict(status='verified',scores_replayed=len(held_proofs),proof=held_proofs),
        binding=dict(ledger_sha256=sha(fits/'outer_ledger.json'),plan_sha256=sha(ledger['plan_path']),
            native_bank=plan['native_bank'],target_cache_manifest_sha256=sha(ROOT.parent/'work/pooled_human_fit_20261101/background_drive_TRAIN_cache_01/manifest.json')),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'],new_observation_fits=0,
        reference_observers_reused_byte_exactly=40,raw_human_values_changed=False,independent_final_test=False,
        source_grouped_primary=True,subject_grouped_reported_separately=True,single_locked_model=False,
        native_uncertainty_estimated=False,human_fit_accepted=False,final_R10_confirmation=False,goal_complete=False)
    output.mkdir(parents=True);write_json(output/'comparison.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],tasks={t:v['source']['comparison']['parametric'] for t,v in r['tasks'].items()})));raise SystemExit(0 if r['status']=='complete' else 2)
