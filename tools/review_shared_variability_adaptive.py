"""Replay locked own-TRAIN choices before evaluating held human outcomes.

Report both confidence mappings, same-depth R1 reference, paired expected-mean
control and TRAIN-only no-image predictions. This is adaptive internal R1
evidence, not a single final locked model or successful human-fit acceptance.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.shared_variability_fit import select_train
from tools.fit_shared_variability_adaptive import checked_inputs,own_bank
from tools.summarize_pooled_human_fit import (METRICS,summarize_records,learn_noimage,predict_noimage,
    metrics_for_prediction,score_curves,ratios)
from tools.summarize_staged_pooled_fit import replay_case,human_intervals,complete_arm,paired_comparison
from tools.kaggle_parallel_vision import write_json


def mean_control(selected,cases):
    chosen=cases[selected]['specification']
    if chosen['condition'] in ('unchanged','mean_matched'):return selected
    matches=[name for name,case in cases.items() if case['specification']['condition']=='mean_matched'
        and case['specification']['relative_sigma']==chosen['relative_sigma']
        and case['specification']['seed']==chosen['seed']]
    if len(matches)!=1:raise ValueError('The selected stochastic setting needs its own analytic-mean control')
    return matches[0]


def joint_score(arm):
    if not complete_arm(arm):return None
    return float(np.average([r['total'] for r in arm['folds']],weights=[r['validation_rows'] for r in arm['folds']]))


def replay_joint(training,norms):
    """Rebuild the selection objective from independent arithmetic means.

    Missing model groups receive the registered unit standardized penalty;
    there is no fabricated report and no averaging only over easy groups.
    """
    errors={}
    for name in ('DT','RT','C'):
        pairs=[(r['human'][name],r['model'][name]) for r in training['curves'] if r['human'][name] is not None]
        errors[name]=float(np.mean([1. if model is None else abs(human-model)/norms[name] for human,model in pairs])) if pairs else 1.
    total=(training['choice_jsd']/norms['choice_jsd']+.5*(errors['DT']+errors['RT'])+errors['C'])/3
    np.testing.assert_allclose(total,training['total'],rtol=0,atol=1e-9)
    return total


def figure(task,data,intervals,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=data['source'];base=source['noimage']['oof']
    if base is None:return None
    noises=sorted({r['noise_level'] for r in base['curves']});x=np.array(noises)*100
    fig,axes=plt.subplots(2,3,figsize=(13.5,8.4));fig.subplots_adjust(left=.07,right=.98,top=.87,bottom=.14,hspace=.47,wspace=.39)
    def values(oof,key,side):
        result=[]
        for n in noises:
            rows=[r for r in oof['curves'] if r['noise_level']==n]
            pairs=[(r[side+'_accuracy'] if key=='accuracy' else r[side][key],r['validation_rows']) for r in rows]
            pairs=[(v,w) for v,w in pairs if v is not None]
            result.append(float(np.average([v for v,w in pairs],weights=[w for v,w in pairs])) if pairs else np.nan)
        return result
    for ax,key,label in zip(axes.flat[:4],('accuracy','DT','RT','C'),('Choice accuracy','Mean decisionTimes (s)','Mean reactionTimes (s)','Mean confidence (0–100)')):
        ax.plot(x,values(base,key,'human'),'ko-',label='Human (20 participants)',ms=4)
        lo,hi=intervals[key]['lower'],intervals[key]['upper'];ax.fill_between(x,lo,hi,color='black',alpha=.1,label='Human 95% interval')
        for name,title,color,style in [('selected','Own-TRAIN-selected input','#d97729','s-'),('reference','Unchanged reference (R1)','#2676ab','^--'),('matched_mean','Selected input mean control','#528457','x-.')]:
            arm=source[name]['parametric']
            if complete_arm(arm):ax.plot(x,values(arm['oof'],key,'model'),style,color=color,label=title,ms=4)
        ax.plot(x,values(base,key,'model'),':',color='#777777',label='No-image TRAIN control')
        hist=source['selected']['histogram']
        if key=='C' and complete_arm(hist):ax.plot(x,values(hist['oof'],key,'model'),'D--',color='#9466aa',label='Selected + histogram',ms=4)
        ax.set(xlabel='Gray-pixel noise (%)',ylabel=label,xticks=x);ax.grid(alpha=.18)
        if key=='accuracy':ax.set_ylim(0,1)
        else:
            plotted=[v for line in ax.lines for v in line.get_ydata() if np.isfinite(v)]+list(lo)+list(hi)
            grid=5. if key=='C' else .05;pad=.08*max(float(np.ptp(plotted)),grid)
            lower=max(0,float(np.floor((min(plotted)-pad)/grid)*grid));upper=float(np.ceil((max(plotted)+pad)/grid)*grid)
            if key=='C':upper=min(100.,upper)
            ax.set_ylim(lower,upper)
        ax.legend(fontsize=6.5,frameon=False)
    selected=source['selected']['parametric']
    for ax,matrix,title in [(axes.flat[4],base['human_confusion'],'Human responses'),
        (axes.flat[5],selected['oof']['model_confusion'] if complete_arm(selected) else None,'TRAIN-selected input responses')]:
        if matrix is None:ax.text(.5,.5,'Incomplete valid calibration coverage',ha='center');ax.axis('off');continue
        a=np.array(matrix)*100;k=len(data['classes']);im=ax.imshow(a,cmap='Blues',vmin=0,vmax=100,aspect='auto')
        ax.set(title=title,xlabel='Response',ylabel='True class',xticks=range(k+2),xticklabels=data['classes']+['Tie','No choice'],yticks=range(k),yticklabels=data['classes'])
        ax.tick_params(axis='x',rotation=30,labelsize=8)
        for i in range(k):
            for j in range(k+2):ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]>55 else '#203541')
        fig.colorbar(im,ax=ax,fraction=.035,label='Row percentage')
    fig.suptitle(f'{task[0]} choices | own-TRAIN input-variability optimization',fontsize=15,y=.98)
    fig.text(.5,.93,'Full presented noisy-stimulus coverage · source-grouped internal validation · one native trajectory per image/setting',ha='center',fontsize=9)
    fig.text(.07,.06,'Physical/observer selections can vary across folds. Human bands: 200 participant × source bootstraps; no neural uncertainty band.',fontsize=8)
    fig.text(.07,.03,'DT / RT / confidence are empirical report predictions conditional on unique decisions; all ties/no-choice retained in accuracy.',fontsize=8)
    path=output/(task+'_adaptive_input_R1.png');fig.savefig(path,dpi=180);plt.close(fig);return str(path)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent held-out adaptive review')
    ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan_path'])
    if ledger['status']!='complete' or sha(ledger['plan_path'])!=ledger['plan_sha256']:
        raise ValueError('Both actual own-TRAIN selection workers must finish before held evaluation')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound fitting interpretation changed: '+name)
    for name in ('bank','budget_source'):
        if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Bound adaptive fit input changed')
    protocol,prior,initial,native=checked_inputs(plan['bank']);all_humans=read_rows(protocol['dataset']['trials_path'])
    output.mkdir(parents=True);tasks={};proof=[];train_proof=[];selection_proofs=[]
    for task in ('3class','4class'):
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if (attempt['returncode']!=0 or sha(attempt['result_path'])!=attempt['result_sha256']
                or sha(attempt['log_path'])!=attempt['log_sha256']):raise ValueError('Actual locked TRAIN selections/logs changed')
        fitted=read(attempt['result_path']);people=[r for r in all_humans if r['task']==task];k=int(task[0])
        data=dict(classes=protocol['tasks'][task]['classes'],human_rows=len(people),native_repeats_per_image=1,
            selected_settings_by_grouping={},invalid_calibrations=[])
        for grouping in ('source','subject'):
            arms={name:{kind:[] for kind in ('histogram','parametric')} for name in ('selected','reference','matched_mean')}
            controls=[];selected=[]
            for fold in protocol['tasks'][task]['folds'][grouping]:
                contexts=[c for c in fitted['contexts'] if c['grouping']==grouping and c['fold']==int(fold['fold'])]
                originals=[c for c in initial[task]['contexts'] if c['grouping']==grouping and c['fold']==int(fold['fold'])]
                if len(contexts)!=1 or len(originals)!=1:raise ValueError('Exactly one locked selection per original fold required')
                context,original=contexts[0],originals[0];cases={}
                if (context['own_allowed_candidates']!=original['own_allowed_candidates']
                        or context['train_signature']!=fold['train_signature'] or context['held_outcomes_used'] is not False):
                    raise ValueError('Foreign candidate or held observations entered selection')
                for name,item in context['cases'].items():
                    p=Path(item['path']).resolve()
                    if not p.is_relative_to(fits/task) or sha(p)!=item['sha256']:raise ValueError('Own-TRAIN observer path/hash changed')
                    cases[name]=read(p)
                    if name in original['cases'] and item['sha256']!=original['cases'][name]['sha256']:
                        raise ValueError('An initial failed or completed observer was changed/retried')
                candidates=own_bank(original,native[task])
                if set(cases)!=set(candidates):raise ValueError('Every allowed own-TRAIN candidate must be accounted for')
                train,held,_,_=split(people,native[task]['unchanged']['rows'],fold,grouping)
                for point,case in cases.items():
                    if case['train_signature']!=fold['train_signature'] or case['specification']!=candidates[point]['specification']:
                        raise ValueError('Candidate calibration/model/own-TRAIN identity changed')
                    if case['status']=='converged' and case['training']!=case['calibrations']['parametric']['training']:
                        raise ValueError('Selection used a score other than its converged primary calibration')
                    if point in original['cases']:continue  # Exact original bytes have an independently replayed TRAIN proof.
                    _,_,nf,_=split(people,candidates[point]['rows'],fold,grouping)
                    for kind,calibration in case['calibrations'].items():
                        if calibration['status']!='converged':continue
                        check=replay_case(train,train,nf,nf,dict(calibration=calibration,confidence=kind,validation=calibration['training']),k)
                        total=replay_joint(calibration['training'],fold['norms'])
                        train_proof.append(dict(task=task,grouping=grouping,fold=int(fold['fold']),candidate=point,
                            confidence=kind,scope='TRAIN_only',independently_replayed_joint_score=total,**check))
                replayed=select_train(cases,original['own_allowed_candidates'])
                if replayed!=context['selection']:raise ValueError('TRAIN-only model selection does not independently reproduce')
                selection_proofs.append(dict(task=task,grouping=grouping,fold=int(fold['fold']),selection=replayed,held_outcomes_used=False))
                chosen=replayed['selected'];selected.append(chosen)
                target=make_target(held,k,norms=fold['norms']);mapping=learn_noimage(train,k)
                predicted=predict_noimage(mapping,[g[0] for g in target.groups]);m=metrics_for_prediction(target,predicted)
                controls.append(dict(status='converged',fold=int(fold['fold']),validation_rows=len(held),metrics=m,ratios=ratios(m,fold),
                    curves=score_curves(target,predicted),native_response_matrix=predicted['matrix'].tolist(),human_response_matrix=target.matrix.tolist(),
                    condition_groups=[list(g) for g in target.groups],human_valid_counts=target.counts))
                points={'selected':chosen,'reference':'unchanged','matched_mean':mean_control(chosen,cases) if chosen is not None else None}
                evaluated={}
                for arm,point in points.items():
                    for kind in ('histogram','parametric'):
                        key=point,kind;record=dict(status='no_valid_candidate',point=point,confidence=kind,fold=int(fold['fold']),validation_rows=len(held))
                        if key in evaluated:arms[arm][kind].append(dict(evaluated[key]));continue
                        if point is not None:
                            case=cases[point];calibration=case['calibrations'].get(kind,{})
                            if calibration.get('status')=='converged' and case['train_signature']==fold['train_signature']:
                                _,_,nf,nv=split(people,candidates[point]['rows'],fold,grouping)
                                validation=score(target,make_native(nv,k),calibration)
                                check=replay_case(train,held,nf,nv,dict(calibration=calibration,confidence=kind,validation=validation),k)
                                proof.append(dict(task=task,grouping=grouping,fold=int(fold['fold']),candidate=point,confidence=kind,**check))
                                record.update(validation,status='converged',metrics={n:validation[n] for n in METRICS},ratios=ratios(validation,fold),
                                    missing_model_groups=max(e['missing_model_groups'] for e in validation['endpoint_errors'].values()))
                            else:
                                record.update(status=calibration.get('status',case['status']),error=calibration.get('error',case.get('error')))
                                data['invalid_calibrations'].append(dict(grouping=grouping,fold=int(fold['fold']),candidate=point,confidence=kind,status=record['status']))
                        evaluated[key]=record;arms[arm][kind].append(record)
            grouped={name:{kind:summarize_records(values,k) for kind,values in types.items()} for name,types in arms.items()}
            grouped['noimage']=summarize_records(controls,k)
            grouped['comparison']={}
            for kind in ('histogram','parametric'):
                selected_arm,reference,mean=(grouped[name][kind] for name in ('selected','reference','matched_mean'))
                comparison=paired_comparison(selected_arm,reference,grouped['noimage'])
                comparison['no_worse_than_paired_mean']=({m:selected_arm['metrics']['weighted'][m]<=mean['metrics']['weighted'][m]+1e-12 for m in METRICS}
                    if complete_arm(selected_arm) and complete_arm(mean) else None)
                sm,rm=joint_score(selected_arm),joint_score(reference)
                comparison.update(selected_joint_score=sm,reference_joint_score=rm,
                    relative_joint_improvement=1-sm/rm if sm is not None and rm is not None and rm>0 else None)
                grouped['comparison'][kind]=comparison
            data[grouping]=grouped;data['selected_settings_by_grouping'][grouping]=dict(Counter(str(s) for s in selected))
        data['figure']=figure(task,data,human_intervals(people,k),output);tasks[task]=data
    complete=len(selection_proofs)==20 and all(complete_arm(tasks[t][g][a][c]) for t in tasks for g in ('source','subject') for a in ('selected','reference','matched_mean') for c in ('histogram','parametric'))
    result=dict(schema='shared_variability_adaptive_human_R1_comparison_v1',status='complete' if complete else 'partial',
        binding=dict(ledger_path=str(fits/'outer_ledger.json'),ledger_sha256=sha(fits/'outer_ledger.json'),plan_path=ledger['plan_path'],plan_sha256=ledger['plan_sha256']),
        tasks=tasks,independent_selection_review=dict(status='verified',contexts=len(selection_proofs),proof=selection_proofs),
        independent_TRAIN_review=dict(status='verified',new_calibrations_replayed=len(train_proof),proof=train_proof,
            initial_calibrations_reused_from_verified_bytes=prior['independent_arithmetic_review']['calibrations_replayed']),
        independent_arithmetic_review=dict(status='verified' if complete else 'verified_available_only',calibrations_replayed=len(proof),
            maximum_absolute_mean_error=max([p['max_absolute_mean_error'] for p in proof]+[0.]),proof=proof),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'],code_sha256=sha(__file__),raw_human_values_changed=False,
        source_grouped_primary=True,subject_grouped_reported_separately=True,
        scope='Full540/720 noisy stimuli, same20people; own-TRAIN GP amplitudes/observer selection and held prediction. R1 input optimization, not finalR10.',
        mean_control_interpretation='Analytic expected rectified input for the selected stochastic amplitude; it need not equal the unchanged input mean.',
        neural_uncertainty_estimated=False,single_locked_model=False,human_fit_accepted=False,goal_complete=False,independent_final_test=False)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output)
    print(json.dumps(dict(status=r['status'],selection_contexts=r['independent_selection_review']['contexts'],
        arithmetic_replays=r['independent_arithmetic_review']['calibrations_replayed'])))
