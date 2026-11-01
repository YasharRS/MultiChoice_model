"""Replay nested predictions independently, then report the partial native screen.

No parameter is optimized here. Full-stimulus/R10 acceptance remains separate.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.observation import BOUNDS
from behavioral.research.pooled_protocol import read_rows,make_grid,grid_summary
from behavioral.research.staged_human_fit import split_context,native_context
from tools.fit_staged_pooled_human import inputs
from tools.review_locked_pooled_means import group,weights,path_means,train_histogram
from tools.summarize_pooled_human_fit import METRICS,summarize_records,learn_noimage,predict_noimage,metrics_for_prediction


def manual_choice(human,native,k):
    groups=sorted({group(r,True) for r in human});hm=[];nm=[]
    for condition in groups:
        h=[r for r in human if group(r,True)==condition and r['valid_choice']]
        n=[r for r in native if group(r,False)==condition]
        hp=np.bincount([r['choice_vision'] for r in h],weights=weights(h,True),minlength=k+2);hp/=hp.sum()
        cols=[r['choice'] if r['choice']>=0 else k if r['tie'] else k+1 for r in n]
        mp=np.bincount(cols,weights=weights(n,False),minlength=k+2);mp/=mp.sum()
        hm.append(hp);nm.append(mp)
    hm,nm=np.array(hm),np.array(nm);middle=.5*(hm+nm);labels=np.array([g[1] for g in groups])
    jsd=float(np.mean(.5*(rel_entr(hm,middle)+rel_entr(nm,middle)).sum(axis=1))/np.log(2))
    accuracy=float(np.mean(abs(hm[np.arange(len(hm)),labels]-nm[np.arange(len(nm)),labels])))
    return groups,hm,nm,dict(choice_jsd=jsd,accuracy_mae=accuracy)


def replay_case(train,held,nf,nv,case,k):
    calibration=case['calibration'];theta=np.asarray(calibration['theta'])
    if calibration['confidence']['kind']!=case['confidence']:raise ValueError('Confidence family changed')
    if theta.shape!=(7,) or not np.isfinite(theta).all() or np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12):
        raise ValueError('Observation parameters outside unchanged bounds')
    valid,predictions=path_means(nv,calibration)
    if case['confidence']=='histogram':
        x,y=train_histogram(train,nf)
        np.testing.assert_allclose(x,calibration['confidence']['x'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(y,calibration['confidence']['y'],rtol=0,atol=1e-10)
    groups,hm,nm,metrics=manual_choice(held,nv,k);w=weights(nv,False);ng=[group(r,False) for r in nv]
    vg=[ng[i] for i in valid];errors={n:[] for n in ('DT','RT','C')};maxerr=0.
    curves=case['validation']['curves']
    if len(groups)!=len(curves):raise ValueError('Predicted condition count differs')
    for condition,curve in zip(groups,curves):
        if condition!=(curve['noise_level'],curve['label']):raise ValueError('Condition order changed')
        indices=np.array([i for i,g in enumerate(vg) if g==condition],dtype=int)
        for name,field in (('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')):
            h=[r for r in held if group(r,True)==condition and r['valid_'+name]]
            hmean=float(np.average([r[field] for r in h],weights=weights(h,True)))
            np.testing.assert_allclose(hmean,curve['human'][name],rtol=0,atol=1e-9)
            if not len(indices):
                if curve['model'][name] is not None:raise ValueError('A missing decision received a fabricated prediction')
                continue
            nmean=float(np.average(predictions[name][indices],weights=w[valid][indices]))
            maxerr=max(maxerr,abs(nmean-curve['model'][name]),abs(hmean-curve['human'][name]))
            np.testing.assert_allclose(nmean,curve['model'][name],rtol=0,atol=1e-9)
            errors[name].append(abs(hmean-nmean))
    metrics.update(DT_mean_mae_s=float(np.mean(errors['DT'])) if errors['DT'] else None,
        RT_mean_mae_s=float(np.mean(errors['RT'])) if errors['RT'] else None,
        C_mean_mae=float(np.mean(errors['C'])) if errors['C'] else None)
    for name,value in metrics.items():
        if value is None:
            if case['validation'][name] is not None:raise ValueError('Missing endpoint metric fabricated')
        else:np.testing.assert_allclose(value,case['validation'][name],rtol=0,atol=1e-9)
    np.testing.assert_allclose(hm,case['validation']['human_response_matrix'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(nm,case['validation']['native_response_matrix'],rtol=0,atol=1e-12)
    return dict(max_absolute_mean_error=maxerr,histogram_rebuilt=case['confidence']=='histogram')


def replay_selection(outer_train,context,grouping,state,k,selection):
    values={n:[] for n in state['points']}
    for inner in context['inner']:
        _,held=split_context(outer_train,inner,grouping)
        for name,rows in state['points'].items():
            native=native_context(rows,inner,grouping,training=False)
            _,_,_,m=manual_choice(held,native,k);m['choice_standardized']=m['choice_jsd']/inner['norms']['choice_jsd'];values[name].append(m)
    means={n:{key:float(np.mean([v[key] for v in records])) for key in ('choice_jsd','choice_standardized','accuracy_mae')}
           for n,records in values.items()}
    for name,m in means.items():
        for key,value in m.items():np.testing.assert_allclose(value,selection['inner_metrics'][name][key],rtol=0,atol=1e-10)
    base=means['staged-reference'];allowed=[n for n in state['ordered_points'] if n in means
        and means[n]['accuracy_mae']<=base['accuracy_mae']+1e-12 and means[n]['choice_standardized']<=base['choice_standardized']+1e-12]
    best=min(means[n]['choice_standardized'] for n in allowed)
    chosen=next(n for n in allowed if means[n]['choice_standardized']<=best+.001)
    if selection['selected']!=chosen:raise ValueError('Inner-only choice selection changed')


def human_intervals(rows,k):
    grid=make_grid(rows,k);rng=np.random.default_rng(0);samples={n:[] for n in ('accuracy','DT','RT','C')}
    for _ in range(200):
        summary=grid_summary(grid,rng.integers(len(grid['subjects']),size=len(grid['subjects'])),
            [rng.integers(len(s),size=len(s)) for s in grid['sources']])
        for name in samples:samples[name].append(np.asarray(summary[name]).reshape(5,k).mean(axis=1))
    return {n:dict(lower=np.quantile(v,.025,axis=0).tolist(),upper=np.quantile(v,.975,axis=0).tolist()) for n,v in samples.items()}


def complete_arm(arm):
    """Partial converged folds cannot stand for a full out-of-fold comparison."""
    return bool(arm.get('all_required_folds_valid') and arm.get('all_observed_groups_predicted')
                and arm.get('valid_folds')==arm.get('expected_folds') and arm.get('oof'))


def full_plot_arm(arms):
    for kind in ('parametric','histogram'):
        if complete_arm(arms[kind]):return kind,arms[kind]['oof']
    return None,None


def paired_comparison(selected,reference,noimage):
    if not all(complete_arm(a) for a in (selected,reference,noimage)):
        return dict(paired_comparison_valid=False,reason='Incomplete folds or endpoint coverage; no full-fold comparative claim')
    sm,rm,nm=(a['metrics']['weighted'] for a in (selected,reference,noimage))
    return dict(paired_comparison_valid=True,
        no_worse_than_reference={m:sm[m]<=rm[m]+1e-12 for m in METRICS},
        better_than_noimage={m:sm[m]<nm[m]-1e-12 for m in METRICS})


def continuation_case(old,new):
    from tools.recover_staged_confidence import require_evaluation_limit
    require_evaluation_limit(old)
    changed={'status','calibration','validation','ratios','numerical_continuation','error'}
    if {k:v for k,v in old.items() if k not in changed}!={k:v for k,v in new.items() if k not in changed}:
        raise ValueError('Numerical continuation changed point, readout, roles or native identities')
    if new.get('numerical_continuation',{}).get('max_nfev')!=2000:
        raise ValueError('Unregistered numerical continuation')
    return new


def plot(task,data,intervals,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=data['source'];selected_kind,selected=full_plot_arm(source['selected']);reference_kind,reference=full_plot_arm(source['reference'])
    control=source['noimage']['oof'] if complete_arm(source['noimage']) else None
    base=control or selected or reference
    if base is None:return None
    noises=sorted({r['noise_level'] for r in base['curves']});fig,axes=plt.subplots(2,3,figsize=(14,8.5),constrained_layout=True)
    def line(oof,name,side):
        result=[]
        for n in noises:
            rows=[r for r in oof['curves'] if r['noise_level']==n]
            values=[r[side+'_accuracy'] if name=='accuracy' else r[side][name] for r in rows]
            available=[(v,r['validation_rows']) for v,r in zip(values,rows) if v is not None]
            result.append(float(np.average([v for v,w in available],weights=[w for v,w in available])) if available else np.nan)
        return result
    for ax,name,label in zip(axes.flat[:4],('accuracy','DT','RT','C'),('Correct choice probability','Mean decisionTimes (s)','Mean reactionTimes (s)','Mean confidence (0–100)')):
        ax.plot(noises,line(base,name,'human'),'o-',color='black',label='Human')
        ax.fill_between(noises,intervals[name]['lower'],intervals[name]['upper'],color='black',alpha=.1,label='Human95% bootstrap' if name=='accuracy' else None)
        suffix=' ('+str(selected_kind)+')' if name=='C' else ''
        ref_suffix=' ('+str(reference_kind)+')' if name=='C' else ''
        for oof,title,color,style in ((selected,'Inner-selected Wang'+suffix,'#dc762f','s-'),(reference,'Matched reference'+ref_suffix,'#2775b6','^--'),(control,'No-image TRAIN control','#777777',':')):
            if oof:ax.plot(noises,line(oof,name,'model'),style,color=color,label=title)
        if name=='C' and selected_kind!='histogram' and complete_arm(source['selected']['histogram']):
            ax.plot(noises,line(source['selected']['histogram']['oof'],name,'model'),'D-.',color='#8152a0',label='Selected + histogram')
        ax.set(xlabel='Gray-pixel noise fraction',ylabel=label,xticks=noises);ax.grid(alpha=.2)
        if name=='accuracy':ax.set_ylim(0,1);ax.legend(fontsize=7)
        elif name=='C':ax.set_ylim(0,100);ax.legend(fontsize=7)
        else:
            values=[v for l in ax.lines for v in l.get_ydata() if np.isfinite(v)];ax.set_ylim(0,max(values+[.01])*1.12)
    for ax,matrix,title in ((axes.flat[4],base['human_confusion'],'Human pooled responses'),
                            (axes.flat[5],selected['model_confusion'] if selected else None,'Nested-selected Wang responses')):
        if matrix is None:ax.text(.5,.5,'No valid model',ha='center');ax.axis('off');continue
        a=np.asarray(matrix);im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto');k=len(data['classes'])
        ax.set(xticks=range(k+2),xticklabels=data['classes']+['tie','no decision'],yticks=range(k),yticklabels=data['classes'],title=title,xlabel='Response',ylabel='True class')
        ax.tick_params(axis='x',rotation=25)
        for i in range(k):
            for j in range(k+2):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]>.55 else 'black')
        fig.colorbar(im,ax=ax,fraction=.035)
    incomplete=source['selected']['parametric']
    warning=('\nParametric confidence incomplete ('+str(incomplete['valid_folds'])+'/5 folds); omitted from all curves') if not complete_arm(incomplete) else ''
    fig.suptitle(task+': nested Wang parameter screen | source-grouped OOF\nSame20subjects, partial stimulus subset, R1 per point; neural uncertainty not estimated'+warning,fontsize=12)
    p=output/(task+'_staged_pooled.png');fig.savefig(p,dpi=180);plt.close(fig);return str(p)


def summarize(fits,output,recovery_path=None):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent review/report')
    ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan_path'])
    if sha(ledger['plan_path'])!=ledger['plan_sha256']:raise ValueError('Fitting plan changed')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Fitting implementation changed: '+name)
    for name in ('protocol','registration','bank','budget_source'):
        if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Fitting input changed: '+name)
    recovery=None;overlays={};used_overlays=set()
    if recovery_path is not None:
        recovery_path=Path(recovery_path).resolve();recovery=read(recovery_path)
        if (recovery['schema']!='staged_confidence_numerical_continuation_v1'
                or recovery['prior_ledger_sha256']!=sha(fits/'outer_ledger.json')
                or recovery['prior_plan_sha256']!=sha(ledger['plan_path'])
                or recovery['code_sha256']!=sha(ROOT/'tools/recover_staged_confidence.py')
                or recovery['new_native_paths']!=0 or recovery['selection_changed']):
            raise ValueError('Numerical continuation source/provenance differs')
        for row in recovery['cases']:
            key=tuple(row[k] for k in ('task','grouping','fold','point','confidence'))
            if key in overlays:raise ValueError('Duplicate numerical continuation')
            overlays[key]=row['case']
    protocol,bank,tasks=inputs(plan['protocol'],plan['registration'],plan['bank'])
    human=read_rows(protocol['dataset']['trials_path']);output.mkdir(parents=True);checked=[];result={};role_views=0
    for task,state in tasks.items():
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if sha(attempt['result_path'])!=attempt['result_sha256']:raise ValueError('Task fitting result changed')
        fitted=read(attempt['result_path']);spec=protocol['tasks'][task];sources=set(spec['sources'])
        rows=[r for r in human if r['task']==task and r['source_id'] in sources];k=int(task[0]);data=dict(classes=spec['classes'])
        for grouping in ('source','subject'):
            grouped={role:{kind:[] for kind in ('histogram','parametric')} for role in ('selected','reference')};controls=[]
            for context in spec['folds'][grouping]:
                candidates=[f for f in fitted['outer_folds'] if f['grouping']==grouping and f['fold']==context['validation_fold']]
                if not candidates:continue
                if len(candidates)!=1:raise ValueError('Duplicate outer fold')
                fold=candidates[0];train,held=split_context(rows,context,grouping)
                if recovery is not None:
                    cases=[]
                    for case in fold['calibrations']:
                        key=(task,grouping,context['validation_fold'],case['point'],case['confidence'])
                        if key in overlays:
                            case=continuation_case(case,overlays[key]);used_overlays.add(key)
                        cases.append(case)
                    fold=dict(fold,calibrations=cases)
                    fold['status']='complete' if all(c['status']=='converged' for c in cases) else 'failed_calibrations'
                views=[(role,c['confidence']) for c in fold['calibrations'] for role in c['roles']]
                expected={(r,k) for r in ('selected','reference') for k in ('histogram','parametric')}
                if len(views)!=len(set(views)) or (fold['status']=='complete' and set(views)!=expected):
                    raise ValueError('Duplicate or missing selected/reference confidence view')
                for case in fold['calibrations']:
                    if ('reference' in case['roles'] and case['point']!='staged-reference'
                            or 'selected' in case['roles'] and case['point']!=fold['selection']['selected']):
                        raise ValueError('Selected/reference labels do not match the actual point')
                replay_selection(train,context,grouping,state,k,fold['selection'])
                target_noimage=predict_noimage(learn_noimage(train,k),[g[0] for g in fold['noimage']['condition_groups']])
                control=fold['noimage'];np.testing.assert_allclose(target_noimage['matrix'],control['native_response_matrix'],rtol=0,atol=1e-12)
                for i,curve in enumerate(control['curves']):
                    for name,field in (('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')):
                        np.testing.assert_allclose(target_noimage['means'][name][i],curve['model'][name],rtol=0,atol=1e-9)
                        h=[r for r in held if group(r,True)==(curve['noise_level'],curve['label']) and r['valid_'+name]]
                        value=np.average([r[field] for r in h],weights=weights(h,True))
                        np.testing.assert_allclose(value,curve['human'][name],rtol=0,atol=1e-9)
                for name,metric in (('DT','DT_mean_mae_s'),('RT','RT_mean_mae_s'),('C','C_mean_mae')):
                    error=np.mean([abs(c['human'][name]-c['model'][name]) for c in control['curves']])
                    np.testing.assert_allclose(error,control['metrics'][metric],rtol=0,atol=1e-9)
                controls.append(dict(control,status='converged',validation_rows=fold['validation_rows'],fold=context['validation_fold']))
                for case in fold['calibrations']:
                    record=dict(status=case['status'],validation_rows=case['validation_rows'],point=case['point'],fold=context['validation_fold'])
                    if case['status']=='converged':
                        nf=native_context(state['points'][case['point']],context,grouping,training=True)
                        nv=native_context(state['points'][case['point']],context,grouping,training=False)
                        proof=replay_case(train,held,nf,nv,case,k);checked.append(dict(task=task,grouping=grouping,fold=context['validation_fold'],point=case['point'],confidence=case['confidence'],**proof))
                        validation=case['validation'];record.update(validation,metrics={m:validation[m] for m in METRICS},ratios=case['ratios'],
                            missing_model_groups=max(v['missing_model_groups'] for v in validation['endpoint_errors'].values()))
                    for role in case['roles']:
                        grouped[role][case['confidence']].append(record)
                        if case['status']=='converged':role_views+=1
            data[grouping]={role:{kind:summarize_records(records,k) for kind,records in arms.items()} for role,arms in grouped.items()}
            data[grouping]['noimage']=summarize_records(controls,k)
            for kind in ('histogram','parametric'):
                selected=data[grouping]['selected'][kind];reference=data[grouping]['reference'][kind];noimage=data[grouping]['noimage']
                selected.update(paired_comparison(selected,reference,noimage))
        data['selected_points_by_grouping']={g:dict(Counter(f['selection']['selected'] for f in fitted['outer_folds'] if f['grouping']==g)) for g in ('source','subject')}
        data['technical_eligibility']=state['entry']['technical_eligibility']
        data['human_interval_scope']='Descriptive200 subject/source resamples on this subset; never used for candidate selection'
        data['figure']=plot(task,data,human_intervals(rows,k),output);result[task]=data
    if set(overlays)!=used_overlays:raise ValueError('Unused or unmatched numerical continuation')
    review_complete=role_views==80 and (ledger['status']=='complete' or recovery is not None and recovery['status']=='complete')
    review=dict(status='verified' if review_complete else 'verified_available_only' if checked else 'nothing_to_review',
        required_role_views=80,role_views_verified=role_views,all_required_views_verified=review_complete,
        calibrations_replayed=len(checked),histogram_cdfs_rebuilt=sum(r['histogram_rebuilt'] for r in checked),
        max_absolute_mean_replay_error=max([r['max_absolute_mean_error'] for r in checked]+[0]),checked=checked,
        new_fits=0,new_native_paths=0)
    summary=dict(schema='staged_pooled_human_comparison_v1',status='complete' if review_complete else 'partial',
        binding=dict(ledger_path=str(fits/'outer_ledger.json'),ledger_sha256=sha(fits/'outer_ledger.json'),plan_path=str(fits/'plan.json'),plan_sha256=sha(fits/'plan.json')),
        tasks=result,independent_arithmetic_review=review,retained_local_fit_seconds=ledger['retained_after_run'],
        scope='Nested selection procedure on a nativeR1 subset, not one final locked model or full-stimulus/R10 acceptance',
        source_grouped_primary=True,subject_grouped_reported_separately=True,neural_uncertainty_estimated=False,
        original_full_acceptance_protocol_unchanged=True,goal_complete=False,independent_final_test=False,
        summary_code_sha256=sha(__file__),independent_replay_helpers_sha256=sha(ROOT/'tools/review_locked_pooled_means.py'))
    if recovery is not None:
        summary['binding'].update(numerical_continuation_path=str(recovery_path),numerical_continuation_sha256=sha(recovery_path))
        summary['retained_local_fit_seconds']=recovery['retained_after_run']
    write(output/'comparison.json',summary)
    lines=['Nested Wang timescale comparison','Scope: same20 subjects/task; R1 on150/200 noisy images. Not full-stimulus/R10 acceptance.',
        'Source-grouped validation is primary; subject-grouped results are separate. Every reported comparison requires all5 valid folds.',
        'Successful execution or calibration is not accepted human fit. Failed calibrations receive no valid full-fold score.','']
    for task,data in result.items():
        lines.extend([task,'Technically eligible points: '+', '.join(n for n,v in data['technical_eligibility'].items() if v),
            'Selected points: '+json.dumps(data['selected_points_by_grouping'],sort_keys=True)])
        for grouping in ('source','subject'):
            for role in ('reference','selected'):
                for kind,arm in data[grouping][role].items():
                    prefix=grouping+' / '+role+' / '+kind+': '
                    if not complete_arm(arm):
                        lines.append(prefix+'INCOMPLETE ('+str(arm['valid_folds'])+'/5 valid folds); full-fold score unavailable.');continue
                    lines.append(prefix+json.dumps(arm['metrics']['weighted'],sort_keys=True))
                    if role=='selected':lines.append('  Better than no-image control: '+json.dumps(arm.get('better_than_noimage'),sort_keys=True))
        lines.append('')
    lines.extend(['Independent replay: '+review['status']+'; '+str(role_views)+'/80 role views verified.',
        'Goal complete: false. NeuralR1 sampling uncertainty remains unestimated; no new SNN training or human data modifications.'])
    (output/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--recovery',type=Path)
    args=p.parse_args();r=summarize(args.fits,args.output,args.recovery)
    print(json.dumps(dict(status=r['status'],review=r['independent_arithmetic_review']['status'],calibrations=r['independent_arithmetic_review']['calibrations_replayed'])))
