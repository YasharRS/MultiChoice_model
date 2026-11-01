"""Independent arithmetic replay and full-protocol summary of current nativeR10.

No fitting or selection here. Keep both confidence maps and the TRAIN-only
no-image control separate. NativeR10 is necessary evidence, not human-fit success.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_observation import make_target
from tools.fit_current_R10_human import checked_inputs
from tools.kaggle_parallel_vision import write_json
from tools.summarize_pooled_human_fit import summarize_records,METRICS,learn_noimage,predict_noimage,metrics_for_prediction
from tools.summarize_staged_pooled_fit import replay_case,human_intervals,complete_arm


def figure(task,data,intervals,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=data['source'];base=source['noimage']['oof']
    if base is None:return None
    x=sorted({r['noise_level'] for r in base['curves']})
    fig,axes=plt.subplots(2,3,figsize=(14,8.5),constrained_layout=True)
    def values(oof,name,side):
        result=[]
        for noise in x:
            rows=[r for r in oof['curves'] if r['noise_level']==noise]
            v=[r[side+'_accuracy'] if name=='accuracy' else r[side][name] for r in rows]
            keep=[(a,r['validation_rows']) for a,r in zip(v,rows) if a is not None]
            result.append(float(np.average([a for a,w in keep],weights=[w for a,w in keep])) if keep else np.nan)
        return result
    for ax,name,ylabel in zip(axes.flat[:4],('accuracy','DT','RT','C'),('Correct choice probability','Mean decisionTimes (s)','Mean reactionTimes (s)','Mean confidence (0–100)')):
        ax.plot(x,values(base,name,'human'),'ko-',label='Human20 subjects')
        ax.fill_between(x,intervals[name]['lower'],intervals[name]['upper'],alpha=.1,color='black',label='Human95% bootstrap')
        for arm,color,marker in (('parametric','#2375ad','^-'),('histogram','#9857ad','D--')):
            record=source[arm]
            if complete_arm(record) and (arm=='parametric' or name=='C'):
                ax.plot(x,values(record['oof'],name,'model'),marker,color=color,label='Fixed currentR10 / '+arm)
        ax.plot(x,values(base,name,'model'),':',color='gray',label='No-image TRAIN control')
        ax.set(xlabel='Gray-pixel noise fraction',ylabel=ylabel,xticks=x);ax.grid(alpha=.2)
        if name=='accuracy':ax.set_ylim(0,1);ax.legend(fontsize=7)
        elif name=='C':ax.set_ylim(0,100);ax.legend(fontsize=7)
        else:ax.set_ylim(0,max([.01]+[v for line in ax.lines for v in line.get_ydata() if np.isfinite(v)])*1.12)
    model=source['parametric'] if complete_arm(source['parametric']) else source['histogram']
    for ax,matrix,title in ((axes.flat[4],base['human_confusion'],'Human responses'),
        (axes.flat[5],model['oof']['model_confusion'] if complete_arm(model) else None,'Current fixedR10 responses')):
        if matrix is None:ax.text(.5,.5,'Incomplete valid calibration coverage',ha='center');ax.axis('off');continue
        a=np.asarray(matrix);k=len(data['classes']);im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set(xticks=range(k+2),xticklabels=data['classes']+['tie','no decision'],yticks=range(k),yticklabels=data['classes'],title=title,xlabel='Response',ylabel='True class')
        ax.tick_params(axis='x',rotation=25)
        for i in range(k):
            for j in range(k+2):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]>.55 else 'black')
        fig.colorbar(im,ax=ax,fraction=.035)
    fig.suptitle(task+': same fixed trained model | full noisyR10 | source-grouped OOF\nAdaptive internal validation; human bands shown; native stream uncertainty requires separate analysis',fontsize=12)
    path=output/(task+'_current_R10.png');fig.savefig(path,dpi=180);plt.close(fig);return str(path)


def summarize(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent R10 review')
    ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan_path'])
    if sha(ledger['plan_path'])!=ledger['plan_sha256']:raise ValueError('Local plan changed')
    for n,d in plan['code_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Bound fitting interpretation changed: '+n)
    for n in ('protocol','bank','budget_source'):
        if sha(plan[n])!=plan[n+'_sha256']:raise ValueError('Bound fitting input changed')
    protocol,bank,tasks=checked_inputs(plan['protocol'],plan['bank']);human=read_rows(protocol['dataset']['trials_path'])
    output.mkdir(parents=True);proof=[];results={}
    for task,state in tasks.items():
        a=next(a for a in ledger['attempts'] if a['task']==task)
        if sha(a['result_path'])!=a['result_sha256'] or sha(a['log_path'])!=a['log_sha256']:raise ValueError('Actual fitting output/log changed')
        fitted=read(a['result_path']);rows=[r for r in human if r['task']==task];k=int(task[0]);data=dict(classes=protocol['tasks'][task]['classes'],human_rows=len(rows))
        for grouping in ('source','subject'):
            grouped={c:[] for c in ('histogram','parametric')};controls=[]
            for context in protocol['tasks'][task]['folds'][grouping]:
                found=[f for f in fitted['outer_folds'] if f['grouping']==grouping and f['fold']==int(context['fold'])]
                if not found:continue
                if len(found)!=1:raise ValueError('Duplicate fold')
                fold=found[0];train,held,nf,nv=split(rows,state['rows'],context,grouping)
                if len(fold['calibrations'])!=2 or {c['confidence'] for c in fold['calibrations']}!={'histogram','parametric'}:raise ValueError('Confidence families incomplete/duplicated')
                mapping=learn_noimage(train,k);prediction=predict_noimage(mapping,[g[0] for g in fold['noimage']['condition_groups']])
                held_target=make_target(held,k,norms=context['norms'])
                np.testing.assert_allclose(held_target.matrix,fold['noimage']['human_response_matrix'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(prediction['matrix'],fold['noimage']['native_response_matrix'],rtol=0,atol=1e-12)
                recalculated=metrics_for_prediction(held_target,prediction)
                for name,value in recalculated.items():np.testing.assert_allclose(value,fold['noimage']['metrics'][name],rtol=0,atol=1e-9)
                for i,curve in enumerate(fold['noimage']['curves']):
                    for name in ('DT','RT','C'):
                        np.testing.assert_allclose(prediction['means'][name][i],curve['model'][name],rtol=0,atol=1e-9)
                        np.testing.assert_allclose(held_target.means[name][i],curve['human'][name],rtol=0,atol=1e-9)
                controls.append(dict(fold['noimage'],status='converged',fold=int(context['fold']),validation_rows=len(held)))
                for case in fold['calibrations']:
                    record=dict(status=case['status'],validation_rows=len(held),fold=int(context['fold']))
                    if case['status']=='converged':
                        check=replay_case(train,held,nf,nv,case,k);proof.append(dict(task=task,grouping=grouping,fold=int(context['fold']),confidence=case['confidence'],**check))
                        v=case['validation'];record.update(v,metrics={n:v[n] for n in METRICS},ratios=case['ratios'],missing_model_groups=max(e['missing_model_groups'] for e in v['endpoint_errors'].values()))
                    grouped[case['confidence']].append(record)
            data[grouping]={c:summarize_records(values,k) for c,values in grouped.items()};data[grouping]['noimage']=summarize_records(controls,k)
            for c in ('parametric','histogram'):
                arm=data[grouping][c];control=data[grouping]['noimage'];paired=complete_arm(arm) and complete_arm(control)
                arm['paired_noimage_comparison_valid']=paired
                if paired:arm['better_than_noimage']={n:arm['metrics']['weighted'][n]<control['metrics']['weighted'][n]-1e-12 for n in METRICS}
        data['figure']=figure(task,data,human_intervals(rows,k),output);results[task]=data
    complete=len(proof)==40 and ledger['status']=='complete'
    result=dict(schema='current_reference_R10_human_comparison_v1',status='complete' if complete else 'partial',
        binding=dict(ledger_path=str(fits/'outer_ledger.json'),ledger_sha256=sha(fits/'outer_ledger.json'),plan_path=str(fits/'plan.json'),plan_sha256=sha(fits/'plan.json')),
        tasks=results,independent_arithmetic_review=dict(status='verified' if complete else 'verified_available_only',calibrations_replayed=len(proof),
            max_absolute_mean_replay_error=max([p['max_absolute_mean_error'] for p in proof]+[0]),checked=proof),
        retained_local_fit_seconds=ledger['retained_after_run'],raw_human_values_changed=False,model_selection_performed=False,
        scope='Same current trained reference; full540/720 noisy stimuli,R10,original20subjects/task and original internal folds. Human fit acceptance remains separate.',
        native_uncertainty_estimated=False,summary_code_sha256=sha(__file__),independent_final_test=False,goal_complete=False)
    write_json(output/'comparison.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=summarize(a.fits,a.output);print(json.dumps(dict(status=r['status'],replay=r['independent_arithmetic_review']['status'])))
