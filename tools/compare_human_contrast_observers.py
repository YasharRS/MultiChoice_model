"""Score the independently TRAIN-locked K3 contrast pipeline on held rows.

No new calibration or contrast/head selection. Retain exact old reference/c1
observers and report every endpoint, including failures of human-fit acceptance.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.human_native_comparison import training_rows,native_rows
from tools.fit_human_bridge_native import binding
from tools.fit_human_contrast_cases import inputs
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.compare_human_bridge_native import choice_record
from tools.summarize_pooled_human_fit import METRICS,summarize_records,predict_noimage,metrics_for_prediction,score_curves,ratios
from tools.summarize_staged_pooled_fit import replay_case,paired_comparison
from tools.kaggle_parallel_vision import write_json

ARMS=('reference','c1','selected')
KINDS=('histogram','parametric')
CONTEXTS={g+'_'+str(i) for g in ('source','subject') for i in range(5)}


def require_review(review,plan_spec,ledger_spec):
    if (review.get('status') not in ('verified','verified_available_invalid_preserved')
            or review.get('held_evaluation_performed') is not False
            or review.get('plan')!=plan_spec or review.get('observer_ledger')!=ledger_spec):
        raise ValueError('Exact separately sealed TRAIN review is required before held outcomes')
    names=[c['context'] for c in review['selection']]
    if len(names)!=10 or set(names)!=CONTEXTS:raise ValueError('All ten frozen context selections required')
    return {c['context']:c for c in review['selection']}


def route(name,arm,old,locked,cases,case_maps):
    if arm not in ARMS or name not in CONTEXTS or locked['context']!=name:
        raise ValueError('Unregistered/misaligned route')
    if arm=='reference':return 'reference',old['models']['reference']['TRAIN_result']
    if arm=='c1':return 'c1',old['models']['pipeline']['TRAIN_result']
    fraction=locked['contrast_fraction']
    if fraction==1.:
        spec=old['models']['pipeline']['TRAIN_result']
        if locked['TRAIN_result']!=spec:raise ValueError('A c1 fallback changed its observer')
        return 'c1',spec
    found=[key for key,c in cases.items() if c['context']==name and c['contrast_fraction']==fraction]
    if len(found)!=1 or locked['TRAIN_result']!=case_maps[found[0]]:
        raise ValueError('Contrast endpoint/observer identity differs from TRAIN lock')
    return found[0],locked['TRAIN_result']


def compare(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration=Path(registration).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every held comparison attempt')
    reg=read(registration)
    for key in ('fit_plan','fit_ledger','TRAIN_review','baseline_human_comparison','prior_ledger'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Held input binding changed: '+key)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered held interpretation changed')
    fits=Path(reg['fit_plan']['path']).parent;plan=read(reg['fit_plan']['path']);review=read(reg['TRAIN_review']['path'])
    locked=require_review(review,reg['fit_plan'],reg['fit_ledger'])
    if review['source_sha256']!=sha(ROOT/'tools/review_human_contrast_observers.py'):
        raise ValueError('TRAIN reviewer changed after locking selection')
    if binding(plan['registration']['path'])!=plan['registration']:raise ValueError('Fit registration changed')
    fitreg=read(plan['registration']['path']);reference,heads,cases=inputs(fitreg)
    oldproof=read(fitreg['baseline_TRAIN_review']['path'])
    if review['baseline_TRAIN_review']!=fitreg['baseline_TRAIN_review']:raise ValueError('Prior observer proof changed')
    eligible={(c['TRAIN_result']['path'],c['TRAIN_result']['sha256'],c['kind']) for c in oldproof['checked']+review['checked']}
    case_maps={key:binding(fits/key/'TRAIN_result.json') for key in cases}
    native_cases={key:read_native(c['endpoint']['path']) for key,c in cases.items()}
    protocol=checked_protocol(fitreg['protocol']['path'])
    # All bindings and frozen routes are checked before any held response is scored.
    oldfolders=Path(fitreg['baseline_observer_ledger']['path']).parent;routes={}
    for grouping in ('source','subject'):
        old=read(oldfolders/grouping/'TRAIN_task.json')['contexts']
        for entry in old:
            name=entry['name']
            for arm in ARMS:routes[name,arm]=route(name,arm,entry,locked[name],cases,case_maps)
    humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class']
    if len(humans)!=10800 or len({r['subject_id'] for r in humans})!=20:raise ValueError('Original cohort changed')
    output.mkdir(parents=True);results={};proof=[]
    for grouping in ('source','subject'):
        field='source_id' if grouping=='source' else 'subject_id'
        records={arm:{kind:[] for kind in KINDS} for arm in ARMS};choices={arm:[] for arm in ARMS};controls=[]
        for fold in protocol['tasks']['3class']['folds'][grouping]:
            name=grouping+'_'+str(fold['fold']);train=training_rows(humans,fold,grouping)
            held=[r for r in humans if r[field] in fold['validation_ids']];target=make_target(held,3,norms=fold['norms'])
            for arm in ARMS:
                key,spec=routes[name,arm]
                values=reference if key=='reference' else heads.get(name,reference) if key=='c1' else native_cases[key]
                nf=native_rows(values,fold,grouping);nv=[r for r in values if r['source_id'] in fold['validation_ids']] if grouping=='source' else values
                choices[arm].append(choice_record(held,nv,3,fold))
                if binding(spec['path'])!=spec:raise ValueError('TRAIN observer changed')
                fitted=read(spec['path'])
                if arm=='reference':
                    prediction=predict_noimage(fitted['noimage_TRAIN_mapping'],[g[0] for g in target.groups]);metrics=metrics_for_prediction(target,prediction)
                    controls.append(dict(status='converged',fold=int(fold['fold']),validation_rows=len(held),metrics=metrics,
                        ratios=ratios(metrics,fold),curves=score_curves(target,prediction),condition_groups=[list(g) for g in target.groups],
                        native_response_matrix=prediction['matrix'].tolist(),human_response_matrix=target.matrix.tolist(),human_valid_counts=target.counts))
                for calibration in fitted['calibrations']:
                    kind=calibration['kind'];item=dict(status=calibration['status'],confidence=kind,fold=int(fold['fold']),validation_rows=len(held),TRAIN_result=spec)
                    if calibration['status']=='converged':
                        if (spec['path'],spec['sha256'],kind) not in eligible:raise ValueError('An unverified map cannot score held responses')
                        value=score(target,make_native(nv,3),calibration['calibration'])
                        replay=replay_case(train,held,nf,nv,dict(confidence=kind,calibration=calibration['calibration'],validation=value),3)
                        proof.append(dict(context=name,arm=arm,kind=kind,**replay))
                        item.update(value,metrics={m:value[m] for m in METRICS},ratios=ratios(value,fold),
                            missing_model_groups=max(e['missing_model_groups'] for e in value['endpoint_errors'].values()))
                    records[arm][kind].append(item)
            write_json(output/'progress.json',dict(grouping=grouping,context=name,held_replays=len(proof),new_fits=0,selection_changed=False))
        results[grouping]={arm:{kind:summarize_records(rows,3) for kind,rows in families.items()} for arm,families in records.items()}
        results[grouping]['noimage']=summarize_records(controls,3);results[grouping]['native_choices']=choices
        results[grouping]['paired']={kind:{other:paired_comparison(results[grouping]['selected'][kind],results[grouping][other][kind],results[grouping]['noimage'])
            for other in ('reference','c1')} for kind in KINDS}
    # Replaying cached controls must not change their old held estimates.
    old=read(reg['baseline_human_comparison']['path']);control_checks=[]
    for group in ('source','subject'):
        for arm,prior in [('reference','reference'),('c1','pipeline')]:
            for kind in KINDS:
                actual=results[group][arm][kind]['metrics']['weighted'];expected=old['results'][group][prior][kind]['metrics']['weighted']
                for metric in METRICS:np.testing.assert_allclose(actual[metric],expected[metric],rtol=0,atol=1e-9)
                control_checks.append(dict(grouping=group,arm=arm,kind=kind,metrics_checked=5))
    result=dict(schema='locked_K3_contrast_R1_human_comparison_v1',status='complete' if len(proof)==60 else 'available_valid_observers_only',
        registration=binding(registration),TRAIN_review=reg['TRAIN_review'],selection=review['selection'],results=results,
        independent_held_replays=proof,old_control_metric_replays=control_checks,task='3class',classes=protocol['tasks']['3class']['classes'],
        human_observations=10800,subjects=20,primary_confidence='parametric',secondary_confidence='histogram',
        new_fits=0,new_native_paths=0,held_outcomes_selected_settings=False,context_specific_pipeline_not_final_identity=True,
        native_repeats_per_head_per_image=1,final_R10_confirmation=False,independent_final_test=False,
        prior_ledger=reg['prior_ledger'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__))
    result['figure']=figure(result,output);write_json(output/'comparison.json',result);return result


def figure(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(17,8.8));fig.subplots_adjust(left=.06,right=.94,top=.83,bottom=.16,hspace=.65,wspace=.36)
    data=result['results']['source'];colors={'reference':'#71849b','c1':'#b87833','selected':'#078b83','noimage':'#998ba6'}
    names=('accuracy','DT','RT','C');labels=('Choice accuracy (%)','Mean decisionTimes (s)','Mean reactionTimes (s)','Mean confidence (0–100)')
    def line(oof,name,side):
        noises=sorted({r['noise_level'] for r in oof['curves']});values=[]
        for n in noises:
            cells=[r for r in oof['curves'] if r['noise_level']==n]
            v=[r[side+'_accuracy'] if name=='accuracy' else r[side][name] for r in cells]
            values.append(np.average(v,weights=[r['validation_rows'] for r in cells])*(100 if name=='accuracy' else 1))
        return np.array(noises)*100,values
    base=data['reference']['parametric']['oof']
    for ax,name,label in zip(axes[0],names,labels):
        ax.plot(*line(base,name,'human'),'ko-',label='Human20')
        for arm,style in [('reference','^--'),('c1','d--'),('selected','s-'),('noimage',':')]:
            values=data[arm] if arm=='noimage' else data[arm]['parametric']
            if values['all_required_folds_valid'] and values['oof']:ax.plot(*line(values['oof'],name,'model'),style,color=colors[arm],label=arm)
        ax.set(xlabel='Gray-pixel noise (%)',ylabel=label);ax.grid(alpha=.16)
        if name in ('accuracy','C'):ax.set_ylim(0,100)
    matrices=[base['human_confusion']]+[data[a]['parametric']['oof']['model_confusion'] for a in ('reference','c1','selected')]
    for ax,matrix,title in zip(axes[1],matrices,['Human','Matched reference R1','Old c1 pipeline R1','TRAIN-selected contrast R1']):
        m=np.array(matrix)*100;im=ax.imshow(m,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for y in range(3):
            for x in range(5):ax.text(x,y,f'{m[y,x]:.1f}',ha='center',va='center',fontsize=8.5,color='white' if m[y,x]>55 else '#193040')
        ax.set(title=title,xticks=range(5),xticklabels=result['classes']+['Tie','No choice'],yticks=range(3),yticklabels=result['classes'],xlabel='Response',ylabel='True class');ax.tick_params(axis='x',rotation=28)
    fig.colorbar(im,cax=fig.add_axes([.96,.2,.012,.28]),label='Responses within class (%)')
    fig.suptitle('K3 fixed full-Wang R1 | TRAIN-locked contrast pipeline, held-source predictions',fontsize=15,y=.97)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
    fig.text(.06,.065,'Contrast .25 selected only for source0/source2 using TRAIN; all other contexts keep c1/reference. No new observer fit or held selection.',fontsize=9)
    fig.text(.06,.035,'Same-cohort adaptive internal validation; one native trajectory/image, fold-specific heads. No final single-identity R10 or confidence interval is implied.',fontsize=9)
    p=output/'K3_TRAIN_selected_contrast_human_fit.png';fig.savefig(p,dpi=180);fig.savefig(p.with_suffix('.svg'));plt.close(fig);return binding(p)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--registration',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args();r=compare(a.registration,a.output);print(json.dumps(dict(status=r['status'],new_fits=0,source_metrics=r['results']['source']['selected']['parametric']['metrics']['weighted'])))
