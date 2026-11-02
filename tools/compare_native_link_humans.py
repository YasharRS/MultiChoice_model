"""Held comparison after a separately sealed ownTRAIN observer review.

No fitting or setting/head selection. Preserve the originally registered human
margins and report native choices even if an observation calibration is invalid.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.native_link_human_comparison import context_native,training_rows,native_rows,CONTEXTS
from tools.fit_native_link_observers import check_native,binding
from tools.fit_pooled_observation import checked_protocol
from tools.summarize_pooled_human_fit import METRICS,summarize_records,predict_noimage,metrics_for_prediction,score_curves,ratios
from tools.summarize_staged_pooled_fit import manual_choice,replay_case,paired_comparison
from tools.kaggle_parallel_vision import write_json


def choice_record(human,native,k,fold):
    groups,hm,nm,metrics=manual_choice(human,native,k)
    return dict(fold=int(fold['fold']),validation_rows=len(human),metrics=metrics,
        ratios=dict(choice_jsd=metrics['choice_jsd']/fold['norms']['choice_jsd'],accuracy_mae=metrics['accuracy_mae']/fold['accuracy_margin']),
        condition_groups=[list(g) for g in groups],human_response_matrix=hm.tolist(),native_response_matrix=nm.tolist(),
        human_accuracy=float(np.mean(hm[np.arange(len(hm)),[g[1] for g in groups]])),
        model_accuracy=float(np.mean(nm[np.arange(len(nm)),[g[1] for g in groups]])),
        unique_decision_fraction=float(nm[:,:k].sum(1).mean()))


def compare(fits,review_path,output,*,technical_report_repair=None):
    fits,review_path,output=map(lambda p:Path(p).resolve(),(fits,review_path,output))
    if output.exists():raise FileExistsError('Retain every held comparison')
    reviewed=read(review_path);ledger=read(fits/'outer_ledger.json');plan=read(fits/'plan.json')
    if (reviewed['status'] not in ('verified','verified_available_invalid_preserved')
            or reviewed['held_evaluation_performed'] or reviewed['observer_ledger']!=binding(fits/'outer_ledger.json')
            or reviewed['plan']!=binding(fits/'plan.json')):raise ValueError('Separately sealed exact TRAIN observer bank required first')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('TRAIN fitter interpretation changed')
    reg=read(plan['registration']['path'])
    if binding(plan['registration']['path'])!=plan['registration']:raise ValueError('Prospective comparison changed')
    for name,digest in reg['review_source_sha256'].items():
        if sha(ROOT/name)!=digest:
            if technical_report_repair is None:raise ValueError('Registered held comparison source changed')
            repair=read(technical_report_repair)
            if (name!='tools/compare_native_link_humans.py' or repair['schema']!='registered_report_metadata_repair_v1'
                    or repair['old_source_sha256']!=digest or repair['new_source_sha256']!=sha(ROOT/name)
                    or repair['original_source']['sha256']!=digest or binding(repair['original_source']['path'])!=repair['original_source']
                    or repair['observer_ledger']!=binding(fits/'outer_ledger.json')
                    or repair['TRAIN_review']!=binding(review_path)
                    or repair['registration']!=plan['registration'] or repair['new_model_fit_allowed']
                    or binding(repair['authorization']['path'])!=repair['authorization']):
                raise ValueError('Unbound report repair cannot alter a registered comparison')
    protocol=checked_protocol(reg['protocol']['path']);reference,heads=check_native(plan['native_bank']['path'],reg)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class'];results={};proof=[]
    verified={(r['context'],r['arm'],r['kind']):r for r in reviewed['checked']}
    output.mkdir(parents=True)
    for grouping in ('source','subject'):
        task=read(fits/grouping/'TRAIN_task.json');field='source_id' if grouping=='source' else 'subject_id'
        records={arm:{kind:[] for kind in ('histogram','parametric')} for arm in ('reference','pipeline')}
        choices={arm:[] for arm in ('reference','pipeline')};controls=[]
        for fold in protocol['tasks']['4class']['folds'][grouping]:
            name=grouping+'_'+str(fold['fold']);entry=next(c for c in task['contexts'] if c['name']==name)
            train=training_rows(human,fold,grouping);held=[r for r in human if r[field] in fold['validation_ids']]
            target=make_target(held,4,norms=fold['norms']);chosen=context_native(reference,heads,name)
            for arm,all_native in [('reference',reference),('pipeline',chosen)]:
                nf=native_rows(all_native,fold,grouping)
                nv=[r for r in all_native if r['source_id'] in fold['validation_ids']] if grouping=='source' else all_native
                choices[arm].append(choice_record(held,nv,4,fold))
                spec=entry['models'][arm]['TRAIN_result']
                if binding(spec['path'])!=spec:raise ValueError('Locked TRAIN observer changed')
                fitted=read(spec['path'])
                if arm=='reference':
                    prediction=predict_noimage(fitted['noimage_TRAIN_mapping'],[g[0] for g in target.groups])
                    metrics=metrics_for_prediction(target,prediction)
                    controls.append(dict(status='converged',fold=int(fold['fold']),validation_rows=len(held),metrics=metrics,
                        ratios=ratios(metrics,fold),curves=score_curves(target,prediction),condition_groups=[list(g) for g in target.groups],
                        native_response_matrix=prediction['matrix'].tolist(),human_response_matrix=target.matrix.tolist(),human_valid_counts=target.counts))
                for c in fitted['calibrations']:
                    kind=c['kind'];item=dict(status=c['status'],fold=int(fold['fold']),validation_rows=len(held))
                    check_arm='reference' if arm=='pipeline' and name not in CONTEXTS else arm
                    if c['status']=='converged':
                        key=name,check_arm,kind
                        if key not in verified or verified[key]['TRAIN_result']!=spec:raise ValueError('Unverified observer cannot score held outcomes')
                        value=score(target,make_native(nv,4),c['calibration'])
                        replay=replay_case(train,held,nf,nv,dict(confidence=kind,calibration=c['calibration'],validation=value),4)
                        proof.append(dict(context=name,arm=arm,kind=kind,**replay))
                        item.update(value,metrics={m:value[m] for m in METRICS},ratios=ratios(value,fold),
                            missing_model_groups=max(e['missing_model_groups'] for e in value['endpoint_errors'].values()))
                    records[arm][kind].append(item)
        results[grouping]={arm:{kind:summarize_records(values,4) for kind,values in kinds.items()} for arm,kinds in records.items()}
        results[grouping]['noimage']=summarize_records(controls,4);results[grouping]['native_choices']=choices
        results[grouping]['paired']={kind:paired_comparison(results[grouping]['pipeline'][kind],results[grouping]['reference'][kind],results[grouping]['noimage']) for kind in ('histogram','parametric')}
    result=dict(schema='native_link_K4_native_R1_human_comparison_v1',status='complete' if len(proof)==40 else 'available_valid_observers_only',
        observer_ledger=binding(fits/'outer_ledger.json'),TRAIN_review=binding(review_path),registration=plan['registration'],
        task='4class',human_observations=14400,subjects=20,classes=protocol['tasks']['4class']['classes'],
        results=results,independent_held_replays=proof,primary_confidence='parametric',
        context_specific_pipeline_not_final_identity=True,native_repeats_per_head_per_image=1,
        new_parameters_selected_by_held_outcomes=False,independent_final_test=False,
        final_R10_confirmation=False,overall_human_fit_goal_achieved=False,goal_complete=False,source_sha256=sha(__file__))
    if technical_report_repair is not None:result['technical_report_repair']=binding(technical_report_repair)
    result['figure']=figure(result,output)
    write_json(output/'comparison.json',result);return result


def figure(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=result['results']['source'];control=source['noimage']['oof'];fig,axes=plt.subplots(2,3,figsize=(14,8.5),constrained_layout=True)
    x=sorted({c['noise_level'] for c in control['curves']})
    def values(oof,name,side):
        output=[]
        for noise in x:
            curves=[c for c in oof['curves'] if c['noise_level']==noise]
            pairs=[(c[side+'_accuracy'] if name=='accuracy' else c[side][name],c['validation_rows']) for c in curves]
            pairs=[p for p in pairs if p[0] is not None]
            output.append(float(np.average([p[0] for p in pairs],weights=[p[1] for p in pairs])) if pairs else np.nan)
        return output
    for ax,name,label in zip(axes.flat[:4],('accuracy','DT','RT','C'),('Correct choice probability','Mean decisionTimes (s)','Mean reactionTimes (s)','Mean confidence (0–100)')):
        ax.plot(x,values(control,name,'human'),'ko-',label='Human20');ax.plot(x,values(control,name,'model'),':',color='gray',label='No-image TRAIN control')
        for arm,color in [('reference','#5c6f82'),('pipeline','#007f73')]:
            a=source[arm]['parametric']
            if a['all_required_folds_valid'] and a['oof']:
                ax.plot(x,values(a['oof'],name,'model'),'s-' if arm=='pipeline' else '^--',color=color,label=arm+' / R1')
        ax.set(xlabel='Gray-pixel noise fraction',ylabel=label,xticks=x);ax.grid(alpha=.2)
        ax.set_ylim(0,1 if name=='accuracy' else 100 if name=='C' else max([.01]+[v for line in ax.lines for v in line.get_ydata() if np.isfinite(v)])*1.12)
        if name=='accuracy':ax.legend(fontsize=8)
    def native_matrix(arm):
        records=source['native_choices'][arm];weights=np.array([r['validation_rows'] for r in records]);matrices=[]
        for r in records:matrices.append(np.array(r['native_response_matrix']).reshape(5,4,6).mean(0))
        return np.average(matrices,axis=0,weights=weights)
    for ax,m,title in [(axes.flat[4],control['human_confusion'],'Human'),(axes.flat[5],native_matrix('pipeline'),'Registered head/fallback pipeline; R1')]:
        a=np.asarray(m);image=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set(xticks=range(6),xticklabels=result['classes']+['tie','no decision'],yticks=range(4),yticklabels=result['classes'],title=title,xlabel='Response',ylabel='True class')
        ax.tick_params(axis='x',rotation=25)
        for i in range(4):
            for j in range(6):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',color='white' if a[i,j]>.55 else 'black')
        fig.colorbar(image,ax=ax,fraction=.035)
    fig.suptitle('Four-class human-TRAIN spike head → full2000-neuron Wang | source-grouped internal comparison\nFold-specific pipeline,not one finalidentity;R1 uncertainty and finalR10 acceptance remain unresolved',fontsize=11)
    path=output/'fourclass_human_head_native_R1.png';fig.savefig(path,dpi=180);plt.close(fig);return str(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fits','TRAIN-review','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--technical-report-repair',type=Path)
    a=p.parse_args();r=compare(a.fits,a.TRAIN_review,a.output,technical_report_repair=a.technical_report_repair);print(json.dumps(dict(status=r['status'],final_R10_confirmation=False)))
