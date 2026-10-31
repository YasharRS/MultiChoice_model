"""Audit H2 TRAIN scales/selections and reconstruct reports without new fits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_native,make_target,moments,predict as legacy_predict,quadrature,summary_distance
from behavioral.research import incoming_confidence as h2,timed_confidence
from behavioral.research.fast_observation import weighted_quantile
from behavioral.research.study import folds
from tools.fit_incoming_confidence_humans import checked_parent,add_features
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,METRICS
from tools.review_coupling_humans import require,same_scores,pattern_report,curves
from tools.review_timed_confidence_humans import check_calibration as check_old


def explicit_predictions(native,calibration):
    if calibration['confidence']['kind']!=h2.KIND:
        return timed_confidence.predict(calibration['theta'],native,calibration['confidence'])
    theta=np.asarray(calibration['theta'],float)
    require(theta.shape==(8,) and np.isfinite(theta).all() and np.all(theta>=timed_confidence.EXTENDED_BOUNDS[:,0])
        and np.all(theta<=timed_confidence.EXTENDED_BOUNDS[:,1]),'H2 parameters outside registered bounds')
    scale=calibration['feature']['scale_hzs']
    require(np.isfinite(scale) and scale>0,'Invalid H2 TRAIN scale')
    incoming=np.array([native.rows[i]['incoming_chosen_margin_hzs'] for i in native.valid_indices])/scale
    value=legacy_predict(theta[:7],native)
    value['C']=100*expit(theta[4]+theta[5]*incoming[:,None]-theta[7]*native.log_latency[:,None]+theta[6]*quadrature()[None,:,2])
    return value


def explicit_score(target,native,calibration):
    values=explicit_predictions(native,calibration);continuous={}
    for group,indices in native.group_indices.items():
        if len(indices):
            weights=np.repeat(native.weights[native.valid_indices[indices]]/64,64)
            continuous[group]={key:weighted_quantile(value[indices].ravel(),weights) for key,value in values.items()}
    result=summary_distance(target,native.groups,native.matrix,continuous)
    result['time_quantile']=(result['DT_quantile']+result['RT_quantile'])/2
    return result


def check(target,native,calibration,base):
    kind=calibration['confidence']['kind']
    if kind!=h2.KIND:
        check_old(target,native,calibration,kind,base)
    else:
        require(calibration['status']=='converged','Invalid H2 has no valid score')
        expected=float(np.quantile(np.abs([native.rows[i]['incoming_chosen_margin_hzs'] for i in native.valid_indices]),.95))
        require(expected>0 and expected==calibration['feature']['scale_hzs'],'H2 normalization is not outer/inner TRAIN only')
        require(calibration['feature']['human_trial_time_used'] is False and calibration['feature']['true_class_used'] is False,'Forbidden H2 feature')
        # Reuse existing optimizer/convergence validation on a temporary feature
        # coordinate; separately reconstruct the confidence equation above.
        temporary=h2.transformed(native,expected)
        check_old(target,temporary,h2.internal(calibration),'gap_time',base)
    values=explicit_predictions(native,calibration)
    measured=explicit_score(target,native,calibration)
    same_scores(measured,calibration['training'])
    require(np.array_equal(np.asarray(calibration['theta'])[:4],np.asarray(base)[:4]),'Report-time parameters changed')
    require(np.all((values['C']>=0)&(values['C']<=100)),'Confidence outside0..100')
    return measured


def predictions(rows,k,calibration,fold,view):
    native=make_native(rows,k);values=explicit_predictions(native,calibration)
    values['DT']=np.exp(values['DT']);values['RT']=np.exp(values['RT'])
    require(np.all(values['DT']>0) and np.all(values['RT']>=values['DT']),'Invalid report times')
    lookup={int(i):j for j,i in enumerate(native.valid_indices)};result=[]
    for i,row in enumerate(rows):
        j=lookup.get(i)
        result.append(dict(source_id=row['source_id'],noise_level=row['noise_level'],label=row['label'],choice=row['choice'],
            correct=row['choice']==row['label'],tie=row['tie'],timeout=row['timeout'],fold=fold,repeat=row['repeat'],slot=row['slot'],
            physical_native_path=row['physical_native_path'],view=view['id'],physical_candidate=view['physical_candidate'],
            **{key:None if j is None else float(value[j].mean()) for key,value in values.items()}))
    return result


def figure(summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');x=np.array(NOISES)*100
    for name,color,label in [('reference','#bd7653','Previous H0/H1'),('selected','#27866d','TRAIN-selected H0/H1/H2')]:
        rows=[next(r for r in summary['curves'][name] if r['noise_level']==noise and r['correct'] is None) for noise in NOISES]
        axes[0].plot(x,[r['model']['C'] for r in rows],'s--',color=color,label=label)
        if name=='reference':axes[0].plot(x,[r['human']['C'] for r in rows],'o-',color='#1976a3',label='Human')
        axes[1].bar(0 if name=='reference' else 1,summary['aggregate'][name]['confidence_quantile'],color=color)
    axes[0].set(xlabel='Gray-pixel noise (%)',ylabel='Mean confidence (0-100)',ylim=(0,100),xticks=x,title='Source-held-out confidence')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.15)
    axes[1].set(xticks=[0,1],xticklabels=['Previous H0/H1','TRAIN-selected'],ylabel='Confidence quantile error',title='All10 source/subject folds')
    axes[1].grid(axis='y',alpha=.15)
    fig.suptitle(summary['task']+' | incoming evidence + neural time: confidence only')
    fig.supxlabel('Previously studied internal subset; choices and report times fixed. H2 uses actual incoming chosen margin until neural decision.\nNot observed human trial RT/DT; not a recurrent confidence mechanism; no independent final validation or uncertainty band.',fontsize=8)
    for ext in ('png','svg'):fig.savefig(output/('confidence_comparison.'+ext),dpi=180)
    plt.close(fig)


def review(fit,output):
    fit,output=map(lambda p:Path(p).resolve(),(fit,output))
    if output.exists():raise FileExistsError('Preserve every H2 review')
    result=read(fit/'result.json');b=result['binding']
    require(result['status']=='complete' and result['schema']=='nested_incoming_confidence_followup_v1','Complete H2 study required')
    for key,path in [('previous_fit_sha256',Path(b['previous_fit'])/'result.json'),('previous_review_sha256',b['previous_review']),
        ('extension_protocol_sha256',b['extension_protocol']),('cohort_sha256',Path(b['human_root'])/'cohort.json'),('trials_sha256',Path(b['human_root'])/'trials.csv'),
        ('code_sha256',ROOT/'tools/fit_incoming_confidence_humans.py'),('model_sha256',ROOT/'behavioral/research/incoming_confidence.py'),
        ('reused_H0_H1_source_sha256',ROOT/'behavioral/research/timed_confidence.py')]:
        require(sha(path)==b[key],'H2 bound source changed: '+key)
    old,m,views,human,original,parents,coverage=checked_parent(Path(b['previous_fit']),Path(b['previous_review']),Path(b['human_root']))
    native,proof=add_features(m,views,original);k=int(m['task'][0])
    require(b['coverage']==coverage and proof==b['feature_proof'] and b['folds']==old['binding']['folds'],'H2 input/fold/coverage differs')
    require(len(result['folds'])==10 and {(r['grouping'],r['fold']) for r in result['folds']}=={(g,f) for g in ('source','subject') for f in range(5)},'Ten distinct outer folds required')
    predicted={name:[] for name in ('reference','selected')};scores={name:[] for name in predicted}
    selections=[];checks=0;outer_h2=0
    for record,previous,parent in zip(result['folds'],old['folds'],parents):
        grouping,fold,v=record['grouping'],record['fold'],record['view']
        require((grouping,fold,v)==(parent['grouping'],parent['fold'],parent['view']) and record['view_spec']==views[v],'Physical parent changed')
        groups=b['folds'][grouping]
        train,nf=partition(human,native[v],grouping,groups,fold,False);held,nv=partition(human,native[v],grouping,groups,fold,True)
        require(fingerprint(train)==record['training_rows_sha256'] and fingerprint(held)==record['heldout_rows_sha256'],'Human fold identities changed')
        p=fit/f'{grouping}_{fold}'/'selection.json';require(sha(p)==record['selection_sha256'],'H2 selection changed')
        selection=read(p);prior_path=Path(b['previous_fit'])/f'{grouping}_{fold}'/'selection.json';prior=read(prior_path)
        require(sha(prior_path)==selection['original_selection_sha256']==previous['selection_sha256'],'Previous selection binding changed')
        require(selection['candidates'][:3]==prior['candidates'] and len(selection['candidates'])==4,'H0/H1 fits were silently changed')
        require(selection['training_rows_sha256']==fingerprint(train) and selection['H2_TRAIN_native_sha256']==fingerprint(nf),'H2 TRAIN identity changed')
        inner=folds(train,grouping,n=3);require(selection['inner_folds']==inner,'Inner source/subject split changed')
        candidate=selection['candidates'][3];valid=[]
        require(candidate['kind']==h2.KIND and len(candidate['folds'])==3 and {p['fold'] for p in candidate['folds']}=={0,1,2},'Three distinct H2 inner folds required')
        for part in candidate['folds']:
            number=part['fold'];tr,tn=partition(train,nf,grouping,inner,number,False);va,vn=partition(train,nf,grouping,inner,number,True)
            target=make_target(tr,k);validation=make_target(va,k,target.norms);n=make_native(tn,k)
            if part['status'] in timed_confidence.VALID:
                check(target,n,part['calibration'],moments(target,n))
                measured=explicit_score(validation,make_native(vn,k),part['calibration']);same_scores(measured,part['validation']);valid.append(measured);checks+=1
            else:require('validation' not in part,'Failed H2 inner fit retained a score')
        if candidate['status']=='valid':require(len(valid)==3,'Incomplete H2 inner family');same_scores(mean_scores(valid),candidate['aggregate'])
        else:require('aggregate' not in candidate,'Invalid H2 family retained an aggregate')
        eligible=[c for c in selection['candidates'] if c['status']=='valid'];low=min(c['aggregate']['total'] for c in eligible)
        order=(*timed_confidence.KINDS,h2.KIND)
        expected=min((c for c in eligible if c['aggregate']['total']<=low+.001),key=lambda c:order.index(c['kind']))['kind']
        require(expected==selection['selected_kind']==record['models']['selected']['confidence'],'H2 family was not TRAIN-selected')
        require(record['models']['reference']==previous['models']['selected'],'Previous outer model changed')
        target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k);test=make_native(nv,k)
        raw=record['models']['H2']
        if raw['status'] in timed_confidence.VALID:
            check(target,n,raw['calibration'],parent['calibration']['theta'])
            same_scores(explicit_score(validation,test,raw['calibration']),raw['validation']);outer_h2+=1
        else:require('validation' not in raw,'Invalid H2 outer fit retained a score')
        for name,part in record['models'].items():
            if name=='H2':continue
            if name=='selected':check(target,n,part['calibration'],parent['calibration']['theta'])
            measured=explicit_score(validation,test,part['calibration']);same_scores(measured,part['validation']);scores[name].append(measured)
            if grouping=='source':predicted[name].extend(predictions(nv,k,part['calibration'],fold,views[v]))
        for key in ('choice_jsd','DT_quantile','RT_quantile','time_quantile'):
            require(abs(scores['reference'][-1][key]-scores['selected'][-1][key])<1e-9,'H2 confidence work changed choice/time')
        selections.append(dict(grouping=grouping,fold=fold,kind=expected))
    aggregate={name:mean_scores(values) for name,values in scores.items()}
    for name in aggregate:same_scores(aggregate[name],result['aggregate'][name])
    require(len(predicted['reference'])==len(predicted['selected'])==len(native[0]),'Incomplete source-held-out native coverage')
    for left,right in zip(predicted['reference'],predicted['selected']):
        require(all(left[key]==right[key] for key in ('source_id','noise_level','label','choice','tie','timeout','physical_native_path','DT','RT')),'An individual neural path/time report changed')
    patterns,matrices=pattern_report(human,predicted,k)
    summary=dict(schema='verified_nested_incoming_confidence_review_v1',status='verified',task=m['task'],coverage=coverage,
        aggregate=aggregate,heldout_patterns=patterns,confusion_counts=matrices,curves=curves(human,predicted),selections=selections,
        inner_H2_scores_reconstructed=checks,outer_H2_scores_reconstructed=outer_h2,outer_comparison_scores=20,
        fit=str(fit),fit_sha256=sha(fit/'result.json'),review_code_sha256=sha(__file__),
        choices_and_time_reports_unchanged=True,new_neural_trials=0,new_optimizer_fits=0,formal_human_fit_acceptance=False,
        interpretation='Conditional sensory/report confidence comparison on an internal previously used subset; H2 is not a recurrent confidence mechanism',goal_complete=False)
    output.mkdir(parents=True)
    for name,rows in predicted.items():write(output/(name+'_heldout_predictions.json'),rows)
    figure(summary,output);write(output/'comparison.json',summary)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=review(a.fit,a.output)
    print(json.dumps({key:r[key] for key in ('status','task','aggregate')}))
