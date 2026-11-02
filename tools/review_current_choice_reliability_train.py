"""Independent TRAIN recount of choice diagnostics and one reliability gate."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from scipy.stats import rankdata
from behavioral.pilot.common import read,sha
from behavioral.research.human_native_comparison import training_rows,native_rows
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.audit_native_link_human_result import response_matrix
from tools.review_mean_confidence_transfer import weights
from tools.confidence_transfer_common import require,load_task
from tools.fit_human_bridge_native import binding
from tools.fit_pooled_observation import read_native
from tools.extract_current_decision_features import physical_id
from tools.kaggle_parallel_vision import write_json


def partial(x,y,z):
    x,y,z=np.asarray(x,float),np.asarray(y,float),np.asarray(z,float);keep=np.isfinite(x)&np.isfinite(y)&np.isfinite(z).all(1)
    if keep.sum()<8:return None
    a,b=rankdata(x[keep]),rankdata(y[keep]);m=np.column_stack((np.ones(keep.sum()),*[rankdata(v) for v in z[keep].T]))
    u,s,_=np.linalg.svd(m,full_matrices=False);u=u[:,s>s.max()*max(m.shape)*np.finfo(float).eps]
    a=a-u@(u.T@a);b=b-u@(u.T@b)
    if np.linalg.norm(a)<1e-10 or np.linalg.norm(b)<1e-10:return None
    return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))


def measures(h,m,groups):
    labels=np.array([g[1] for g in groups]);mid=(h+m)/2
    jsd=float(np.mean((.5*rel_entr(h,mid)+.5*rel_entr(m,mid)).sum(1))/np.log(2))
    off=[];missing=0
    for a,b,c in zip(h,m,labels):
        a,b=np.delete(a,c),np.delete(b,c)
        if a.sum()<=0:continue
        if b.sum()<=0:off.append(1.);missing+=1;continue
        a,b=a/a.sum(),b/b.sum();mid=(a+b)/2
        off.append(float((.5*rel_entr(a,mid)+.5*rel_entr(b,mid)).sum()/np.log(2)))
    return dict(choice_jsd=jsd,accuracy_mae=float(np.mean(abs(h[np.arange(len(h)),labels]-m[np.arange(len(m)),labels]))),
        conditional_wrong_response_JSD=float(np.mean(off)) if off else None,human_error_groups_with_no_model_errors=missing,response_frequencies=m.mean(0).tolist())


def matrix(rows,vectors,groups):
    out=np.zeros((len(groups),vectors.shape[1]));total=np.zeros(len(groups));gi={g:i for i,g in enumerate(groups)}
    for r,v,w in zip(rows,vectors,weights(rows,False)):
        i=gi[float(r['noise_level']),int(r['label'])];out[i]+=w*v;total[i]+=w
    return out/total[:,None]


def check_metrics(actual,saved):
    for k in ('choice_jsd','accuracy_mae','conditional_wrong_response_JSD'):
        if actual[k] is None:
            if saved[k] is not None:raise ValueError('Undefined error allocation became a valid score')
        else:np.testing.assert_allclose(actual[k],saved[k],rtol=0,atol=1e-10)
    np.testing.assert_allclose(actual['response_frequencies'],saved['response_frequencies'],rtol=0,atol=1e-10)
    if actual['human_error_groups_with_no_model_errors']!=saved['human_error_groups_with_no_model_errors']:raise ValueError('Absent model error groups differ')


def proxy(e,temperature):
    lengths=np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.;s=np.einsum('ntk,t->nk',e,lengths);k=s.shape[1]
    logits=temperature*(s+1e-9)/(s.sum(1,keepdims=True)+k*1e-9);p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    out=np.zeros((len(e),k+2));positive=s.sum(1)>0;tie=positive&((s==s.max(1,keepdims=True)).sum(1)!=1)
    out[positive&~tie,:k]=p[positive&~tie];out[tie,k]=1.;out[~positive,k+1]=1.;return out,s


def review(diagnostic,output):
    tick=time.monotonic();cpu=time.process_time();diagnostic,output=Path(diagnostic).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent TRAIN diagnostic reviews')
    d=read(diagnostic);require(d['registration']);reg=read(d['registration']['path'])
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered diagnostic changed')
    for name in ('feature_ledger','feature_review','confidence_registration','confidence_TRAIN_review','confidence_fit_plan','prior_ledger','feature_registration','K4_quartergain_bank'):require(reg[name])
    feature_proof=read(reg['feature_review']['path'])
    if feature_proof['status']!='verified' or feature_proof['cache_ledger']!=reg['feature_ledger']:raise ValueError('Feature proof differs')
    ledger=read(reg['feature_ledger']['path']);feature_reg=read(reg['feature_registration']['path']);conf=read(reg['confidence_registration']['path']);cpu4={};quarter={}
    for spec in reg['K4_cpu_fits']:
        require(spec);r=read(spec['path'])
        for c in r['contexts']:cpu4[c['name']]=dict(c,temperature=c.get('final_temperature',r.get('shared_neural_temperature')))
    for c in read(reg['K4_quartergain_bank']['path'])['candidates']:
        require(dict(path=c['endpoint_path'],sha256=c['endpoint_sha256']));quarter[c['context']]=read_native(c['endpoint_path'])
    checks=0;records=[]
    for task in ('3class','4class'):
        protocol,human,views=load_task(conf,task);k=int(task[0]);spec=next(a['manifest'] for a in ledger['attempts'] if a['task']==task);require(spec);fm=read(spec['path']);require(fm['features'])
        with Path(fm['features']['path']).open(encoding='utf-8') as f:features={r['physical_id']:r for line in f for r in [json.loads(line)]}
        require(feature_reg['origin_jobs'][task]);job=read(feature_reg['origin_jobs'][task]['path'])['jobs'][0]
        cap=(HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule)(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        for grouping in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][grouping]:
            name=f"{grouping}_{fold['fold']}";train=training_rows(human,fold,grouping);hm=response_matrix(train,True,k);groups=sorted(hm);h=np.array([hm[g] for g in groups])
            for arm in ('reference','pipeline'):
                saved=next(r for r in d['records'] if (r['task'],r['context'],r['arm'])==(task,name,arm));nf=native_rows(views[name,arm]['native'],fold,grouping)
                if saved['TRAIN_signature']!=fold['train_signature'] or saved['held_human_outcomes_used'] or saved['human_TRAIN_rows']!=len(train):raise ValueError('Original ownTRAIN scope changed')
                nm=response_matrix(nf,False,k);check_metrics(measures(h,np.array([nm[g] for g in groups]),groups),saved['native']);checks+=1
                for i,bins in enumerate((5,10,15,20,25,30)):
                    ev=np.array([features[physical_id(r)]['exposure_prefix_Hz_seconds'][i] for r in nf]);soft=np.zeros((len(nf),k+2));hard=soft.copy()
                    for j,v in enumerate(ev):
                        if v.sum()==0:soft[j,k+1]=1.;hard[j,k+1]=1.
                        else:
                            soft[j,:k]=v/v.sum();ids=np.flatnonzero(v==v.max());hard[j,int(ids[0]) if len(ids)==1 else k]=1.
                    s=saved['diagnostic_prefixes'][i]
                    if s['bins']!=bins:raise ValueError('Temporal prefix order changed')
                    for vectors,key in [(soft,'relative_signal_fraction_diagnostic'),(hard,'static_argmax_diagnostic')]:
                        check_metrics(measures(h,matrix(nf,vectors,groups),groups),s[key]);checks+=1
                raw=np.array([cap.evidence(r['setting']['evidence_case'],r) for r in nf]);lengths=np.diff(np.rint(np.linspace(50,1050,31)/.1)*.1)/1000.;strength=np.einsum('ntk,t->nk',raw,lengths)
                vectors=np.zeros((len(nf),k+2));positive=strength.sum(1)>0;vectors[positive,:k]=strength[positive]/strength[positive].sum(1,keepdims=True);vectors[~positive,k+1]=1.
                check_metrics(measures(h,matrix(nf,vectors,groups),groups),saved['raw_trained_head_fraction_diagnostic']);checks+=1
                if task=='4class':
                    p,_=proxy(raw,cpu4[name]['temperature']['temperature']);s=saved['old_fitted_native_surrogate'];check_metrics(measures(h,matrix(nf,p,groups),groups),s['predicted_human_metrics'])
                    np.testing.assert_allclose(measures(np.array([nm[g] for g in groups]),matrix(nf,p,groups),groups)['choice_jsd'],s['predicted_native_matrix_JSD'],rtol=0,atol=1e-10);checks+=2
                    if arm=='pipeline':
                        pq,_=proxy(raw*.25,cpu4[name]['temperature']['temperature']);q=native_rows(quarter[name],fold,grouping);qi={r['index']:r for r in q};w=weights(nf,False);change=[];wl=[];lo=[];lq=[]
                        for j,r in enumerate(nf):
                            r2=qi[r['index']]
                            if r['choice']>=0 and r2['choice']>=0 and p[j,:k].sum()>0:
                                change.append(r['choice']!=r2['choice']);wl.append(w[j]);lo.append(-np.log(p[j,r['choice']]));lq.append(-np.log(pq[j,r2['choice']]))
                        a=s['existing_gain_counterexample'];np.testing.assert_allclose(np.average(change,weights=wl),a['native_choice_change_fraction'],rtol=0,atol=1e-12)
                        np.testing.assert_allclose([np.average(lo,weights=wl),np.average(lq,weights=wl),np.abs(p-pq).max()],
                            [a['old_surrogate_mean_native_NLL_full'],a['old_surrogate_mean_native_NLL_quarter'],a['maximum_proxy_probability_change_under_quartergain']],rtol=0,atol=1e-10);checks+=4
                # Human C means and rate summaries are recounted by condition/image.
                hw=weights([r for r in train if str(r['valid_C']).lower() in ('true','1')],True);valid_h=[r for r in train if str(r['valid_C']).lower() in ('true','1')]
                y=[];x=[];images=[]
                for g in groups:
                    hi=[i for i,r in enumerate(valid_h) if (float(r['noise_level']),int(r['true_label_vision']))==g]
                    y.append(float(np.average([valid_h[i]['confidence_0_100'] for i in hi],weights=hw[hi])))
                    vv=[]
                    for r in nf:
                        if r['choice']<0 or (float(r['noise_level']),r['label'])!=g:continue
                        q=features[physical_id(r)]['relative_allK_population_gap'];q=min(1-1e-6,max(1e-6,q));v=[np.log1p(r['gap_hz']),np.log(max(r['L_s'],.0001)),np.log(q/(1-q))];vv.append(v)
                        hs=[a for a in valid_h if a['source_id']==r['source_id'] and float(a['noise_level'])==float(r['noise_level'])]
                        if hs:images.append([np.average([a['confidence_0_100'] for a in hs],weights=weights(hs,True)),*v])
                    x.append(np.mean(vv,axis=0) if vv else [np.nan]*3)
                x,images=np.array(x),np.array(images);cond=partial(y,x[:,2],x[:,:2]);image=partial(images[:,0],images[:,3],images[:,1:3]) if len(images) else None
                rs=saved['reliability']
                for a,b in [(cond,rs['condition_partial_rank_C_relative_gap_given_loggap_logL']),(image,rs['image_partial_rank_C_relative_gap_given_loggap_logL'])]:
                    if a is None:
                        if b is not None:raise ValueError('Undefined partial correlation gained a value')
                    else:np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
                qualified=cond is not None and image is not None and cond>.2 and image>.1 and sum(r['choice']>=0 for r in nf)/len(nf)>=.8
                if qualified!=rs['qualified']:raise ValueError('Prospective reliability gate changed')
                records.append(dict(task=task,context=name,grouping=grouping,arm=arm,reliability_qualified=qualified,condition_partial_rank=cond,image_partial_rank=image));checks+=2
    summary={}
    for task in ('3class','4class'):
        rows=[r for r in records if r['task']==task and r['grouping']=='source' and r['arm']=='pipeline'];n=sum(r['reliability_qualified'] for r in rows)
        if n!=d['summary'][task]['reliability_source_contexts_qualified'] or (n>=3)!=d['summary'][task]['one_reliability_control_eligible']:raise ValueError('Task gate changed')
        summary[task]=dict(source_contexts_qualified=n,reliability_control_eligible=n>=3)
    result=dict(schema='independent_current_choice_reliability_TRAIN_review_v1',status='verified',diagnostic=binding(diagnostic),registration=d['registration'],summary=summary,
        records=records,arithmetic_checks=checks,all40context_arm_views_recounted=len(records)==40,held_human_outcomes_used=False,
        new_predictive_fits=0,new_native_paths=0,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_ledger=binding(diagnostic),all_prior_costs_retained=True,source_sha256=sha(__file__),human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.diagnostic,a.output)
    print(json.dumps({k:r[k] for k in ('status','arithmetic_checks','summary')}))
