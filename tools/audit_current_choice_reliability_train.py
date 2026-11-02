"""Own-TRAIN localization of native choice mismatch and one reliability score.

No new predictor is fitted. Static evidence fractions/argmaxes are diagnostics,
not Wang probabilities or a substitute for actual spiking decisions.
"""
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
from behavioral.pilot.observation import make_native,balanced_weights
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.native_choice_link import link_probabilities
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.confidence_transfer_common import load_task,require
from tools.compare_mean_confidence_transfer import route
from tools.extract_current_decision_features import physical_id
from tools.fit_human_bridge_native import binding
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def partial_rank(x,y,controls):
    x,y,z=np.asarray(x,float),np.asarray(y,float),np.asarray(controls,float)
    mask=np.isfinite(x)&np.isfinite(y)&np.isfinite(z).all(axis=1)
    if mask.sum()<8:return None
    a,b=rankdata(x[mask]),rankdata(y[mask]);z=np.column_stack((np.ones(mask.sum()),*[rankdata(c) for c in z[mask].T]))
    a=a-z@np.linalg.lstsq(z,a,rcond=None)[0];b=b-z@np.linalg.lstsq(z,b,rcond=None)[0]
    if np.linalg.norm(a)<1e-10 or np.linalg.norm(b)<1e-10:return None
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))


def metrics(h,m):
    midpoint=(h+m)/2;labels=np.tile(np.arange(h.shape[1]-2),len(h)//(h.shape[1]-2))
    # Caller uses sorted(noise,label) with every class present at every noise.
    jsd=float(np.mean((.5*rel_entr(h,midpoint)+.5*rel_entr(m,midpoint)).sum(axis=1))/np.log(2))
    error=float(np.mean(abs(h[np.arange(len(h)),labels]-m[np.arange(len(m)),labels])))
    off=[];missing=0
    for a,b,label in zip(h,m,labels):
        a,b=np.delete(a,label),np.delete(b,label)
        if a.sum()<=0:continue
        if b.sum()<=0:off.append(1.);missing+=1;continue
        a,b=a/a.sum(),b/b.sum();mid=(a+b)/2
        off.append(float((.5*rel_entr(a,mid)+.5*rel_entr(b,mid)).sum()/np.log(2)))
    return dict(choice_jsd=jsd,accuracy_mae=error,conditional_wrong_response_JSD=float(np.mean(off)) if off else None,
        human_error_groups_with_no_model_errors=missing,response_frequencies=m.mean(axis=0).tolist())


def evidence_matrix(native,features,k,groups,prefix,hard):
    w=balanced_weights(native,False);out=np.zeros((len(groups),k+2));gi={g:i for i,g in enumerate(groups)};mass=np.zeros(len(groups))
    for r,weight in zip(native,w):
        v=np.array(features[physical_id(r)]['exposure_prefix_Hz_seconds'][prefix]);g=gi[float(r['noise_level']),r['label']];mass[g]+=weight
        if v.sum()==0:out[g,k+1]+=weight
        elif hard:
            winners=np.flatnonzero(v==v.max());out[g,int(winners[0]) if len(winners)==1 else k]+=weight
        else:out[g,:k]+=weight*v/v.sum()
    return out/mass[:,None]


def pooled_vectors(native,vectors,groups):
    w=balanced_weights(native,False);out=np.zeros((len(groups),vectors.shape[1]));total=np.zeros(len(groups));gi={g:i for i,g in enumerate(groups)}
    for r,v,weight in zip(native,vectors,w):
        i=gi[float(r['noise_level']),r['label']];out[i]+=weight*v;total[i]+=weight
    return out/total[:,None]


def gain_invariance_probe(native,quarter,probabilities,quarter_probabilities,k):
    old={r['index']:i for i,r in enumerate(native)};common=0;loss_old=[];loss_new=[];changes=[];weights=[];nw=balanced_weights(native,False)
    if len(quarter)!=len(native):raise ValueError('Exact ownTRAIN quartergain counterpart required')
    for r in quarter:
        i=old[r['index']];a=native[i]
        if any(r[x]!=a[x] for x in ('slot','source_id','label','noise_level','native_seed','repeat')) or r['setting']['mapping_sha256']!=a['setting']['mapping_sha256']:
            raise ValueError('Quartergain pairing changed')
        np.testing.assert_allclose(r['input_mean_hz'],np.asarray(a['input_mean_hz'])*.25,rtol=0,atol=1e-10)
        if a['choice']>=0 and r['choice']>=0:
            p=probabilities[i,:k]
            if p.sum()<=0:continue
            common+=1;changes.append(a['choice']!=r['choice']);weights.append(nw[i])
            loss_old.append(-float(np.log(p[a['choice']])));loss_new.append(-float(np.log(quarter_probabilities[i,r['choice']])))
    return dict(full_and_quarter_unique_paths=common,native_choice_change_fraction=float(np.average(changes,weights=weights)) if common else None,
        old_surrogate_mean_native_NLL_full=float(np.average(loss_old,weights=weights)) if loss_old else None,
        old_surrogate_mean_native_NLL_quarter=float(np.average(loss_new,weights=weights)) if loss_new else None,
        maximum_proxy_probability_change_under_quartergain=float(np.max(np.abs(quarter_probabilities-probabilities))),
        surrogate_uses_relative_evidence_with_fixed_numerical_epsilon=True,new_temperature_or_head_fitted=False,
        interpretation='Native-only paired counterexample on existing negative gain control; not a proposal to expand the closed gain grid.')


def reliability(train,native,features,target,k):
    human={};native_valid=[]
    for r in train:
        if str(r['valid_C']).lower() in ('true','1'):human.setdefault((r['source_id'],float(r['noise_level'])),[]).append(r)
    for r in native:
        if r['choice']>=0:native_valid.append(r)
    grouped={g:[] for g in target.groups};image_rows=[]
    for r in native_valid:
        f=features[physical_id(r)];q=f['relative_allK_population_gap'];v=[np.log1p(r['gap_hz']),np.log(max(r['L_s'],.0001)),float(np.log(np.clip(q,1e-6,1-1e-6)/(1-np.clip(q,1e-6,1-1e-6))))]
        grouped[float(r['noise_level']),r['label']].append(v)
        h=human.get((r['source_id'],float(r['noise_level'])),[])
        if h:image_rows.append((float(np.average([x['confidence_0_100'] for x in h],weights=balanced_weights(h,True))),*v))
    means=np.array([np.mean(grouped[g],axis=0) if grouped[g] else [np.nan]*3 for g in target.groups])
    cond=partial_rank(target.means['C'],means[:,2],means[:,:2]);images=np.array(image_rows)
    image=partial_rank(images[:,0],images[:,3],images[:,1:3]) if len(images) else None
    fraction=len(native_valid)/len(native);qualified=cond is not None and image is not None and cond>.2 and image>.1 and fraction>=.8
    return dict(condition_partial_rank_C_relative_gap_given_loggap_logL=cond,image_partial_rank_C_relative_gap_given_loggap_logL=image,
        unique_native_fraction=fraction,human_images=len(human),native_valid_images=len(image_rows),
        qualified=qualified,confidence_candidate='logit((winnerHz-runnerupHz)/sum_allK_Hz)',
        score_is_not_a_posterior_probability=True,diagnostic_OLS_rank_projections=4,population_significance_test=False)


def run(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Do not repeat an unchanged scientific diagnostic')
    reg=read(registration)
    for key in ('feature_ledger','feature_review','confidence_registration','confidence_TRAIN_review','confidence_fit_plan','prior_ledger','feature_registration','K4_quartergain_bank'):require(reg[key])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered diagnostic interpretation changed')
    proof=read(reg['feature_review']['path']);ledger=read(reg['feature_ledger']['path'])
    if proof['status']!='verified' or proof['cache_ledger']!=reg['feature_ledger'] or ledger['status']!='complete':raise ValueError('Independently verified full feature cache required')
    conf=read(reg['confidence_registration']['path']);cp=read(reg['confidence_TRAIN_review']['path']);fits=Path(reg['confidence_fit_plan']['path']).parent
    if cp['status']!='verified' or cp['held_evaluation_performed'] or not cp['all40context_arm_views_verified']:raise ValueError('Current confidence TRAIN selection must already be locked')
    locked={(r['task'],r['context'],r['arm']):r['selected'] for r in cp['selection']};records=[]
    feature_reg=read(reg['feature_registration']['path']);cpu4={};quarter4={}
    for spec in reg['K4_cpu_fits']:
        require(spec);f=read(spec['path'])
        for c in f['contexts']:
            if c['status']!='converged':raise ValueError('Only independently reviewed valid old CPU heads')
            require(c['evidence']);require(c['model']);cpu4[c['name']]=dict(c,temperature=c.get('final_temperature',f.get('shared_neural_temperature')))
    qb=read(reg['K4_quartergain_bank']['path'])
    if qb['status']!='verified' or qb['native_data_paths']!=7200:raise ValueError('Preserved verified quartergain bank required')
    for c in qb['candidates']:
        spec=dict(path=c['endpoint_path'],sha256=c['endpoint_sha256']);require(spec);quarter4[c['context']]=read_native(c['endpoint_path'])
    for task in ('3class','4class'):
        protocol,human,views=load_task(conf,task);k=int(task[0]);spec=next(a['manifest'] for a in ledger['attempts'] if a['task']==task);require(spec);fm=read(spec['path']);require(fm['features'])
        require(feature_reg['origin_jobs'][task]);origin=read(feature_reg['origin_jobs'][task]['path'])['jobs'][0]
        cap=(HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule)(Path(origin['evidence_origin_manifest']).parent,origin['evidence_origin_manifest_sha256'],task,origin['expected_checkpoint_sha256'][task])
        with Path(fm['features']['path']).open(encoding='utf-8') as f:features={v['physical_id']:v for line in f for v in [json.loads(line)]}
        for grouping in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][grouping]:
            name=f"{grouping}_{fold['fold']}";train=training_rows(human,fold,grouping);target=make_target(train,k,norms=fold['norms'])
            for arm in ('reference','pipeline'):
                v=views[name,arm];nf=native_rows(v['native'],fold,grouping);neural=make_native(nf,k)
                if target.groups!=neural.groups:raise ValueError('OwnTRAIN condition coverage differs')
                if target.groups!=[(noise,label) for noise in sorted({g[0] for g in target.groups}) for label in range(k)]:raise ValueError('Complete sorted class/noise geometry required')
                old=score(target,neural,v['old_calibration']);prefix=[]
                for i,bins in enumerate((5,10,15,20,25,30)):
                    prefix.append(dict(bins=bins,static_argmax_diagnostic=metrics(target.matrix,evidence_matrix(nf,features,k,target.groups,i,True)),
                        relative_signal_fraction_diagnostic=metrics(target.matrix,evidence_matrix(nf,features,k,target.groups,i,False))))
                changed=0;early_match=0;full_match=0;consumed=[];eligible_paths=0
                for r in nf:
                    f=features[physical_id(r)]
                    if r['choice']<0:continue
                    early=np.array(f['exposure_before_decision_Hz_seconds']);full=np.array(f['exposure_prefix_Hz_seconds'][-1])
                    def winner(x):
                        ids=np.flatnonzero(x==x.max());return int(ids[0]) if x.sum()>0 and len(ids)==1 else None
                    before,after=winner(early),winner(full)
                    changed+=before!=after;early_match+=before==r['choice'];full_match+=after==r['choice'];eligible_paths+=1
                    if full.sum()>0:consumed.append(float(early.sum()/full.sum()))
                native_metrics=metrics(target.matrix,neural.matrix)
                full=prefix[-1]['relative_signal_fraction_diagnostic'];both_better=all(full[m]<native_metrics[m] for m in ('choice_jsd','accuracy_mae'))
                # Inspect the exact trained pre-compression head, not a new inverse or refit.
                raw_e=np.array([cap.evidence(r['setting']['evidence_case'],r) for r in nf]);lengths=np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.
                raw_strength=np.einsum('ntk,t->nk',raw_e,lengths);raw_vector=np.zeros((len(nf),k+2));positive=raw_strength.sum(1)>0
                raw_vector[positive,:k]=raw_strength[positive]/raw_strength[positive].sum(1,keepdims=True);raw_vector[~positive,k+1]=1.
                raw_metric=metrics(target.matrix,pooled_vectors(nf,raw_vector,target.groups));proxy=None
                if task=='4class':
                    temperature=cpu4[name]['temperature']['temperature'];p=link_probabilities(raw_e,lengths,temperature,diagnostic=True)
                    if arm=='pipeline':
                        with np.load(cpu4[name]['evidence']['path'],allow_pickle=False) as z:saved=z['diagnostic_probabilities']
                        np.testing.assert_allclose(p,saved[[r['index'] for r in nf]],rtol=0,atol=1e-10)
                    proxy=dict(temperature=temperature,predicted_human_metrics=metrics(target.matrix,pooled_vectors(nf,p,target.groups)),
                        predicted_native_matrix_JSD=metrics(neural.matrix,pooled_vectors(nf,p,target.groups))['choice_jsd'],
                        no_new_surrogate_fit=True)
                    if arm=='pipeline':proxy['existing_gain_counterexample']=gain_invariance_probe(nf,native_rows(quarter4[name],fold,grouping),p,link_probabilities(.25*raw_e,lengths,temperature,diagnostic=True),k)
                records.append(dict(task=task,context=name,grouping=grouping,arm=arm,TRAIN_signature=fold['train_signature'],human_TRAIN_rows=len(train),native_paths=len(nf),
                    native=native_metrics,diagnostic_prefixes=prefix,full_fraction_diagnostic_better_both_JSD_accuracy=both_better,
                    raw_trained_head_fraction_diagnostic=raw_metric,old_fitted_native_surrogate=proxy,
                    future_class_argmax_change_fraction=changed/eligible_paths if eligible_paths else None,
                    native_choice_matches_consumed_argmax=early_match/eligible_paths if eligible_paths else None,
                    native_choice_matches_full_argmax=full_match/eligible_paths if eligible_paths else None,
                    mean_input_after_decision=1-float(np.mean(consumed)) if consumed else None,
                    reliability=reliability(train,nf,features,target,k),current_confidence_family=locked[task,name,arm],
                    static_probabilities_never_used_as_native_input=True,held_human_outcomes_used=False))
    summary={}
    for task in ('3class','4class'):
        source=[r for r in records if r['task']==task and r['grouping']=='source' and r['arm']=='pipeline']
        nr=sum(r['reliability']['qualified'] for r in source);ne=sum(r['full_fraction_diagnostic_better_both_JSD_accuracy'] for r in source)
        summary[task]=dict(source_contexts=5,reliability_source_contexts_qualified=nr,one_reliability_control_eligible=nr>=3,
            full_relative_evidence_better_both_native_metrics_contexts=ne,evidence_transfer_mismatch_supported=ne>=3,
            median_future_argmax_change_fraction=float(np.median([r['future_class_argmax_change_fraction'] for r in source])),
            median_native_consumed_input_argmax_match=float(np.median([r['native_choice_matches_consumed_argmax'] for r in source])),
            median_native_full_input_argmax_match=float(np.median([r['native_choice_matches_full_argmax'] for r in source])),
            interpretation='TRAINdiagnosticsoftenedfractionsareNOTactualchoiceprobabilities,atemporalcausalmechanismprooforanacceptedhumanfit. No hiddenfutureevidenceisallowedintoareadout.')
    result=dict(schema='current_choice_and_reliability_ownTRAIN_diagnostic_v1',status='complete_TRAIN_diagnostic_only',registration=binding(registration),summary=summary,records=records,
        original_human_rows=25200,all_original_context_arm_views=40,new_predictive_model_fits=0,diagnostic_OLS_rank_projections=160,
        new_native_paths=0,held_human_outcomes_used=False,confidence_or_Wang_parameters_selected=False,
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],summary=r['summary'])))
