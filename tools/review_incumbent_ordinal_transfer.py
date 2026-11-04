"""Independent protected-K4/source0 ordinal TRAIN replay; never read held humans."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logit
from scipy.optimize import nnls
from scipy.optimize._numdiff import approx_derivative
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.case_locked_readout import require_row_policy
from tools.review_population_gain import original_rows
from tools.review_mean_confidence_transfer import valid_C,independent_scales,weights
from tools.review_ordinal_confidence import hist,probabilities,raw_means
from tools.kaggle_parallel_vision import write_json

EXPECTED_TRAIN='be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76'
HEAD='03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Immutable TRAIN proof/input changed')
    return read(spec['path'])
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)


def stationarity(theta,gradient,bounds):
    """Independent active-inequality normal cone, with the original 1e-4 gap."""
    t=np.asarray(theta);normals=[]
    for i,(lo,hi) in enumerate(bounds):
        if t[i]-lo<=1e-6:normals.append(np.eye(len(t))[i])
        if hi-t[i]<=1e-6:normals.append(-np.eye(len(t))[i])
    for i in range(2,len(t)-1):
        if t[i+1]-t[i]-1e-4<=1e-6:
            normal=np.zeros(len(t));normal[i]=-1;normal[i+1]=1;normals.append(normal)
    if not normals:return float(np.max(abs(gradient)))
    a=np.asarray(normals).T;multipliers=nnls(a,gradient)[0]
    return float(np.max(abs(gradient-a@multipliers)))


def verify_model(model,humans,native,groups,levels):
    if (model['family']!='ordinal_logistic' or model['levels']!=levels
            or model['latent_intercept']!=0. or model['latent_noise_scale']!=1.
            or model['choice_or_neural_time_changed'] is not False):
        raise ValueError('Ordinal family, identifiable location/scale or frozen decision changed')
    close(model['confidence_boundaries'],np.linspace(0,100,levels+1))
    human=valid_C(humans);target,reps=hist(human,groups,levels)
    close(model['representatives'],reps)
    values=np.array([r['confidence_0_100'] for r in human]);edges=np.linspace(0,100,levels+1)[1:-1]
    bins=np.searchsorted(edges,values,side='right')
    if model['empty_TRAIN_bins_using_fixed_midpoints']!=[b for b in range(levels) if not np.any(bins==b)]:
        raise ValueError('Empty TRAIN-bin midpoint policy changed')
    scale=independent_scales(native)
    for name in ('mean','rms'):np.testing.assert_allclose(model['scales'][name],scale[name],rtol=0,atol=1e-12)
    def loss(theta):
        p=probabilities(native,groups,model,levels,theta)
        return -float(np.mean(np.sum(target*np.log(p+1e-12),axis=1)))+.005*float(np.sum(np.asarray(theta)[:2]**2))
    cuts=logit(np.clip(target.mean(0).cumsum()[:-1],.001,.999))
    cuts=np.maximum.accumulate(cuts+np.arange(levels-1)*.001)
    bounds=np.array([[0,5],[-5,0]]+[[-10,10]]*(levels-1));accepted=[];checks=[]
    if len(model['attempts'])!=3:raise ValueError('Exactly three fixed ordinal starts required')
    for number,(attempt,beta) in enumerate(zip(model['attempts'],([0.,0.],[1.,-1.],[.5,-.5]))):
        start=np.r_[beta,cuts];close(attempt['initial_theta'],start)
        initial=loss(start);close(initial,attempt['initial_loss'])
        if attempt['start']!=number:raise ValueError('Start identity/order changed')
        good=False;residual=None
        if attempt.get('theta') is not None:
            t=np.asarray(attempt['theta']);value=loss(t);gradient=approx_derivative(loss,t,method='3-point').ravel()
            residual=stationarity(t,gradient,bounds);close(value,attempt['loss'])
            good=bool(t.shape==(levels+1,) and attempt['solver_success'] and np.isfinite(t).all()
                and np.isfinite(value) and np.isfinite(gradient).all() and np.isfinite(residual)
                and value<=initial+1e-10 and np.all(t>=bounds[:,0]-1e-9)
                and np.all(t<=bounds[:,1]+1e-9) and np.min(np.diff(t[2:]))>=1e-4-1e-9
                and residual<=1e-4)
            if good:accepted.append(attempt)
        if good!=(attempt['status']=='converged'):raise ValueError('Independent finite-difference/KKT acceptance differs')
        checks.append(dict(start=number,status='verified_converged' if good else 'invalid_attempt_preserved',
            independently_replayed_initial_loss=initial,independent_KKT_inf=residual))
    if bool(accepted)!=(model['status']=='converged'):raise ValueError('Ordinal model validity differs')
    if not accepted:
        if model['theta'] is not None or model['selected_start'] is not None:raise ValueError('Invalid model exposes fitted weights')
        return dict(status='invalid_preserved',attempts=checks)
    best=min(accepted,key=lambda a:(a['loss'],a['start']))
    if best['start']!=model['selected_start']:raise ValueError('OwnTRAIN minimum/start tie selection differs')
    np.testing.assert_array_equal(best['theta'],model['theta'])
    predicted=probabilities(native,groups,model,levels)
    if not np.isfinite(predicted).all() or np.min(predicted)<0:raise ValueError('Invalid ordered probability mass')
    close(predicted.sum(1),np.ones(len(groups)))
    means=predicted@reps;observed=raw_means(human,groups)
    return dict(status='verified',levels=levels,selected_start=best['start'],attempts=checks,
        raw0_100_TRAIN_C_mean_MAE=float(np.mean(abs(means-observed))),
        predicted_probabilities=predicted.tolist(),predicted_raw_means=means.tolist(),
        observed_raw_means=observed.tolist(),TRAIN_only_diagnostic_not_held_score=True)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent ordinal TRAIN review')
    cpu,tick=time.process_time(),time.monotonic();ledger=read(fits/'TRAIN_ledger.json');reg=bound(ledger['registration'])
    if (ledger['status']!='TRAIN_fits_complete_awaiting_independent_review' or ledger['error'] is not None
            or reg['primary']!='ordinal3' or reg['secondary']!=['ordinal5'] or reg['levels']!=[3,5]
            or reg['original_TRAIN_signature']!=EXPECTED_TRAIN or reg['allow_held_scoring']
            or ledger['held_scoring_performed'] or ledger['original_held_outcomes_used']
            or ledger['new_CV_fits'] or ledger['new_numeric_fits'] or ledger['new_neural_paths']):
        raise ValueError('Exact completed TRAIN-only transfer required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered producer/dependency source changed: '+name)
    cached=bound(reg['selected_from_inner_cache']);prior_review=bound(reg['inner_TRAIN_review'])
    old=bound(reg['old_registration']);protocol=bound(reg['protocol']);bank=bound(reg['reference_native_bank'])
    if (prior_review['status']!='verified' or prior_review['producer']!=reg['selected_from_inner_cache']
            or prior_review['registration']!=reg['old_registration'] or prior_review['held_human_outcomes_read']
            or prior_review['selected_by_ownTRAIN']!='ordinal3' or cached['selected_by_ownTRAIN']!='ordinal3'
            or cached['original_TRAIN_signature']!=EXPECTED_TRAIN or len(cached['folds'])!=5
            or ledger['prior_costs']!=reg['prior_costs'] or ledger['prior_TRAIN_review_costs']!=reg['prior_TRAIN_review_costs']):
        raise ValueError('Cached independent selection or additive cost chain changed')
    for name,digest in old['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Sealed inner review source changed: '+name)
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Original humans changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    allowed=set(fold['train_ids']);humans=original_rows(protocol,'4class',allowed,fold)
    if (training_signature(humans)!=EXPECTED_TRAIN or len(humans)!=11200
            or len({r['subject_id'] for r in humans})!=20 or len(allowed)!=112):raise ValueError('Original TRAIN support changed')
    if bind(reg['endpoint']['path'])!=reg['endpoint']:raise ValueError('Native endpoint changed')
    entry=next(e for e in bank['jobs'] if e['task']=='4class')
    if (bank['status']!='verified' or entry['status']!='verified'
            or reg['endpoint']!=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])):
        raise ValueError('Wrong independently preserved protected native bank')
    manifest_path=ROOT/'dist/kaggle_parallel_vision'/bank['run_id']/'jobs_manifest.json'
    if sha(manifest_path)!=bank['jobs_manifest_sha256']:raise ValueError('Original native source ownership changed')
    manifest=read(manifest_path);expected={}
    for job in manifest['jobs']:
        if job['tasks']!=['4class']:continue
        for batch in job['native_plan']['batches']:
            for slot,item in enumerate(batch['items']):
                if item is None or item.get('split')!='test_noisy' or item.get('source_id') not in allowed:continue
                expected[job['kernel_slug'],batch['index'],slot]=(item,batch['setting'])
    native=[];physical=set();seen=set()
    with Path(reg['endpoint']['path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['source_id'] not in allowed:continue
            p=row['physical_native_path'];path=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            item,setting=expected[p['ref'],p['batch'],p['slot']]
            require_row_policy(row,old['native_policy'])
            if (row['task']!='4class' or row['split']!='test_noisy' or row['repeat'] not in range(10)
                    or (row['index'],row['repeat']) in seen or path in physical or p['version']!=1
                    or p['seed']!=2026110201 or row['native_seed']!=p['seed'] or row['slot']!=p['slot']
                    or row['batch']!=p['batch'] or row['setting']!=setting or setting['mapping_sha256']!=HEAD
                    or (setting['gain'],setting['contrast'],setting['window_ms'])!=(8.,1.,1000.)
                    or any(row[n]!=item[n] for n in ('index','repeat','source_id','label','noise_level'))):
                raise ValueError('Actual frozen native R10 path/slot/head/readout changed')
            seen.add((row['index'],row['repeat']));physical.add(path);native.append(row)
    images={r['index'] for r in native}
    if (len(native)!=5600 or len(images)!=560 or seen!={(i,r) for i in images for r in range(10)}
            or {r['source_id'] for r in native}!=allowed):raise ValueError('Full112TRAINsources/560images/actualR10 required')
    groups=sorted({(r['noise_level'],r['true_label_vision']) for r in humans})
    if (ledger['training_signature']!=EXPECTED_TRAIN or ledger['source_ids']!=sorted(allowed)
            or ledger['human_TRAIN_rows']!=11200 or ledger['native_paths']!=5600
            or ledger['native_images']!=560 or ledger['native_R']!=10 or ledger['human_subjects']!=20
            or ledger['groups']!=[list(g) for g in groups]):raise ValueError('Fitted TRAIN ledger support differs')
    labels={r['source_id']:r['label'] for r in native};split={}
    for label in range(4):
        sources=sorted((s for s,v in labels.items() if v==label),key=lambda s:hashlib.sha256(('incumbent-confidence-source0-seed0|'+s).encode()).hexdigest())
        if len(sources)!=28:raise ValueError('Original class-balanced sources changed')
        split.update({s:i%5 for i,s in enumerate(sources)})
    rank=('M0','M1','ordinal3','ordinal5','histogram');scores={name:0. for name in rank}
    for record in cached['folds']:
        inner=record['inner'];sf={s for s,v in split.items() if v!=inner};sv=set(split)-sf
        hf=[r for r in humans if r['source_id'] in sf];hv=[r for r in humans if r['source_id'] in sv]
        if (set(record['train_sources'])!=sf or set(record['validation_sources'])!=sv
                or training_signature(hf)!=record['TRAIN_signature'] or training_signature(hv)!=record['validation_signature']):
            raise ValueError('Original inner source partition/signature changed')
        close(record['validation_source_weight'],len(sv)/112)
        for name in rank:
            spec=record['models'][name]['model']
            if bind(spec['path'])!=spec or record['models'][name]['status']!='valid':raise ValueError('Cached valid model changed')
            scores[name]+=len(sv)/112*record['models'][name]['C_mean_MAE']
    for name in rank:
        close(scores[name],cached['summary'][name]['weighted_fold_C_mean_MAE'])
        close(scores[name],prior_review['summary'][name]['weighted_fold_C_mean_MAE'])
    winner=min((n for n in rank if scores[n]<=min(scores.values())+.001),key=rank.index)
    if winner!='ordinal3':raise ValueError('Original independently reviewed TRAIN-only winner differs')
    checked={}
    for levels in (3,5):
        name='ordinal'+str(levels);spec=ledger['models'][name]
        if spec['role']!=('primary' if levels==3 else 'prespecified_secondary'):raise ValueError('Secondary family replaced primary')
        model=bound(spec['model']);close(reg['bins'][str(levels)],np.linspace(0,100,levels+1)[1:-1])
        checked[name]=verify_model(model,humans,native,groups,levels)
        if checked[name]['status']!='verified':raise ValueError('No complete converged primary/secondary TRAIN model')
    noimage=bound(ledger['noimage_model'])
    if noimage['training_signature']!=EXPECTED_TRAIN:raise ValueError('Noise-only control TRAIN changed')
    crows=valid_C(humans);hw=weights(crows,True)
    for noise in sorted({r['noise_level'] for r in crows}):
        ids=[i for i,r in enumerate(crows) if r['noise_level']==noise]
        close(noimage['model'][str(noise)]['C'],np.average([crows[i]['confidence_0_100'] for i in ids],weights=hw[ids]))
    # Deliberately hash only: this historical file also contains old held metrics.
    if bind(reg['original_numeric_protected_observer']['path'])!=reg['original_numeric_protected_observer']:
        raise ValueError('Original numeric/time observer changed')
    if ledger['original_numeric_observer']!=reg['original_numeric_protected_observer'] or not ledger['choices_DT_RT_unchanged']:
        raise ValueError('Protected numeric/time observer identity changed')
    result=dict(schema='independent_protected_K4_source0_ordinal_fullTRAIN_verification_v32',status='verified',
        verified_at=datetime.now(timezone.utc).isoformat(),producer=bind(fits/'TRAIN_ledger.json'),registration=ledger['registration'],
        inner_selection=dict(winner=winner,weighted_raw0_100_C_MAE=scores,cache=reg['selected_from_inner_cache'],independent_prior_review=reg['inner_TRAIN_review'],new_CV_fits=0),
        original_TRAIN_signature=EXPECTED_TRAIN,human_TRAIN_rows=11200,human_subjects=20,TRAIN_sources=112,native_images=560,actual_native_paths=5600,native_R=10,
        source0_all_other_human_outcomes_filtered_before_parsing=True,models=checked,ordinal_attempts_independently_replayed=6,
        original_numeric_observer_hashed_only_not_parsed=reg['original_numeric_protected_observer'],
        choices_DT_RT_unchanged=True,original_held_outcomes_read=False,held_scoring_performed=False,
        prior_costs=ledger['prior_costs'],prior_TRAIN_review_costs=ledger['prior_TRAIN_review_costs'],
        new_producer_process_seconds=ledger['actual_process_seconds'],review_source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=review(args.fits,args.output)
    print(json.dumps(dict(status=result['status'],models={n:v['status'] for n,v in result['models'].items()})))
