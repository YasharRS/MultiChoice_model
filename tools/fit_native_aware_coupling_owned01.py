"""One K4/source_0 limited head proposal; no neural run or held human score."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys, time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_aware_coupling import ALPHAS,fit,prediction,mixing,objective,input_rates
from behavioral.research.native_physical_critic import weights
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Frozen coupling input changed')
    return read(s['path'])


def load(reg):
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered coupling proposal source changed: '+n)
    proof=bound(reg['native_helper_review']);saved=bound(proof['tasks']['4class']['producer_result'])
    if proof['status']!='verified' or proof['tasks']['4class']['status']!='qualified_physical_native_emulator':
        raise ValueError('Independently verified W0 native helper required')
    helper=saved['fits'][saved['final_models']['physical']['fit_id']]
    plan=bound(reg['feature_plan']);features=plan['features'];ctx=next(c for c in plan['contexts'] if c['name']=='source_0')
    if ctx['targets']!=reg['ownTRAIN_targets'] or plan['task']!='4class':raise ValueError('Wrong human supervision scope')
    for name in ('phi','prior','fixed_basis_manifest','fixed_visual_mapping'):
        if bind(features[name]['path'])!=features[name]:raise ValueError('Frozen feature/head identity changed')
    phi=np.load(features['phi']['path'],mmap_mode='r',allow_pickle=False)
    prior=np.load(features['prior']['path'],allow_pickle=False)
    prepared=bound(reg['native_inputs_manifest']);native=prepared['tasks']['4class']['inputs']
    if bind(native['path'])!=native:raise ValueError('Original native training support changed')
    with np.load(native['path'],allow_pickle=False) as z:
        mask=z['point_ids']=='reference';reference_ids=z['sample_indices'][mask].copy();base_rates=z['rates'][mask].copy()
    if bind(ctx['targets']['path'])!=ctx['targets']:raise ValueError('OwnTRAIN teacher changed')
    with np.load(ctx['targets']['path'],allow_pickle=False) as z:counts={n:z[n].copy() for n in z.files}
    ids=np.flatnonzero(counts['full'].sum(1)>0)
    if (len(ids)!=560 or len(set(reference_ids))!=170 or not set(reference_ids).issubset(set(ids))):
        raise ValueError('All original source0 ownTRAIN images and native pilot intersection required')
    reference_pre=np.asarray(phi[reference_ids])@prior
    pre=np.asarray(phi[ids])@prior
    setting=reg['fixed_native_input'];gain,scale,c=setting['gain'],features['baseline_scale95'],setting['contrast']
    input_rates(pre,np.zeros(12),gain,scale,c)  # unchanged physical-domain guard
    # Inherit the already sealed phi->reference evidence precision contract.
    # Cached native reference replay still uses its exact original arrays.
    np.testing.assert_allclose(np.maximum(reference_pre,0.),base_rates*scale/(40*gain),rtol=1e-10,atol=1e-10)
    return helper,plan,features,ctx,phi,prior,ids,pre,counts


def fit_proposal(registration,output):
    tick,cpu=time.monotonic(),time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every coupling attempt; no duplicate fit')
    reg=read(registration);helper,plan,f,ctx,phi,prior,ids,pre,counts=load(reg)
    output.mkdir(parents=True);(output/'fits').mkdir()
    setting=reg['fixed_native_input'];gain,scale,c=setting['gain'],f['baseline_scale95'],setting['contrast'];intrinsic=(0.,0.)
    samples=f['samples'];sources=np.array([s['source_id'] for s in samples]);labels=np.array([s['label'] for s in samples]);points=np.full(len(samples),'proposal')
    eligible=[];fits=[];inner=[]
    def dataset(raw):
        positive=raw[ids].sum(1)>0;which=np.flatnonzero(positive);ii=ids[positive]
        q=raw[ii]/raw[ii].sum(1,keepdims=True)
        w=weights(sources,labels,points,ii)
        if set(labels[ii])!=set(range(4)):raise ValueError('Every source partition must represent every class')
        return which,q,w
    def unpenalized(theta,x,q,w):
        p=prediction(theta,x,helper,intrinsic,gain,scale,c)
        return -float(np.sum(w[:,None]*q*np.log(p[:,:4])))
    def progress(**extra):
        write_json(output/'progress.json',dict(task='4class',context='source_0',phase='native_aware_coupling_proposal',
            pid=os.getpid(),elapsed_seconds=time.monotonic()-tick,human_fit_accepted=False,**extra))
    def attempt(alpha,raw,name):
        which,q,w=dataset(raw);number=len(fits);progress(alpha=alpha,attempt=number,scope=name)
        write_json(output/'fits'/f'{number:02d}_started.json',dict(alpha=alpha,scope=name,image_indices=ids[which].tolist()))
        def callback(x):write_json(output/'fits'/f'{number:02d}_inflight.json',dict(x,alpha=alpha,scope=name))
        result=fit(pre[which],q,w,helper,intrinsic,gain,scale,c,alpha,seconds=120.,progress=callback)
        result.update(id=number,scope=name,image_indices=ids[which].tolist())
        fits.append(result);write_json(output/'fits'/f'{number:02d}.json',result)
        return result
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for fold in range(3):
            tr,q,w=dataset(counts['inner_train'][fold]);va,vq,vw=dataset(counts['inner_valid'][fold])
            if set(tr)&set(va) or set(tr)|set(va)!=set(range(len(ids))):raise ValueError('Original grouped source split changed')
            if set(sources[ids[tr]])&set(sources[ids[va]]):raise ValueError('Noise variants of a source crossed the inner split')
            baseline=unpenalized(np.zeros(12),pre[va],vq,vw)
            for alpha in ALPHAS:
                result=attempt(alpha,counts['inner_train'][fold],f'inner_{fold}')
                score=unpenalized(np.array(result['theta']),pre[va],vq,vw) if result['status']=='converged' else None
                inner.append(dict(fold=fold,alpha=alpha,fit_id=result['id'],validation_indices=ids[va].tolist(),
                                  baseline_NLL=baseline,proposal_NLL=score))
                write_json(output/'partial.json',dict(fits=fits,inner=inner,human_fit_accepted=False))
        for alpha in ALPHAS:
            cells=[x for x in inner if x['alpha']==alpha]
            if len(cells)==3 and all(x['proposal_NLL'] is not None for x in cells):
                eligible.append(dict(alpha=alpha,mean_NLL=float(np.mean([x['proposal_NLL'] for x in cells])),
                                     baseline_mean_NLL=float(np.mean([x['baseline_NLL'] for x in cells])),
                                     improving_folds=sum(x['proposal_NLL']<x['baseline_NLL'] for x in cells)))
        final=None;qualified=False;selected=None;proposal=None
        if eligible:
            best=min(x['mean_NLL'] for x in eligible)
            selected=max((x for x in eligible if x['mean_NLL']<=best+1e-12),key=lambda x:x['alpha'])
            relative=(selected['baseline_mean_NLL']-selected['mean_NLL'])/selected['baseline_mean_NLL']
            qualified=bool(relative>=reg['minimum_inner_relative_NLL_gain'] and selected['improving_folds']>=2)
            if qualified:
                final=attempt(selected['alpha'],counts['full'],'full_ownTRAIN_pilot')
                qualified=final['status']=='converged'
                if qualified:
                    theta=np.asarray(final['theta']);head=prior@mixing(theta,4);e=np.maximum(np.asarray(phi)@head,0.)
                    np.testing.assert_allclose(e[ids],np.maximum(pre@mixing(theta,4),0.),rtol=0,atol=1e-12)
                    if not np.isfinite(e).all() or e.max()*40*gain/scale*.0001>1:raise ValueError('Exported head exceeds native domain')
                    np.save(output/'head.npy',head,allow_pickle=False);np.save(output/'mixing.npy',mixing(theta,4),allow_pickle=False)
                    np.savez_compressed(output/'evidence.npz',evidence=e,labels=labels,noise=np.array([s['noise_level'] for s in samples]),source_ids=sources)
                    proposal=dict(head=bind(output/'head.npy'),mixing=bind(output/'mixing.npy'),evidence=bind(output/'evidence.npz'),
                       base_head=f['prior'],basis=f['fixed_visual_mapping'],static_clean_visual_TRAIN_q95=scale,requires_actual_Wang_validation=True)
        result=dict(schema='native_aware_K4_small_coupling_proposal_v29',status='proposal_ready_independent_review_pending' if qualified else 'negative_proposal_attempt_preserved',
            registered_at=datetime.now(timezone.utc).isoformat(),registration=bind(registration),task='4class',context='source_0',
            image_indices=ids.tolist(),fits=fits,inner=inner,eligible=eligible,selected=selected,final=final,proposal=proposal,
            producer_qualified=qualified,helper_target='actualnativeonly',connector_target='ownTRAINhumanfractionalchoices',
            surrogate_loss_is_actual_Wang_J=False,held_human_outcomes_used=False,SNN_training=False,Wang_parameters_changed=False,
            CPU_training_scope='all560originalsource0ownTRAINimages',native_confirmation_scope='same170imagepairedR3pilot',baseline_numerical_replay_not_bit_identity=True,new_native_paths=0,new_observer_fits=0,new_human_target_connector_fits=len(fits),human_fit_accepted=False,goal_complete=False,
            process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
        write_json(output/'result.json',result);progress(status=result['status'],attempts=len(fits))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=fit_proposal(a.registration,a.output)
    print(json.dumps(dict(status=result['status'],new_connector_fits=result['new_human_target_connector_fits'],human_fit_accepted=False)))
