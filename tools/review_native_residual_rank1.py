"""Independent TRAIN reconstruction and augmented-QR/SVD rank1 audit.

Does not call the producer solver, residual target, head transport, selection
or rate functions. No outer-held score or neural simulation occurs here.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_observation import normalized_rows,endpoint_valid
from behavioral.research.pooled_protocol import read_rows,training_signature
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(ref):
    if bind(ref['path'])!=ref:raise ValueError('Immutable bytes changed')
    return read(ref['path'])


def need(value,message):
    if not value:raise ValueError(message)


def close(left,right,message,tolerance=1e-10):
    need(np.allclose(left,right,rtol=tolerance,atol=tolerance,equal_nan=False),message)


def observed_counts(rows,samples,k):
    # Recount actual rows. Missing/invalid choices are excluded, not imputed.
    valid=[r for r in normalized_rows(rows,k) if endpoint_valid(r,'choice')]
    need(bool(valid),'No observed training choices')
    weights=balanced_weights(valid,True);lookup={(r['source_id'],r['noise_level']):i for i,r in enumerate(samples)}
    result=np.zeros((len(samples),k))
    for r,w in zip(valid,weights):
        i=lookup[r['source_id'],float(r['noise_level'])]
        need(samples[i]['label']==r['true_label_vision'],'Human class order differs')
        result[i,int(r['choice_vision'])]+=float(w)
    close(result.sum(),1.,'Observed count mass changed',1e-12)
    return result


def regression_data(counts,p):
    mass=counts.sum(axis=1);use=mass>0;target=np.zeros_like(counts)
    need(use.any(),'Missing observed TRAIN mass')
    k=counts.shape[1];center=np.eye(k)-np.ones((k,k))/k
    target[use]=(counts[use]/mass[use,None]-p[use,:k])@center
    return target,mass/mass.sum()


def check_direction(z,y,a,alpha,d,record):
    need(d.shape==(z.shape[1],y.shape[1]) and np.isfinite(d).all(),'Malformed direction')
    # Independent augmented least squares, followed by Eckart-Young rank1 SVD.
    x=np.vstack((np.sqrt(a[:,None])*z,np.sqrt(alpha)*np.eye(z.shape[1])))
    target=np.vstack((np.sqrt(a[:,None])*y,np.zeros_like(d)))
    q,r=np.linalg.qr(x,mode='reduced');b=q.T@target
    _,singular,_=np.linalg.svd(b,full_matrices=False)
    expected=float(np.sum(target**2)-singular[0]**2)
    loss=float(np.sum(a[:,None]*(z@d-y)**2)+alpha*np.sum(d**2))
    full=np.linalg.solve(r,b);m=x.T@x;t=x.T@target
    normal=float(np.linalg.norm(m@full-t)/max(np.linalg.norm(t),1e-15))
    rank=int(np.linalg.matrix_rank(d,tol=1e-10))
    need(rank<=1 and normal<=1e-8,'Rank or independent normal-equation guard failed')
    close(loss,expected,'Rank1 direction is not globally optimal')
    close(d.sum(axis=1),0.,'Class-relative direction changed common component')
    need(record['status']=='algebraically_valid' and record['alpha']==alpha,'Producer accepted invalid solution')
    close(record['objective'],loss,'Recorded objective differs')
    close(record['zero_correction_objective'],np.sum(a[:,None]*y**2),'Recorded zero-correction objective differs')
    close(record['rank1_optimal_objective'],expected,'Recorded optimal objective differs')
    need(record['full_normal_relative_residual']<=1e-8,'Recorded normal equation failed')
    return dict(objective=loss,QR_SVD_global_minimum=expected,independent_normal_relative_residual=normal,rank=rank)


def checked_transport(prior,d,scale,record):
    norm=float(np.linalg.norm(prior));step=float(np.linalg.norm(scale*d)/norm)
    close(record['pre_norm_relative_update'],step,'Update domain changed')
    raw=prior+scale*d;rawnorm=float(np.linalg.norm(raw))
    valid=bool(step<=.25 and np.isfinite(rawnorm) and rawnorm>0.)
    need((record['status']=='within_registered_update_domain')==valid,'Domain acceptance changed')
    if not valid:return None
    w=norm*raw/rawnorm
    close(record['reference_head_norm'],norm,'Original head norm differs')
    close(record['final_head_norm'],np.linalg.norm(w),'Global norm transport differs')
    close(record['final_relative_squared_step'],np.sum((w-prior)**2)/norm**2,'Complexity penalty differs')
    need(record['reference_q95']==scale and not record['reference_q95_recomputed'],'Reference scale silently refit')
    return w


def checked_domain(phi,w,scale,gain,record):
    if w is None:
        need(record is None,'Invalid transport acquired a valid rate domain');return False
    maximum=float(np.max(np.maximum(np.matmul(phi,w),0.))*40.*gain/scale)
    close(record['maximum_Hz'],maximum,'Native Hz domain differs',1e-9)
    close(record['maximum_Poisson_step_probability'],maximum*.0001,'Poisson probability domain differs')
    valid=bool(np.isfinite(maximum) and 0.<=maximum*.0001<=1.)
    need(record['valid']==valid and not record['clipping'],'Native rate invalid or clipped')
    return valid


def review(fits,output):
    cpu,tick=time.process_time(),time.monotonic();fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent review attempt')
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);manifest=bound(ledger['inputs'])
    need(ledger['status']=='terminal','Fitter still active or unresolved')
    for name,digest in reg['source_sha256'].items():need(sha(ROOT/name)==digest,'Prospective source changed')
    protocol=bound(reg['protocol']);goal=bound(reg['goal'])
    need(sha(protocol['dataset']['trials_path'])==protocol['dataset']['trials_sha256'],'Original human table changed')
    humans=read_rows(protocol['dataset']['trials_path']);need(len(humans)==25200,'Original observations not preserved')
    tasks={};checked=0;records=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];k=int(task[0]);source=bound(manifest['tasks'][task]);result=bound(attempt['result'])
        need(attempt['returncode']==0 and result['status']=='TRAIN_attempts_terminal' and len(result['contexts'])==5,'Incomplete task')
        samples=source['features']['samples'];ids=source['image_indices'];f=source['features']
        for key in ('phi','clean_phi','prior'):need(bind(f[key]['path'])==f[key],'Frozen feature bytes changed')
        phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);clean=np.load(f['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
        prior=np.load(f['prior']['path'],allow_pickle=False);scale=goal['tasks'][task]['visual_connector']['positive_scale95']
        need(scale==f['baseline_scale95']==source['feature_proof']['unchanged_reference_q95'],'Fixed scale differs')
        cap=FrozenCaseEvidenceCapsule(Path(f['fixed_basis_manifest']['path']).parent,f['fixed_basis_manifest']['sha256'],task,goal['tasks'][task]['identity']['checkpoint_sha256'])
        # Frozen feature preparation already used this exact1e-10 arithmetic
        # guard. Cached input hashes/old anchor remain bit-exact separately.
        restored=np.maximum(phi@prior,0.);cached=cap.arrays['causal-kernel']['test_noisy']
        np.testing.assert_allclose(restored,cached,rtol=1e-10,atol=1e-10)
        replay=source['feature_proof']['current_reference_evidence_replay']
        close(replay['maximum_absolute_error'],np.max(np.abs(restored-cached)),'Replay arithmetic changed',1e-15)
        need(replay['rtol']==replay['atol']==1e-10 and replay['cached_reference_bytes_unchanged'],'Original replay standard/input changed')
        positive=np.maximum(clean@prior,0.);positive=positive[positive>0]
        close(float(np.quantile(positive,.95)),scale,'Original all-positive-bin clean TRAIN q95 differs')
        lengths=np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.
        need(bind(source['Z']['path'])==source['Z'],'Z bytes changed');z=np.load(source['Z']['path'],allow_pickle=False)
        close(z,np.sum(phi[ids]*lengths[None,:,None],axis=1)/lengths.sum(),'Temporal feature average differs',1e-12)
        counts=np.zeros((len(samples),k+2),int);seen=set()
        need(bind(source['reference_endpoint']['path'])==source['reference_endpoint'],'Actual reference path bytes changed')
        for r in read_native(source['reference_endpoint']['path']):
            i,rep=r['index'],r['repeat']
            if i not in ids or rep not in (0,1,2):continue
            need((i,rep) not in seen and r['setting']==source['reference_candidate'] and r['native_seed']==2026110201,'Reference repetition/model differs');seen.add((i,rep))
            need(all(r[n]==samples[i][n] for n in ('source_id','noise_level','label')),'Reference source/noise alignment differs')
            need(int(r['choice']>=0)+int(r['tie'])+int(r['timeout'])==1,'Nondisjoint native reference outcomes')
            counts[i,r['choice'] if r['choice']>=0 else k if r['tie'] else k+1]+=1
        need(seen=={(i,r) for i in ids for r in (0,1,2)},'Reference R3 support incomplete')
        p=counts[ids]/3.
        need(bind(source['reference_probabilities']['path'])==source['reference_probabilities'],'Reference probability bytes changed')
        need(np.array_equal(p,np.load(source['reference_probabilities']['path'],allow_pickle=False)),'Reference probability recount differs')
        all_task=[r for r in humans if r['task']==task];pilot_sources={samples[i]['source_id'] for i in ids};qualified=0
        need(len(all_task)==3600*k and len({r['subject_id'] for r in all_task})==20,'Cohort changed')
        for spec,entry in zip(source['contexts'],result['contexts']):
            name=spec['name'];need(entry['name']==name,'Context reordered')
            fold=next(v for v in protocol['tasks'][task]['folds']['source'] if 'source_'+str(v['fold'])==name)
            full=[r for r in all_task if r['source_id'] in set(fold['train_ids'])]
            need(training_signature(full)==fold['train_signature']==spec['TRAIN_proof']['original_ownTRAIN_signature'],'Original ownTRAIN changed')
            rows=[r for r in full if r['source_id'] in pilot_sources]
            need(training_signature(rows)==spec['TRAIN_proof']['pilot_TRAIN_signature'],'Pilot ownTRAIN changed')
            labels={r['source_id']:r['true_label_vision'] for r in rows};assignment={}
            rank=lambda s:hashlib.sha256(('human-spike-bridge|seed0|source|'+s).encode()).hexdigest()
            for c in range(k):
                ordered=sorted((s for s,label in labels.items() if label==c),key=rank)
                assignment.update({s:i%3 for i,s in enumerate(ordered)})
            need(assignment==spec['inner_source_assignment'],'Outcome-independent source split changed')
            need(bind(spec['targets']['path'])==spec['targets'],'OwnTRAIN target bytes changed')
            with np.load(spec['targets']['path'],allow_pickle=False) as a:arrays={key:a[key].copy() for key in a.files}
            np.testing.assert_array_equal(arrays['full'],observed_counts(rows,samples,k)[ids])
            for inner in range(3):
                train=[r for r in rows if assignment[r['source_id']]!=inner];valid=[r for r in rows if assignment[r['source_id']]==inner]
                need(not ({r['source_id'] for r in train}&{r['source_id'] for r in valid}),'Inner source leakage')
                need(training_signature(train)==spec['inner_partitions'][inner]['train_signature'] and training_signature(valid)==spec['inner_partitions'][inner]['validation_signature'],'Inner TRAIN signatures differ')
                np.testing.assert_array_equal(arrays['inner_train'][inner],observed_counts(train,samples,k)[ids])
                np.testing.assert_array_equal(arrays['inner_valid'][inner],observed_counts(valid,samples,k)[ids])
            model=bound(entry['TRAIN_result']);need(model['TRAIN_proof']==spec['TRAIN_proof'],'Context proof replaced')
            need(len(model['inner_fits'])==9 and {(v['inner_fold'],v['alpha']) for v in model['inner_fits']}=={(i,a) for i in range(3) for a in (.01,.1,1.)},'Incomplete inner search')
            values={a:[] for a in (.01,.1,1.)};baselines=[]
            for inner in range(3):
                y,a=regression_data(arrays['inner_train'][inner],p);vy,va=regression_data(arrays['inner_valid'][inner],p)
                baseline=float(np.sum(va[:,None]*vy**2));baselines.append(baseline)
                for alpha in (.01,.1,1.):
                    rec=next(r for r in model['inner_fits'] if (r['inner_fold'],r['alpha'])==(inner,alpha))
                    need(bind(rec['weights']['path'])==rec['weights'],'Saved inner direction changed')
                    with np.load(rec['weights']['path'],allow_pickle=False) as weights:d=weights['direction']
                    proof=check_direction(z,y,a,alpha,d,rec['algebra']);checked+=1
                    w=checked_transport(prior,d,scale,rec['transport'])
                    eligible=checked_domain(phi[np.asarray(ids)[a>0]],w,scale,source['reference_candidate']['gain'],rec['native_domain'])
                    need(rec['eligible']==eligible,'Inner eligibility changed')
                    mse=float(np.sum(va[:,None]*(z@d-vy)**2)) if eligible else None
                    if mse is None:need(rec['inner_held_residual_MSE'] is None,'Invalid cell scored')
                    else:close(mse,rec['inner_held_residual_MSE'],'Inner residual score differs')
                    close(baseline,rec['zero_correction_MSE'],'Zero-correction validation differs')
                    values[alpha].append(mse)
            means={a:float(np.mean(v)) for a,v in values.items() if len(v)==3 and all(x is not None and np.isfinite(x) for x in v)}
            selected=max(a for a,v in means.items() if v<=min(means.values())+1e-12) if means else None
            need(model['selected_alpha']==selected,'Inner selection or tie policy changed')
            close(model['zero_correction_inner_MSE'],np.mean(baselines),'Inner zero mean differs')
            need(set(model['inner_scores'])=={str(a) for a in means},'Eligible alpha scope differs')
            for alpha,value in means.items():close(model['inner_scores'][str(alpha)],value,'Inner mean differs')
            accepted=False
            if selected is not None:
                rec=model['final'];y,a=regression_data(arrays['full'],p)
                need(bind(rec['direction']['path'])==rec['direction'],'Final direction changed')
                with np.load(rec['direction']['path'],allow_pickle=False) as w:d=w['direction']
                check_direction(z,y,a,selected,d,rec['algebra']);checked+=1
                w=checked_transport(prior,d,scale,rec['transport'])
                domain=checked_domain(phi[np.asarray(ids)[a>0]],w,scale,source['reference_candidate']['gain'],rec['native_domain'])
                clean_domain=checked_domain(clean,w,scale,source['reference_candidate']['gain'],rec['clean_visual_TRAIN_domain'])
                accepted=bool(w is not None and domain and clean_domain and means[selected]<float(np.mean(baselines))-1e-12)
                if w is not None:
                    need(bind(rec['head']['path'])==rec['head'],'Final head changed')
                    close(np.load(rec['head']['path'],allow_pickle=False),w,'Global head transport differs',1e-12)
                    need(not np.maximum(np.zeros((1,30,len(prior)))@w,0.).any(),'Zero evidence creates activity')
                    original=np.maximum(phi[ids[:2]]@w,0.);changed=phi[ids[:2]].copy();changed[:,10:]+=1.
                    need(np.array_equal(original[:,:10],np.maximum(changed@w,0.)[:,:10]),'Future features affect past evidence')
                else:need(rec['head'] is None,'Invalid head serialized as fitted')
            else:need(model['final'] is None,'Ineligible alpha acquired final model')
            need(model['qualified']==accepted==entry['qualified'],'Proxy qualification changed')
            qualified+=int(accepted);records.append(dict(task=task,context=name,selected_alpha=selected,
                proxy_qualified=accepted,inner_residual_MSE=means.get(selected),zero_correction_MSE=float(np.mean(baselines)),
                TRAIN_result=entry['TRAIN_result']))
        need(result['qualified_source_contexts']==qualified and result['native_promotion_proxy_gate']==(qualified>=3),'Task proxy gate differs')
        tasks[task]=dict(qualified_source_contexts=qualified,native_promotion_proxy_gate=qualified>=3,
            actual_fit_process_seconds=result['actual_process_seconds'])
    value=dict(schema='independent_rank1_native_residual_TRAIN_review_v29',status='verified',
        recorded_at=datetime.now(timezone.utc).isoformat(),ledger=bind(fits/'outer_ledger.json'),inputs=ledger['inputs'],
        registration=ledger['registration'],records=records,tasks=tasks,algebraic_fits_checked=checked,
        independent_method='Augmented QR + SVD global rank1 optimum; direct observed-count/native-frequency recount; independent domain/selection/transport',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        outer_held_scoring=False,new_native_paths=0,Wang_simulated=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    value=review(a.fits,a.output);print(json.dumps({k:value[k] for k in ('schema','status','tasks','algebraic_fits_checked','actual_process_seconds')}))
