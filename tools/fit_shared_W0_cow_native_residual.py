"""One shared Cow-versus-rest input-weight proposal from actual W0 residuals.

This local association proposes a new input head. It is not a native circuit
score, a fitted probabilistic decoder, or independent population validation.
"""
import argparse,collections,csv,hashlib,importlib.util,io,json,os,sys,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True

METHOD=dict(schema='W0_CowRest_actual_native_shared_residual_method_v1',
    class_order=['car','cow','cup','pear'],fixed_class_contrast=[-1.,3.,-1.,-1.],
    target='((available-person human choice fractions)-(three actual reference native choice fractions)) dot b / (b dot b)',
    native_reference='theta0 actual original paired R3; ties/timeouts have zero class-contrast contribution',
    all_images_including_zero_residuals=True,no_class_noise_or_image_target_mask=True,
    early_bins=6,feature_summary='mean first six original causal RFF bins',
    projection='Euclidean orthogonal complement of original output-head column span',
    ridge_lambda='trace(Xtrain.T@Xtrain)/256',intercept=False,
    gate='aggregate held-source MSE strictly below zero and ownTRAIN mean, and >=4/5 folds likewise; tolerance1e-12',
    minimum_qualified_folds=4,action_fraction=.05,head_Frobenius_fraction=.05,
    scale='one minimum scale satisfying early/full preactivation and head-norm bounds; no grid',
    full_cohort_fit_only_after_grouped_gate=True,
    frozen_SNN_RFF_q95_contrast_intrinsics_DT_mapping=True,
    no_probabilities_in_native_input=True,no_per_image_weights=True,
    no_native_improvement_claim=True)

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(value):
    assert pin(value['path'])['sha256']==value['sha256'],('Changed pin',value['path'])
    return read(value['path'])
def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def load_module(receipt,name):
    assert pin(receipt['path'])['sha256']==receipt['sha256']
    spec=importlib.util.spec_from_file_location(name,receipt['path']);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def build_residual(samples,target,native_rows,human_rows):
    import numpy as np
    n=len(samples);assert target['images']==n
    assert all(target['image_metadata'][str(i)]==[s['source_id'],s['noise_level'],s['label']] for i,s in enumerate(samples))
    human=np.zeros((n,4));native=np.zeros((n,4));counts=np.zeros(n,dtype=int)
    hpairs,trialids,npairs,people=set(),set(),set(),set();undefined=0
    for row in human_rows:
        i=int(row['vision_sample_index']);person=row['subject_id'];c=int(row['choice_vision'])
        assert row['task']=='4class' and row['valid_choice'].lower()==row['valid_DT'].lower()=='true'
        assert i in range(n) and c in range(4) and (i,person) not in hpairs and row['trial_id'] not in trialids
        assert [row['source_id'],float(row['noise_level']),int(row['true_label_vision'])]==target['image_metadata'][str(i)]
        hpairs.add((i,person));trialids.add(row['trial_id']);people.add(person);counts[i]+=1;human[i,c]+=1
    assert len(hpairs)==target['observations'] and (counts>0).all()
    for row in native_rows:
        i,rep,c=row['index'],row['repeat'],row['choice']
        assert i in range(n) and rep in (0,1,2) and (i,rep) not in npairs
        assert [row['source_id'],row['noise_level'],row['label']]==target['image_metadata'][str(i)]
        assert (c in range(4) and not row['tie'] and not row['timeout']) or (c==-1 and row['tie']!=row['timeout'])
        if c>=0:native[i,c]+=1/3
        else:undefined+=1
        npairs.add((i,rep))
    assert len(npairs)==3*n
    human/=counts[:,None];b=np.array(METHOD['fixed_class_contrast']);y=((human-native)@b)/(b@b)
    assert np.isfinite(y).all()
    return y,human,native,dict(images=n,human_rows=len(hpairs),people=len(people),native_paths=len(npairs),
        rows_per_image=[int(counts.min()),int(counts.max())],undefined_native_paths_kept=undefined,
        no_confidence_mask_in_choice_target=True,all_images_including_zero_residuals=True)

def metrics(y,p):
    import numpy as np
    return dict(MSE=float(np.mean((y-p)**2)),MAE=float(np.mean(np.abs(y-p))))

def run(registration):
    reg=read(registration);assert reg['method']==METHOD and reg['source']==pin(__file__)
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    assert reg['local_shared_direction_fit_only'] and reg['maximum_global_single_thread_workers']==2 and reg['threads_per_worker']==1
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    start,wall=time.process_time(),time.monotonic();out=Path(reg['output']);out.mkdir(exist_ok=False)
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            helper=load_module(reg['math_helper'],'_frozen_W0_fold_ridge_math')
            inputs=reg['inputs'];replay=checked(inputs['replay']);record=next(x for x in replay['tasks'] if x['task']=='4class')
            assert replay['status']=='verified' and record['images']==720 and record['contrast']==1. and record['static_q95']==1.1304641207245285
            plan=checked(record['feature_plan']);samples=plan['features']['samples'];phi=np.load(record['feature_array']['path'],allow_pickle=False)
            assert pin(record['feature_array']['path'])['sha256']==record['feature_array']['sha256']
            assert pin(record['head']['path'])['sha256']==record['head']['sha256']
            with np.load(record['head']['path'],allow_pickle=False) as z:w=np.array(z['weights'],dtype=np.float64)
            assert phi.shape==(720,30,256) and w.shape==(256,4) and phi.dtype==w.dtype==np.float64
            assert np.isfinite(phi).all() and np.isfinite(w).all()
            bank=checked(inputs['native_bank']);review=checked(inputs['independent_native_review']);lock=checked(bank['bridge_lock']);target=checked(lock['target'])
            assert review['status']=='passed' and review['verified_bank']['sha256']==inputs['native_bank']['sha256']
            assert lock['DT_offset_s']==.40484409904298024 and lock['DT_slope']==1. and lock['geometry']['total_neurons']==4000
            assert target['classes']==METHOD['class_order'] and target['observations']==14324 and target['image_ids']==list(range(720))
            native_record=bank['records'][0];assert native_record['repeat_ids']==[0,1,2] and native_record['intrinsic_parameters']==lock['current_intrinsic_parameters']
            assert native_record['class_gain_spec']['class_log_gains']==[0.,0.,0.,-0.]
            rows=checked(native_record['endpoints']);assert inputs['human_dataset']['sha256']==target['input_pins']['dataset']['sha256']
            with Path(inputs['human_dataset']['path']).open(encoding='utf-8-sig',newline='') as f:
                y,human,native,coverage=build_residual(samples,target,rows,csv.DictReader(f))
            assert coverage['people']==20 and coverage['rows_per_image'][0]>=18 and coverage['rows_per_image'][1]<=20
            sources=[s['source_id'] for s in samples];assert len(set(sources))==144 and set(collections.Counter(sources).values())=={5}
            folds=helper.folds_from_protocol(sources,checked(inputs['protocol']))
            with zipfile.ZipFile(record['capsule']['path']) as z:technical=z.read('final_wang_frozen_inputs/evidence.npz')
            assert hashlib.sha256(technical).hexdigest()==record['original_evidence_sha256']
            with np.load(io.BytesIO(technical),allow_pickle=False) as z:
                original=np.array(z['input_evidence']);index=np.array(z['index']);gain=float(z['gain_hz'])
            preactivation=phi@w;assert np.array_equal(index,np.arange(720)) and np.max(np.abs(np.maximum(preactivation,0)-original))<=1e-12
            u,s,_=np.linalg.svd(w,full_matrices=False);rank=int(np.sum(s>np.finfo(float).eps*max(w.shape)*s[0]));q=u[:,:rank]
            early=phi[:,:6].mean(1);x=early-(early@q)@q.T
            prediction=np.full(720,np.nan);mean_prediction=np.full(720,np.nan);coefs=[];fold_reports=[]
            for fold in sorted(set(folds)):
                assert time.monotonic()-wall<reg['worker_watchdog_seconds']-10
                train,held=folds!=fold,folds==fold;a,strength=helper.ridge(x[train],y[train])
                residual=(x[train].T@x[train]+strength*np.eye(256))@a-x[train].T@y[train]
                assert np.max(np.abs(residual))<1e-8*max(1.,np.max(np.abs(x[train].T@y[train])))
                prediction[held]=x[held]@a;mean_prediction[held]=y[train].mean();coefs.append(a)
                scores=dict(direction=metrics(y[held],prediction[held]),zero=metrics(y[held],np.zeros(held.sum())),trainmean=metrics(y[held],mean_prediction[held]))
                passed=scores['direction']['MSE']+1e-12<min(scores['zero']['MSE'],scores['trainmean']['MSE'])
                fold_reports.append(dict(fold=int(fold),train_images=int(train.sum()),held_images=int(held.sum()),lambda_ridge=strength,scores=scores,qualified=bool(passed)))
            scores=dict(direction=metrics(y,prediction),zero=metrics(y,np.zeros(720)),trainmean=metrics(y,mean_prediction))
            qualified=bool(scores['direction']['MSE']+1e-12<min(scores['zero']['MSE'],scores['trainmean']['MSE']) and sum(r['qualified'] for r in fold_reports)>=4)
            head_receipt=evidence_receipt=bounds=final=None
            private=dict(y=y,human=human,native=native,folds=folds,prediction=prediction,trainmean_prediction=mean_prediction,fold_coefficients=np.array(coefs),original_head=w)
            if qualified:
                a,strength=helper.ridge(x,y);a-=q@(q.T@a);b=np.array(METHOD['fixed_class_contrast']);delta=a[:,None]*b;action=phi@delta
                early_limit=.05*np.max(np.abs(preactivation[:,:6]));full_limit=.05*np.max(np.abs(preactivation));norm_limit=.05*np.linalg.norm(w)
                scale=min(1.,early_limit/np.max(np.abs(action[:,:6])),full_limit/np.max(np.abs(action)),norm_limit/np.linalg.norm(delta));a*=scale
                head=w+a[:,None]*b;evidence=np.maximum(phi@head,0.);actual=phi@(head-w)
                assert np.max(np.abs(actual[:,:6]))<=early_limit*(1+1e-9) and np.max(np.abs(actual))<=full_limit*(1+1e-9)
                assert np.linalg.norm(head-w)<=norm_limit*(1+1e-9) and np.linalg.norm(w.T@a)<1e-10
                assert np.array_equal(np.zeros((1,256))@head,np.zeros((1,4))) and np.isfinite(evidence).all()
                widths=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
                maxprob=float(np.max(evidence*gain*widths[None,:,None])*.0001);assert maxprob<1.
                np.save(out/'candidate_shared_head.npy',head,allow_pickle=False);np.save(out/'candidate_DATA_evidence.npy',evidence,allow_pickle=False)
                head_receipt=pin(out/'candidate_shared_head.npy');evidence_receipt=pin(out/'candidate_DATA_evidence.npy')
                bounds=dict(scale=float(scale),early_limit=float(early_limit),full_limit=float(full_limit),head_norm_limit=float(norm_limit),
                    actual_early=float(np.max(np.abs(actual[:,:6]))),actual_full=float(np.max(np.abs(actual))),actual_head_norm=float(np.linalg.norm(head-w)),max_scheduled_step_probability=maxprob)
                final=dict(lambda_ridge=strength,unscaled_normal_equation_max_error=float(np.max(np.abs((x.T@x+strength*np.eye(256))@(a/scale)-x.T@y))));private.update(final_direction=a)
            np.savez_compressed(out/'private_fit_replay.npz',**private)
            private_receipt=pin(out/'private_fit_replay.npz')
    report=dict(schema='W0_CowRest_shared_native_residual_fit_result_v1',status='qualified_local_association_only' if qualified else 'closed_negative_local_association',
        recorded_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(registration),method=METHOD,
        scores=scores,folds=fold_reports,qualified_folds=sum(r['qualified'] for r in fold_reports),qualified=qualified,
        coverage=coverage,base_head=record['head'],feature_array=record['feature_array'],basis=record['basis'],
        original_native_record=native_record['id'],original_native_endpoints=native_record['endpoints'],
        candidate_head=head_receipt,candidate_evidence=evidence_receipt,bounds=bounds,final_fit=final,private_fit=private_receipt,
        new_fits=5+int(qualified),CPU_process_seconds=time.process_time()-start,wall_seconds=time.monotonic()-wall,
        max_numerical_workers=2,threads=1,source_folds_are_conditional_adaptive_internal=True,
        no_API=True,new_native_runs=0,no_native_cost_or_acceptance_claimed=True,accepted=False)
    print(json.dumps(dict(report=put(out/'report.json',report),status=report['status'],qualified_folds=report['qualified_folds'],scores=scores,new_fits=report['new_fits'],CPU_process_seconds=report['CPU_process_seconds'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
