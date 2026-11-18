"""ONE preregistered W0 shared rank-one internal proposal diagnostic.

No API, GPU, native score, feature-window search, ridge grid or per-image weights.
All720images remain in each proxy evaluation, including zero-transfer targets.
"""
import argparse,csv,datetime,hashlib,io,json,math,os,sys,time,zipfile
from collections import defaultdict
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.dont_write_bytecode=True
import numpy as np
from threadpoolctl import threadpool_limits

METHOD=dict(schema='W0_CupPear_shared_rank_one_internal_diagnostic_method_v1',
    task='4class',class_order=['car','cow','cup','pear'],fixed_contrast=[0.,0.,1.,-1.],
    native_target_arm='retained_reference_theta0_R3_record0',images=720,human_rows=14324,early_bins=6,total_bins=30,
    feature_summary='mean first6frozenRFFbins; no new centering/standardization or window selection',
    projection='Euclidean orthogonal complement of frozen W column span; SVD rank eps*max(Wshape)*s0',
    pair_target_units='signed probability transfer, not twice/fullcontrast residual',
    pair_target='e=pooled_available_human_image_prob-native_actual3path_prob; y=sign(eCup)*min(abs(eCup),abs(ePear)) only when eCup*ePear<0; otherwise0',
    prior_fixed_cell_mask='also y=0 for everyimage in class-by-noise cells whose20person-balanced Cup/Pear residuals are same-sign or zero; frozen prior full-cohort mask, never a deployed input',
    all_zero_target_rows_retained=True,labels_in_model_input=False,per_image_or_noise_weights=False,
    ridge_relative_strength=1.,ridge_lambda='trace(Xtrain.T@Xtrain)/256',intercept=False,
    fold_policy='original protocol five source folds; allfive noise siblings remain together',
    qualification='aggregate heldsource MSE+1e-12<min(null0,trainmean intercept) AND at least4/5folds likewise; MAE reported only',
    minimum_qualified_folds=4,qualification_tolerance=1e-12,early_action_fraction=.05,whole_schedule_action_fraction=.05,head_Frobenius_fraction=.05,
    bound='one deterministic scale=min(1,early_limit/raw_early_max,full_limit/raw_full_max,headnorm_limit/raw_deltaWnorm); no amplitude grid',
    full_cohort_final_ridge_only_if_crossfit_qualified=True,clock_and_neural_params_fixed=True,
    actual_native_J_prediction=False,scientific_promotion=False,
    validation_scope='adaptive internal direction stability conditional on prior full-cohort head/native history/cellmask; not independent full-pipeline/cohort validation')

def raw(path):
    p=str(Path(path).resolve());return Path('\\\\?\\'+p if os.name=='nt' and not p.startswith('\\\\?\\') else p).read_bytes()
def read(p):return json.loads(raw(p))
def pin(p):
    b=raw(p);return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],('Changed pin',receipt['path'])
    return Path(receipt['path'])
def save(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return pin(path)
def pair_transfer(a,b):
    return math.copysign(min(abs(a),abs(b)),a) if a*b<0 else 0.
def metrics(y,p):return dict(MSE=float(np.mean((y-p)**2)),MAE=float(np.mean(np.abs(y-p))))
def ridge(x,y):
    gram=x.T@x;strength=float(np.trace(gram)/x.shape[1]);assert strength>0 and np.isfinite(strength)
    return np.linalg.solve(gram+strength*np.eye(x.shape[1]),x.T@y),strength
def folds_from_protocol(sources,protocol):
    unique=set(sources);mapping={}
    for fold in protocol['tasks']['4class']['folds']['source']:
        valid=set(fold['validation_ids']);assert not valid&set(mapping) and set(fold['train_ids'])==unique-valid
        assert valid<=unique and not set(fold['train_ids'])&valid
        mapping.update({s:int(fold['fold']) for s in valid})
    assert set(mapping)==unique and len(set(mapping.values()))==5
    folds=np.array([mapping[s] for s in sources]);assert all(len(set(folds[np.array(sources)==s]))==1 for s in unique)
    return folds

def intake(reg):
    pins=reg['inputs'];replay=read(checked(pins['replay']));record=next(r for r in replay['tasks'] if r['task']=='4class')
    assert replay['status']=='verified' and record['images']==720 and record['contrast']==1. and record['static_q95']==1.1304641207245285
    plan=read(checked(record['feature_plan']));samples=plan['features']['samples'];phi=np.load(checked(record['feature_array']),allow_pickle=False,mmap_mode='r')
    with np.load(checked(record['head']),allow_pickle=False) as a:weights=np.array(a['weights'],dtype=np.float64)
    assert phi.shape==(720,30,256) and weights.shape==(256,4) and phi.dtype==weights.dtype==np.float64 and np.isfinite(phi).all() and np.isfinite(weights).all()
    bank=read(checked(pins['native_bank']));lock=read(checked(bank['bridge_lock']));target=read(checked(lock['target']));review=read(checked(pins['independent_native_review']))
    assert review['status']=='passed' and review['verified_bank']['sha256']==pins['native_bank']['sha256']
    assert lock['DT_offset_s']==.40484409904298024 and lock['DT_slope']==1. and lock['geometry']['total_neurons']==4000 and lock['mode']=='retained_reference_after_bounded_no_gain'
    assert target['classes']==METHOD['class_order'] and target['observations']==14324 and target['image_ids']==list(range(720))
    assert len(samples)==720 and all(target['image_metadata'][str(i)]==[s['source_id'],s['noise_level'],s['label']] for i,s in enumerate(samples))
    chosen=bank['records'][0];assert chosen['intrinsic_parameters']==lock['current_intrinsic_parameters'] and chosen['repeat_ids']==[0,1,2] and chosen['class_gain_spec']['class_log_gains']==[0.,0.,0.,-0.]
    native_rows=read(checked(chosen['endpoints']));seen=set();native=np.zeros((720,4))
    for r in native_rows:
        i,rep=r['index'],r['repeat'];assert (i,rep) not in seen and i in range(720) and rep in range(3)
        assert target['image_metadata'][str(i)]==[r['source_id'],r['noise_level'],r['label']]
        assert (r['choice'] in range(4) and not r['tie'] and not r['timeout']) or (r['choice']==-1 and r['tie']!=r['timeout'])
        seen.add((i,rep))
        if r['choice']>=0:native[i,r['choice']]+=1/3
    assert len(seen)==2160
    human=np.zeros((720,4));counts=np.zeros(720,dtype=int);people=defaultdict(lambda:defaultdict(list));pairs=set();trialids=set()
    dataset=target['input_pins']['dataset'];assert pins['human_dataset']['sha256']==dataset['sha256']
    with checked(dataset).open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            i=int(r['vision_sample_index']);p=r['subject_id'];c=int(r['choice_vision']);key=float(r['noise_level']),int(r['true_label_vision'])
            assert r['task']=='4class' and r['valid_choice']==r['valid_DT']=='True' and (i,p) not in pairs and r['trial_id'] not in trialids and c in range(4)
            assert target['image_metadata'][str(i)]==[r['source_id'],key[0],key[1]]
            pairs.add((i,p));trialids.add(r['trial_id']);counts[i]+=1;human[i,c]+=1;people[key][p].append(c)
    assert len(pairs)==len(trialids)==14324 and counts.min()>=18 and counts.max()<=20
    human/=counts[:,None];eligible={};cellinfo=[]
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];p=people[key];assert len(p)==20
        h=np.array([np.mean([sum(v==c for v in values)/len(values) for values in p.values()]) for c in range(4)])
        assert np.max(np.abs(h-np.array(cell['choice'][:4])))<1e-12
        ids=[i for i,s in enumerate(samples) if (s['noise_level'],s['label'])==key];m=native[ids].mean(axis=0);e=h-m
        eligible[key]=bool(e[2]*e[3]<0);cellinfo.append(dict(noise_level=key[0],label=key[1],human_minus_native=e.tolist(),pair_eligible=eligible[key]))
    y=np.zeros(720);e=human-native
    for i,s in enumerate(samples):
        if eligible[s['noise_level'],s['label']]:y[i]=pair_transfer(float(e[i,2]),float(e[i,3]))
    assert all(y[i]==0. for i,s in enumerate(samples) if not eligible[s['noise_level'],s['label']])
    sources=[s['source_id'] for s in samples];assert len(set(sources))==144 and all(sources.count(s)==5 for s in set(sources))
    folds=folds_from_protocol(sources,read(checked(pins['protocol'])))
    with zipfile.ZipFile(checked(record['capsule'])) as z:
        technical=z.read('final_wang_frozen_inputs/evidence.npz');manifest=json.loads(z.read('final_wang_frozen_inputs/manifest.json'))
    assert hashlib.sha256(technical).hexdigest()==record['original_evidence_sha256']==manifest['evidence_sha256']
    with np.load(io.BytesIO(technical),allow_pickle=False) as a:original=np.array(a['input_evidence']);gain=float(a['gain_hz']);index=np.array(a['index'])
    replayed=np.maximum(phi@weights,0.);error=float(np.max(np.abs(replayed-original)))
    assert np.array_equal(index,np.arange(720)) and error<=1e-12 and gain==record['gain_hz']
    return dict(phi=phi,weights=weights,y=y,folds=folds,sources=sources,record=record,lock=lock,target=target,native_record=chosen,original=original,technical=technical,gain=gain,cellinfo=cellinfo,
                coverage=dict(human_rows=14324,images=720,actual_native_paths=2160,human_rows_per_image=[int(counts.min()),int(counts.max())],zero_targets=int(np.sum(y==0)),positive_targets=int(np.sum(y>0)),negative_targets=int(np.sum(y<0)),prior_cell_mask_eligible=sum(eligible.values()),all_images_and_zero_targets_evaluated=True,original_sensory_replay_max_error=error))

def evaluate(data,deadline):
    phi,w,y,folds=data['phi'],data['weights'],data['y'],data['folds'];u,s,_=np.linalg.svd(w,full_matrices=False);rank=int(np.sum(s>np.finfo(float).eps*max(w.shape)*s[0]));q=u[:,:rank]
    early=np.mean(phi[:,:6],axis=1);x=early-(early@q)@q.T
    predicted=np.full(720,np.nan);intercept=np.full(720,np.nan);rows=[];coefs=[]
    for f in sorted(set(folds)):
        assert time.monotonic()<deadline,'Local diagnostic watchdog reached'
        train,test=folds!=f,folds==f;coef,strength=ridge(x[train],y[train]);predicted[test]=x[test]@coef;intercept[test]=np.mean(y[train]);coefs.append(coef)
        scores=dict(direction=metrics(y[test],predicted[test]),null0=metrics(y[test],np.zeros(int(test.sum()))),trainmean=metrics(y[test],intercept[test]))
        passed=scores['direction']['MSE']+1e-12<min(scores['null0']['MSE'],scores['trainmean']['MSE'])
        rows.append(dict(fold=int(f),train_images=int(train.sum()),held_images=int(test.sum()),train_sources=len(set(np.array(data['sources'])[train])),held_sources=len(set(np.array(data['sources'])[test])),ridge_lambda=strength,scores=scores,qualified=bool(passed)))
    assert np.isfinite(predicted).all() and np.isfinite(intercept).all()
    overall=dict(direction=metrics(y,predicted),null0=metrics(y,np.zeros(720)),trainmean=metrics(y,intercept))
    aggregate=overall['direction']['MSE']+1e-12<min(overall['null0']['MSE'],overall['trainmean']['MSE']);stable=sum(r['qualified'] for r in rows)>=4
    cosines=[]
    for i in range(5):
        for j in range(i):
            denominator=np.linalg.norm(coefs[i])*np.linalg.norm(coefs[j]);cosines.append(float(coefs[i]@coefs[j]/denominator) if denominator else None)
    result=dict(folds=rows,aggregate=overall,aggregate_qualified=bool(aggregate),four_of_five_folds_qualified=bool(stable),qualified=bool(aggregate and stable),pairwise_fold_coefficient_cosines=cosines,projection_rank=rank,projected_dimensions=256-rank)
    return result,x,q,predicted,np.asarray(coefs)

def bounded(data,x,q,deadline):
    assert time.monotonic()<deadline
    phi,w,y=data['phi'],data['weights'],data['y'];a,strength=ridge(x,y);a-=q@(q.T@a);b=np.array(METHOD['fixed_contrast'])
    original=phi@w;action=(phi@a)[:,:,None]*b;early_limit=.05*float(np.max(np.abs(original[:,:6])));full_limit=.05*float(np.max(np.abs(original)));norm_limit=.05*float(np.linalg.norm(w));raw_norm=float(np.linalg.norm(a[:,None]*b))
    raw_early=float(np.max(np.abs(action[:,:6])));raw_full=float(np.max(np.abs(action)));assert min(raw_early,raw_full,raw_norm)>0
    scale=min(1.,early_limit/raw_early,full_limit/raw_full,norm_limit/raw_norm);a*=scale;new=w+a[:,None]*b;delta=(phi@new)-original;orth=float(np.linalg.norm(w.T@a))
    assert np.max(np.abs(delta[:,:6]))<=early_limit*(1+1e-9) and np.max(np.abs(delta))<=full_limit*(1+1e-9) and np.linalg.norm(new-w)<=norm_limit*(1+1e-9)
    assert orth<=1e-10*max(1.,np.linalg.norm(w)*np.linalg.norm(a)) and np.array_equal(np.zeros((1,256))@new,np.zeros((1,4)))
    candidate=np.maximum(phi@new,0.);assert np.isfinite(candidate).all() and np.min(candidate)>=0
    widths=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
    scheduled=candidate*data['gain']*widths[None,:,None];assert np.max(scheduled)*.0001<1.
    return a,b,new,candidate,dict(full_cohort_ridge_lambda=strength,scale=scale,early_action_limit=early_limit,whole_action_limit=full_limit,head_norm_limit=norm_limit,early_action_actual=float(np.max(np.abs(delta[:,:6]))),whole_action_actual=float(np.max(np.abs(delta))),head_Frobenius_delta=float(np.linalg.norm(new-w)),head_Frobenius_fraction=float(np.linalg.norm(new-w)/np.linalg.norm(w)),orthogonality_norm=orth,minimum_rate_Hz=float(candidate.min()*data['gain']),maximum_rate_Hz=float(candidate.max()*data['gain']),maximum_scheduled_rate_Hz=float(scheduled.max()),maximum_dt_times_Hz=float(scheduled.max()*.0001))

def run(registration):
    reg=read(registration);assert reg['schema']=='W0_CupPear_rank_one_local_diagnostic_registration_v1' and reg['method']==METHOD and reg['authorized_local_diagnostic_only'] is True
    assert pin(__file__)['sha256']==reg['algorithm']['sha256']
    for source in reg['source_pins']:checked(source)
    output=Path(reg['output']);assert output.is_dir() and not (output/'diagnostic.json').exists()
    start,cpu=time.monotonic(),time.process_time();deadline=start+reg['watchdog_seconds']
    with threadpool_limits(limits=1):
        data=intake(reg);result,x,q,predicted,fold_coefs=evaluate(data,deadline);direction=None;bounds=None
        coefficient_file=output/'source_fold_coefficients.npz'
        with coefficient_file.open('xb') as f:np.savez_compressed(f,coefficients=fold_coefs,projection=q,fold_ids=np.arange(5))
        coefficient_pin=pin(coefficient_file)
        if result['qualified']:
            a,b,head,candidate,bounds=bounded(data,x,q,deadline)
            direction=save(output/'direction.json',dict(schema='W0_CupPear_single_shared_rank_one_direction_v1',a=a.tolist(),b=b.tolist(),formula='W_new=W_frozen+a[:,None]*b[None,:] before existingReLU/contrast',base_head=data['record']['head'],basis=data['record']['basis'],feature_array=data['record']['feature_array'],bound=bounds,registration=pin(registration),physical_input_gain_hz=data['gain'],static_q95=data['record']['static_q95'],contrast=1.,class_log_gains=[0.,0.,0.,-0.],DT_offset_s=data['lock']['DT_offset_s'],DT_slope=1.,intrinsic_parameters=data['lock']['current_intrinsic_parameters'],native_performance_predicted=False,accepted=False))
            np.save(output/'candidate_shared_head.npy',head,allow_pickle=False);np.save(output/'candidate_DATA_evidence.npy',candidate,allow_pickle=False)
            with (output/'original_technical_evidence.npz').open('xb') as f:f.write(data['technical'])
            assert (output/'original_technical_evidence.npz').read_bytes()==data['technical']
        target_file=output/'private_transfer_targets.json';save(target_file,dict(y=data['y'].tolist(),folds=data['folds'].tolist(),sources=data['sources'],prior_fixed_cell_mask=data['cellinfo'],held_predictions=predicted.tolist(),human_targets_local_only=True))
    report=dict(schema='W0_CupPear_single_registered_local_diagnostic_v1',status='internal_source_group_association_qualified' if result['qualified'] else 'closed_negative_local_association',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),registration=pin(registration),algorithm=pin(__file__),method=METHOD,diagnostic=result,coverage=data['coverage'],direction=direction,bounds=bounds,private_targets=pin(target_file),all_source_fold_coefficients=coefficient_pin,native_target_arm=data['native_record']['id'],native_endpoints=data['native_record']['endpoints'],base_head=data['record']['head'],
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1,shared_global_numerical_slots=2,ridge_source_fold_fits=5,full_cohort_final_ridge_fits=int(result['qualified']),amplitude_grid_fits=0),
        limitations=['Same-cohort adaptive internal proposal diagnostic conditional on frozenvisual-TRAINhead,fullnativehistoryandpriorcellmask; sourcefoldsare not independent fullpipelinevalidation.','No labels/noiseclass/imageID enter modelinputs; target/loss construction only. All720includingzerotransfersremaininevaluation.','First6bins fixed prospectively; later than some firstcrossings. Shared instantaneousphi(t) remainscausal, but proxy is not a causalnativeJacobian.','Direction proxy is not native J or a five-guard prediction. Car/Cow is a separate closed negative; this run tests only Cup/Pear.','Originalreference/technicalevidencebytes preserved; W0baselinephi@W is toleranceexactonly. No inference that failedglobalgain/variancecontrols should repeat.'],
        archived_secondary_hypothesis='Feature-dependentCup-Pearhumanresidualcontrast remainsimportant(highnoiseoracleboundnearlytiesCupPear); excludedfromthisregisteredrun.',no_API=True,no_GPU_preparation=True,new_native_runs=0,model_accepted=False,accepted=False)
    path=output/'diagnostic.json';receipt=save(path,report);print(json.dumps(dict(diagnostic=receipt,status=report['status'],aggregate=result['aggregate'],qualified_folds=sum(r['qualified'] for r in result['folds']),bounds=bounds,cost=report['cost']),allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
