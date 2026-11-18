"""Independent Cup/Pear proposal review: saved-weight equations, never refitting."""
import collections,csv,datetime,hashlib,io,json,math,os,sys,time,zipfile
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.linalg import qr
from threadpoolctl import threadpool_limits
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO))
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock

def raw(p):
    p=str(Path(p).resolve())
    return Path('\\\\?\\'+p if os.name=='nt' and not p.startswith('\\\\?\\') else p).read_bytes()
def read(p):return json.loads(raw(p))
def pin(p):
    d=raw(p);return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(p):
    assert pin(p['path'])['sha256']==p['sha256'],('Changed pin',p['path'])
    return Path(p['path'])
def close(a,b,tolerance=1e-11):assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=tolerance),(a,b)
def msemae(y,p):
    differences=[float(a)-float(b) for a,b in zip(y,p,strict=True)]
    return dict(MSE=math.fsum(d*d for d in differences)/len(differences),MAE=math.fsum(map(abs,differences))/len(differences))
def equation(x,y,w):
    gram=x.T@x;strength=float(np.trace(gram)/256);rhs=x.T@y
    assert strength>0 and np.isfinite(w).all()
    matrix=gram+strength*np.eye(256)
    residual=matrix@w-rhs
    relative=float(np.linalg.norm(residual,np.inf)/max(1.,np.linalg.norm(matrix,np.inf)*np.linalg.norm(w,np.inf)+np.linalg.norm(rhs,np.inf)))
    assert relative<1e-12,relative
    return strength,relative

def review():
    p=OUT/'shared_W0_CupPear_direction_02';report_path=p/'diagnostic.json'
    assert pin(report_path)['sha256']=='62f0f1d109f8c9c7353b180ffe0881a3c1aea2680024b26737a7d3eaa4a07a53'
    report=read(report_path);reg=read(checked(report['registration']))
    checked(reg['algorithm']);checked(reg['launcher'])
    for receipt in reg['source_pins']:checked(receipt)
    assert report['method']==reg['method'] and reg['registration_before_any_new_ridge_fit'] is True
    method=reg['method'];assert method['fixed_contrast']==[0.,0.,1.,-1.] and method['early_bins']==6 and method['ridge_relative_strength']==1.
    assert method['intercept'] is False and method['minimum_qualified_folds']==4 and method['qualification_tolerance']==1e-12
    assert method['early_action_fraction']==method['whole_schedule_action_fraction']==method['head_Frobenius_fraction']==.05
    assert report['algorithm']['sha256']==reg['algorithm']['sha256']
    runtime=read(p/'local_CPU_attempt_01/runtime.json');assert runtime['status']=='registered_diagnostic_complete'
    assert runtime['registration']==report['registration'] and runtime['qualification'] is True
    assert len(runtime['stages'])==1 and runtime['stages'][0]['exit_code']==0
    assert runtime['stages'][0]['launcher_confirmed_exited'] and runtime['stages'][0]['worker_confirmed_exited']
    replay=read(checked(reg['inputs']['replay']));frozen=next(t for t in replay['tasks'] if t['task']=='4class')
    for key in ('feature_array','feature_plan','head','basis','capsule'):checked(frozen[key])
    assert replay['status']=='verified' and frozen['images']==720 and frozen['contrast']==1. and frozen['static_q95']==1.1304641207245285
    phi=np.load(frozen['feature_array']['path'],allow_pickle=False,mmap_mode='r')
    with np.load(frozen['head']['path'],allow_pickle=False) as a:W=np.array(a['weights'])
    assert phi.shape==(720,30,256) and W.shape==(256,4) and phi.dtype==W.dtype==np.float64
    assert np.isfinite(phi).all() and np.isfinite(W).all()
    bank=read(checked(reg['inputs']['native_bank']));lock=read(checked(bank['bridge_lock']));target=read(checked(lock['target']))
    priorreview=read(checked(reg['inputs']['independent_native_review']))
    assert priorreview['status']=='passed' and priorreview['verified_bank']['sha256']==reg['inputs']['native_bank']['sha256']
    arm=bank['records'][0];assert arm['id']==report['native_target_arm']=='reference-selected-head'
    assert arm['endpoints']==report['native_endpoints'] and arm['repeat_ids']==[0,1,2]
    assert arm['native_controls_eligible'] is True and arm['intrinsic_parameters']==lock['current_intrinsic_parameters']
    assert lock['geometry']['total_neurons']==4000 and lock['DT_offset_s']==.40484409904298024 and lock['DT_slope']==1.
    assert lock['mode']=='retained_reference_after_bounded_no_gain' and arm['class_gain_spec']['class_log_gains']==[0.,0.,0.,-0.]
    rows=read(checked(arm['endpoints']));doc=read(checked(bank['deployment']));plan=read(checked(doc['plan']))
    slots={(rep,item['index']):(plan['repeats'][rep]['seed'],slot) for rep in range(3) for batch in plan['repeats'][rep]['batches'] for slot,item in enumerate(batch) if item is not None}
    assert len(slots)==2160 and len(rows)==2160
    seen=set();native_counts=np.zeros((720,4),dtype=int);streamsets=collections.defaultdict(set)
    for r in rows:
        key=r['repeat'],r['index'];assert key not in seen and key in slots
        seen.add(key);assert slots[key]==(r['native_seed'],r['slot'])
        streamsets[r['index']].add(slots[key])
        assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
        assert r['choice'] in (-1,0,1,2,3) and bool(r['tie'])+bool(r['timeout'])<=1
        assert (r['choice']>=0)==(not(r['tie'] or r['timeout']))
        if r['choice']>=0:native_counts[r['index'],r['choice']]+=1
    assert seen==set(slots) and all(len(s)==3 for s in streamsets.values())
    native=native_counts.astype(float)/3
    samples=read(frozen['feature_plan']['path'])['features']['samples']
    assert len(samples)==720 and all(target['image_metadata'][str(i)]==[s['source_id'],s['noise_level'],s['label']] for i,s in enumerate(samples))
    H=np.zeros((720,4),dtype=int);counts=np.zeros(720,dtype=int);people=collections.defaultdict(lambda:collections.defaultdict(list));seen_pairs=set();trials=set()
    dataset=target['input_pins']['dataset'];assert dataset['sha256']==reg['inputs']['human_dataset']['sha256']
    checked(dataset)
    with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            i,c=int(r['vision_sample_index']),int(r['choice_vision']);person=r['subject_id'];key=float(r['noise_level']),int(r['true_label_vision'])
            assert r['task']=='4class' and r['valid_choice']==r['valid_DT']=='True' and c in range(4)
            assert (person,i) not in seen_pairs and r['trial_id'] not in trials
            seen_pairs.add((person,i));trials.add(r['trial_id'])
            assert target['image_metadata'][str(i)]==[r['source_id'],key[0],key[1]]
            H[i,c]+=1;counts[i]+=1;people[key][person].append(c)
    assert len(trials)==14324 and len(seen_pairs)==14324 and len(people)==20 and (counts.min(),counts.max())==(18,20)
    human=H/counts[:,None];masks={};cellinfo=[]
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];part=people[key];assert len(part)==20
        h=[math.fsum(values.count(c)/len(values) for values in part.values())/20 for c in range(4)]
        for a,b in zip(h,cell['choice'][:4]):close(a,b)
        ids=[i for i,s in enumerate(samples) if (s['noise_level'],s['label'])==key]
        residual=np.array(h)-native[ids].mean(axis=0);masks[key]=bool(residual[2]*residual[3]<0)
        cellinfo.append(dict(noise_level=key[0],label=key[1],human_minus_native=residual.tolist(),pair_eligible=masks[key]))
    y=np.zeros(720)
    for i,s in enumerate(samples):
        residual=human[i]-native[i]
        if masks[s['noise_level'],s['label']] and residual[2]*residual[3]<0:y[i]=math.copysign(min(abs(residual[2]),abs(residual[3])),residual[2])
    assert (sum(y==0),sum(y>0),sum(y<0),sum(masks.values()))==(556,72,92,12)
    private=read(checked(report['private_targets']));np.testing.assert_allclose(y,private['y'],rtol=0,atol=1e-15)
    assert len(private['prior_fixed_cell_mask'])==20
    for a,b in zip(cellinfo,private['prior_fixed_cell_mask'],strict=True):
        assert a['noise_level']==b['noise_level'] and a['label']==b['label'] and a['pair_eligible']==b['pair_eligible']
        np.testing.assert_allclose(a['human_minus_native'],b['human_minus_native'],rtol=0,atol=1e-14)
    sources=[s['source_id'] for s in samples];assert sources==private['sources'] and len(set(sources))==144 and all(sources.count(s)==5 for s in set(sources))
    protocol=read(checked(reg['inputs']['protocol']));membership={}
    for fold in protocol['tasks']['4class']['folds']['source']:
        held=set(fold['validation_ids']);train=set(fold['train_ids'])
        assert not held&train and held|train==set(sources) and not held&set(membership)
        membership.update({s:fold['fold'] for s in held})
    assert set(membership)==set(sources)
    folds=np.array([membership[s] for s in sources]);np.testing.assert_array_equal(folds,private['folds'])
    assert set(folds)==set(range(5)) and all(len(set(folds[np.array(sources)==s]))==1 for s in set(sources))
    # Independent pivoted-QR projection; producer used SVD.
    q,r,pivot=qr(W,mode='economic',pivoting=True);singular=np.linalg.svd(W,compute_uv=False);rank_threshold=np.finfo(float).eps*max(W.shape)*singular[0];rank=int(np.sum(singular>rank_threshold))
    q=q[:,:rank];early=phi[:,:6].mean(axis=1);x=early-(early@q)@q.T
    assert rank==3 and report['diagnostic']['projection_rank']==3 and report['diagnostic']['projected_dimensions']==253
    with np.load(checked(report['all_source_fold_coefficients']),allow_pickle=False) as a:
        coefficients=np.array(a['coefficients']);savedq=np.array(a['projection']);np.testing.assert_array_equal(a['fold_ids'],np.arange(5))
    assert coefficients.shape==(5,256) and savedq.shape==(256,3)
    projection_error=float(np.max(np.abs(q@q.T-savedq@savedq.T)));assert projection_error<1e-12
    predicted=np.full(720,np.nan);trainmean=np.full(720,np.nan);fold_results=[];passed=0;max_equation_residual=0.
    for f in range(5):
        train,test=folds!=f,folds==f;coef=coefficients[f]
        strength,error=equation(x[train],y[train],coef);max_equation_residual=max(max_equation_residual,error)
        predicted[test]=x[test]@coef;trainmean[test]=math.fsum(y[train])/sum(train)
        scores=dict(direction=msemae(y[test],predicted[test]),null0=msemae(y[test],np.zeros(sum(test))),trainmean=msemae(y[test],trainmean[test]))
        eligible=scores['direction']['MSE']+1e-12<min(scores['null0']['MSE'],scores['trainmean']['MSE']);passed+=eligible
        stored=report['diagnostic']['folds'][f]
        assert stored['fold']==f and stored['qualified']==eligible
        assert stored['train_images']==sum(train) and stored['held_images']==sum(test)
        assert stored['train_sources']==len(set(np.array(sources)[train])) and stored['held_sources']==len(set(np.array(sources)[test]))
        close(strength,stored['ridge_lambda'])
        for name in scores:
            for metric in scores[name]:close(scores[name][metric],stored['scores'][name][metric])
        fold_results.append(dict(fold=f,normal_equation_relative_inf=error,scores=scores,qualified=bool(eligible)))
    np.testing.assert_allclose(predicted,private['held_predictions'],rtol=0,atol=1e-12)
    aggregate=dict(direction=msemae(y,predicted),null0=msemae(y,np.zeros(720)),trainmean=msemae(y,trainmean))
    for name in aggregate:
        for metric in aggregate[name]:close(aggregate[name][metric],report['diagnostic']['aggregate'][name][metric])
    aggregate_pass=aggregate['direction']['MSE']+1e-12<min(aggregate['null0']['MSE'],aggregate['trainmean']['MSE'])
    assert passed==4 and aggregate_pass and report['diagnostic']['qualified'] is True
    direction=read(checked(report['direction']));a=np.array(direction['a']);b=np.array(direction['b']);scale=report['bounds']['scale']
    assert a.shape==(256,) and np.array_equal(b,[0.,0.,1.,-1.]) and 0<scale<=1
    strength,error=equation(x,y,a/scale);max_equation_residual=max(max_equation_residual,error)
    close(strength,report['bounds']['full_cohort_ridge_lambda'])
    assert direction['base_head']==frozen['head'] and direction['basis']==frozen['basis'] and direction['feature_array']==frozen['feature_array']
    assert direction['intrinsic_parameters']==lock['current_intrinsic_parameters'] and direction['DT_offset_s']==lock['DT_offset_s'] and direction['DT_slope']==1.
    assert direction['class_log_gains']==[0.,0.,0.,-0.] and direction['contrast']==1. and direction['static_q95']==frozen['static_q95']
    assert direction['physical_input_gain_hz']==frozen['gain_hz'] and direction['accepted'] is False and direction['native_performance_predicted'] is False
    head=np.load(p/'candidate_shared_head.npy',allow_pickle=False);candidate=np.load(p/'candidate_DATA_evidence.npy',allow_pickle=False)
    np.testing.assert_allclose(head,W+a[:,None]*b[None,:],rtol=0,atol=1e-14)
    assert np.array_equal(head[:,:2],W[:,:2])
    np.testing.assert_allclose(candidate,np.maximum(phi@head,0),rtol=0,atol=1e-13)
    assert np.isfinite(candidate).all() and np.min(candidate)>=0 and np.array_equal(np.zeros((1,256))@head,np.zeros((1,4)))
    base_linear=phi@W;delta=phi@head-base_linear
    raw_action=(phi@(a/scale))[:,:,None]*b
    early_limit=.05*float(np.max(np.abs(base_linear[:,:6])));whole_limit=.05*float(np.max(np.abs(base_linear)));norm_limit=.05*float(np.linalg.norm(W))
    expected_scale=min(1.,early_limit/np.max(np.abs(raw_action[:,:6])),whole_limit/np.max(np.abs(raw_action)),norm_limit/np.linalg.norm((a/scale)[:,None]*b))
    close(expected_scale,scale)
    orth=float(np.linalg.norm(W.T@a));assert orth<1e-10*max(1.,np.linalg.norm(W)*np.linalg.norm(a))
    assert np.max(np.abs(delta[:,:6]))<=early_limit*(1+1e-9) and np.max(np.abs(delta))<=whole_limit*(1+1e-9) and np.linalg.norm(head-W)<=norm_limit*(1+1e-9)
    with zipfile.ZipFile(frozen['capsule']['path']) as z:technical=z.read('final_wang_frozen_inputs/evidence.npz')
    assert hashlib.sha256(technical).hexdigest()==frozen['original_evidence_sha256'] and raw(p/'original_technical_evidence.npz')==technical
    with np.load(io.BytesIO(technical),allow_pickle=False) as a:original=np.array(a['input_evidence']);gain=float(a['gain_hz']);np.testing.assert_array_equal(a['index'],np.arange(720))
    baseline_error=float(np.max(np.abs(np.maximum(base_linear,0)-original)));assert baseline_error<1e-12
    assert gain==frozen['gain_hz']
    old_width=np.diff(np.rint(np.linspace(500,10500,31)));new_width=np.diff(np.rint(np.linspace(500,5500,31)))
    ratio=old_width/new_width;scheduled=candidate*gain*ratio[None,:,None]
    assert np.all(scheduled>=0) and np.isfinite(scheduled).all() and scheduled.max()*.0001<1
    np.testing.assert_allclose((scheduled*new_width[None,:,None]).sum(axis=1),(candidate*gain*old_width[None,:,None]).sum(axis=1),rtol=1e-13,atol=1e-9)
    bounds=dict(early_action_limit=early_limit,whole_action_limit=whole_limit,head_norm_limit=norm_limit,early_action_actual=float(np.max(np.abs(delta[:,:6]))),whole_action_actual=float(np.max(np.abs(delta))),head_Frobenius_delta=float(np.linalg.norm(head-W)),head_Frobenius_fraction=float(np.linalg.norm(head-W)/np.linalg.norm(W)),orthogonality_norm=orth,minimum_rate_Hz=float(candidate.min()*gain),maximum_rate_Hz=float(candidate.max()*gain),maximum_scheduled_rate_Hz=float(scheduled.max()),maximum_dt_times_Hz=float(scheduled.max()*.0001))
    for key,value in bounds.items():close(value,report['bounds'][key],tolerance=1e-9)
    assert report['no_API'] and report['no_GPU_preparation'] and report['new_native_runs']==0 and report['accepted'] is False
    return dict(producer_report=pin(report_path),diagnostic=pin(report_path),qualified=True,normal_equations_verified=True,bounds_verified=True,causal_zero_input_verified=True,source_alignment_verified=True,registration=report['registration'],source=pin(__file__),
        original_human_rows=14324,images=720,native_R3_paths=2160,original_source_folds_verified=True,
        original_filtered_counts_and_native_targets_reconstructed=True,zero_targets=556,positive_targets=72,negative_targets=92,
        off_head_projection_method='Registered SVD numerical rank; independent pivoted QR projector compared to producer SVD projector',numerical_rank_singular_values=singular.tolist(),numerical_rank_threshold=float(rank_threshold),projection_max_abs_difference=projection_error,
        all_five_saved_fold_weights_normal_equations_verified=True,maximum_relative_normal_equation_inf=max_equation_residual,
        independently_reproduced_fold_metrics=fold_results,aggregate=aggregate,qualified_source_folds=passed,
        aggregate_proxy_gate_passed=bool(aggregate_pass),registered_proxy_gate_passed=bool(aggregate_pass and passed>=4),
        proxy_MSE_improvement_vs_trainmean_percent=100*(1-aggregate['direction']['MSE']/aggregate['trainmean']['MSE']),
        proxy_MAE_worse_than_both_controls=aggregate['direction']['MAE']>max(aggregate['null0']['MAE'],aggregate['trainmean']['MAE']),
        final_saved_scaled_weight_normal_equations_verified=True,physical_domain_and_action_bounds_verified=True,
        candidate_head=pin(p/'candidate_shared_head.npy'),candidate_DATA_evidence=pin(p/'candidate_DATA_evidence.npy'),
        original_technical_evidence_byte_exact=True,original_W0_replay_max_abs_error=baseline_error,bounds=bounds,deployed_action_witnesses=action_summary(original,candidate,gain,old_width,new_width,y,samples,rows),
        pointwise_causal_head_application=True,zero_input_no_sensory_evidence=True,Poisson_dt_rate_domain_verified=True,
        preserve_expected_events_500ms_compression_verified=True,source_runtime=pin(p/'local_CPU_attempt_01/runtime.json'),
        residual_metadata_warning='Producer archived_secondary_hypothesis contains stale text claiming Cup/Pear was excluded. Actual method, saved contrast, targets and coefficients unequivocally test Cup/Pear; this textual field is not scientific gate evidence. Producer bytes left unchanged.',
        limitations=['Same-cohort adaptive internal conditional direction diagnostic, not independent full-pipeline/population validation.',
          'Qualification uses preregistered proxy MSE. Proxy MAE is worse, and neither is native J or actual guard improvement.',
          'W0 R3 target uses one masterseed with rotated slots. No independent-masterseed inference.',
          'First6-bin training summary does not postpone native decisions. Deployment uses instantaneous frozen causal phi(t) with one shared fixed head.',
          'No GPU/export or model promotion authorized by this verification alone; concrete input preparation and paired native validation remain.'],
        new_fits=0,new_optimizer_calls=0,new_API_calls=0,new_native_runs=0,accepted=False)

def action_summary(original,candidate,gain,old_width,new_width,y,samples,rows):
    """Evidence actions only: original decisions supply fixed prefix clocks."""
    def statistics(values):
        values=np.asarray(values,dtype=float)
        return dict(n=len(values),mean=float(np.mean(values)),minimum=float(np.min(values)),maximum=float(np.max(values)),mean_absolute=float(np.mean(np.abs(values)))) if len(values) else None
    def winner(v):
        m=np.max(v,axis=1);tied=np.sum(np.abs(v-m[:,None])<=1e-12,axis=1)!=1
        a=np.argmax(v,axis=1);a[tied]=-1;return a
    def summarize(before,after,ids,targets):
        ids=np.asarray(ids,dtype=int);targets=np.asarray(targets,dtype=float)
        b,a=before[:,2]-before[:,3],after[:,2]-after[:,3];delta=a-b
        wb,wa=winner(before),winner(after);requested=targets!=0;dot=targets*delta
        labels=np.array([samples[i]['label'] for i in ids]);noise=np.array([samples[i]['noise_level'] for i in ids]);result={}
        sets=dict(all=np.ones(len(ids),dtype=bool),requested_transfer=requested,zero_target=~requested,
                  nonpair_true_class=np.isin(labels,[0,1]),Cup92=(labels==2)&np.isclose(noise,.92),Pear92=(labels==3)&np.isclose(noise,.92),
                  CupPear92=np.isin(labels,[2,3])&np.isclose(noise,.92),easy68to80=noise<=.80)
        for name,mask in sets.items():
            selected=mask&requested;n=int(np.sum(mask));nonpair=np.abs(after[mask,:2]-before[mask,:2])
            result[name]=dict(observations=n,images=len(set(ids[mask].tolist())),requested_transfer=int(np.sum(selected)),
                requested_direction_correct=int(np.sum(selected&(dot>1e-12))),requested_direction_wrong=int(np.sum(selected&(dot < -1e-12))),requested_direction_unchanged=int(np.sum(selected&(np.abs(dot)<=1e-12))),
                CupPear_contrast_changed=int(np.sum(mask&(np.abs(delta)>1e-12))),CupPear_contrast_delta_Hz=statistics(delta[mask]),
                original_CupPear_contrast_Hz=statistics(b[mask]),candidate_CupPear_contrast_Hz=statistics(a[mask]),
                pair_order_flips=int(np.sum(mask&((b>1e-12)&(a < -1e-12)|(b < -1e-12)&(a>1e-12)))),
                unique_global_input_leader_changes=int(np.sum(mask&(wa!=wb))),
                original_input_leaders={str(c):int(np.sum(mask&(wb==c))) for c in range(-1,4)},
                candidate_input_leaders={str(c):int(np.sum(mask&(wa==c))) for c in range(-1,4)},
                nonpair_input_max_abs_delta_Hz=float(nonpair.max()) if nonpair.size else 0.,
                total_input_delta_Hz=statistics((after-before).sum(axis=1)[mask]))
        return result
    old=np.asarray(original,dtype=float)*gain;new=np.asarray(candidate,dtype=float)*gain
    # Mean delivered Hz, with exact old/new tick-dose compensation.
    before6=(old[:,:6]*old_width[None,:6,None]).sum(axis=1)/new_width[:6].sum()
    after6=(new[:,:6]*old_width[None,:6,None]).sum(axis=1)/new_width[:6].sum()
    beforeall=(old*old_width[None,:,None]).sum(axis=1)/new_width.sum()
    afterall=(new*old_width[None,:,None]).sum(axis=1)/new_width.sum()
    prefix_before=[];prefix_after=[];prefixids=[];missing=0
    starts=np.rint(np.linspace(0,5000,31))[:-1]
    for row in rows:
        if row['choice']<0 or row['L_s'] is None:missing+=1;continue
        i=row['index'];stop=round(float(row['L_s'])*10000)
        available=np.clip(stop-starts,0,new_width);denominator=float(available.sum())
        assert denominator>0
        dose=available*(old_width/new_width)
        prefix_before.append((old[i]*dose[:,None]).sum(axis=0)/denominator)
        prefix_after.append((new[i]*dose[:,None]).sum(axis=0)/denominator);prefixids.append(i)
    prefix_before=np.asarray(prefix_before);prefix_after=np.asarray(prefix_after)
    # All original-image human transfer targets are retained, including zero rows.
    return dict(clock='L_s measured since50ms sensory onset. Prefix weights use exact compressed0..500ms relative ticks and old/new expected-event dose ratios.',
        units='Mean physically scheduled Poisson Hz; not realized currents/spikes or hypothetical native decisions.',
        first6_bins=summarize(before6,after6,np.arange(720),y),full30_bins=summarize(beforeall,afterall,np.arange(720),y),
        fixed_reference_predecision_prefix=summarize(prefix_before,prefix_after,prefixids,y[np.array(prefixids)]),
        omitted_undefined_reference_prefixes=missing,defined_prefixes=len(prefixids),
        reference_clocks_are_not_candidate_decision_times=True,
        nonpair_head_columns_unchanged=True,
        action_is_shared_across_all_images_and_bins=True,
        no_amplitude_window_regularization_or_weights_changed=True,native_choice_prediction=False)


def main():
    output=IND/'W0_CupPear_direction_independent_review_02.json';failure=IND/'W0_CupPear_direction_independent_review_02_failure.json'
    assert not output.exists() and not failure.exists()
    def guard(event,args):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('Independent reviewer forbids network')
    sys.addaudithook(guard);start,cpu=time.monotonic(),time.process_time()
    try:
        with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'),threadpool_limits(limits=1):result=review()
        result.update(schema='independent_W0_CupPear_saved_direction_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),verification_process_seconds=time.process_time()-cpu,verification_wall_seconds=time.monotonic()-start,maximum_single_thread_workers=2)
        with output.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps(dict(review=pin(output),gate=result['registered_proxy_gate_passed'],folds=result['qualified_source_folds'],MSE_gain_percent=result['proxy_MSE_improvement_vs_trainmean_percent'],bounds=result['bounds'],accepted=False)))
    except BaseException as error:
        with failure.open('x',encoding='utf8',newline='\n') as f:json.dump(dict(status='independent_review_failed',source=pin(__file__),error=repr(error),new_fits=0,new_native_runs=0,verification_process_seconds=time.process_time()-cpu),f,indent=2)
        raise

if __name__=='__main__':main()
