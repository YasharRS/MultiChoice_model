"""One frozen-direction, pair-mass-conserving link control. No new fit/grid."""
import argparse,hashlib,importlib.util,json,math,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
import numpy as np

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def conserve_pair(base,phi,a):
    base,phi,a=map(np.asarray,(base,phi,a))
    if base.dtype!=np.float64 or phi.dtype!=np.float64 or a.dtype!=np.float64 or base.shape[:-1]!=phi.shape[:-1] or base.shape[-1]!=4 or phi.shape[-1]!=len(a):raise ValueError('Exact float64 aligned evidence/features/vector required')
    if not(np.isfinite(base).all() and np.isfinite(phi).all() and np.isfinite(a).all()) or np.min(base)<0:raise ValueError('Finite nonnegative input required')
    action=np.clip(phi@a,-base[...,2],base[...,3])
    out=base.copy();out[...,2]+=action;out[...,3]-=action
    return out,action
def winners(array):
    maximum=array.max(axis=1);value=np.argmax(array,axis=1)
    value[np.sum(np.abs(array-maximum[:,None])<=1e-12,axis=1)!=1]=-1
    return value
def main(regpath):
    reg=read(regpath);assert reg['method']['fit_existing_weights_again'] is False and pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        source=reg['verified_intake_source']['path'];spec=importlib.util.spec_from_file_location('_old_W0_intake_only_no_fits',source);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        priorreg=checked(reg['prior_registration']);data=old.intake(priorreg)
        direction=checked(reg['frozen_direction']);previous=checked(reg['prior_independent_review'])
        assert previous['status']=='passed' and previous['qualified_source_folds']==4
        a=np.asarray(direction['a'],dtype=np.float64);phi=data['phi'];base=data['original'];assert phi.shape==(720,30,256) and base.shape==(720,30,4)
        candidate,action=conserve_pair(base,phi,a)
        assert np.array_equal(candidate[...,:2],base[...,:2])
        pair_error=float(np.max(np.abs(candidate[...,2:].sum(axis=-1)-base[...,2:].sum(axis=-1))))
        total_error=float(np.max(np.abs(candidate.sum(axis=-1)-base.sum(axis=-1))))
        assert pair_error<=1e-12 and total_error<=1e-12 and np.min(candidate)>=0 and np.isfinite(candidate).all()
        assert np.max(np.abs(action))<=direction['bound']['whole_action_actual']+1e-12
        # A scalar transfer cannot create either option when no pair evidence exists.
        empty=np.zeros((30,4));empty_phi=np.ones((30,256))
        zero,_=conserve_pair(empty,empty_phi,a);assert np.array_equal(zero,empty)
        changed_phi=np.array(phi[:2],copy=True);changed_base=np.array(base[:2],copy=True)
        changed_phi[:,10:]+=1.;changed_base[:,10:]+=.1
        causal,_=conserve_pair(changed_base,changed_phi,a);assert np.array_equal(causal[:,:10],candidate[:2,:10])
        widths0=np.diff(np.rint(np.linspace(500,10500,31)));widths1=np.diff(np.rint(np.linspace(500,5500,31)))
        gain=data['gain'];scheduled=candidate*gain*(widths0/widths1)[None,:,None]
        assert float(scheduled.max())*.0001<1.
        before=(base[:,:6]*widths0[None,:6,None]).sum(axis=1)*gain/widths1[:6].sum()
        after=(candidate[:,:6]*widths0[None,:6,None]).sum(axis=1)*gain/widths1[:6].sum()
        wb,wa=winners(before),winners(after);y=data['y'];samples=data['target']['image_metadata']
        labels=np.asarray([samples[str(i)][2] for i in range(720)]);noise=np.asarray([samples[str(i)][1] for i in range(720)])
        requested=y!=0;focal=requested&np.isin(labels,[2,3])&np.isclose(noise,.92)
        recipients=np.where(y>0,2,np.where(y<0,3,-1))
        useful=focal&(wa==recipients)&(wb!=recipients)
        delta=(after[:,2]-after[:,3])-(before[:,2]-before[:,3]);dot=y*delta
        correct=int(np.sum(requested&(dot>1e-12)));wrong=int(np.sum(requested&(dot < -1e-12)))
        cow_before=int(np.sum(wb==1));cow_after=int(np.sum(wa==1))
        original_cow=previous['deployed_action_witnesses']['first6_bins']['all']['original_input_leaders']['1']
        assert cow_before==original_cow
        opportunity=cow_after<=cow_before and int(useful.sum())>=1 and correct>wrong
        out=Path(reg['output']);out.mkdir()
        with (out/'candidate_conserved_evidence.npy').open('xb') as f:np.save(f,candidate,allow_pickle=False)
        result=dict(schema='frozen_W0_CupPear_conserved_link_control_v1',status='opportunity_screen_passed_not_native_validated' if opportunity else 'closed_negative_for_this_frozen_direction_and_link',
            registration=pin(regpath),source=pin(__file__),created_at=datetime.now(timezone.utc).isoformat(),method=reg['method'],
            prior_five_fold_association_still_only_a_proxy=True,old_weights_refit=False,full_images=720,human_rows=14324,
            all720_including_zero_targets_retained=True,zero_targets=int(np.sum(y==0)),maximum_pair_mass_error=pair_error,maximum_total_mass_error=total_error,
            Car_Cow_input_arrays_byte_exact=True,empty_pair_creates_no_extra_input=True,pointwise_causality_verified=True,
            static_clean_TRAIN_q95_unchanged=data['record']['static_q95'],native_gain_hz_unchanged=gain,
            maximum_scheduled_rate_Hz=float(scheduled.max()),maximum_dt_times_Hz=float(scheduled.max()*.0001),
            early_Cow_input_leaders=dict(reference=cow_before,conserved_link=cow_after),
            early_requested_transfer_direction=dict(correct=correct,wrong=wrong,unchanged=int(np.sum(requested&(np.abs(dot)<=1e-12)))),
            focal_CupPear92_requested_images=int(focal.sum()),focal_new_input_leaders_toward_needed_human_option=int(useful.sum()),
            early_all_input_leader_changes=int(np.sum(wa!=wb)),
            opportunity_screen_passed=bool(opportunity),candidate_evidence=pin(out/'candidate_conserved_evidence.npy'),
            scope='New feature-dependent conservative post-ReLU link, with the same frozen a. Distinct from old static4x4class mixing and the pre-ReLU additive head; not a new fit or a model-accuracy measurement.',
            next_step='Independent review and a truthful native adapter before any GPU promotion.' if opportunity else 'Preserve this control and do not sweep amplitudes/windows or submit this negative link. No conclusion that all possible feature links are impossible.',
            native_accuracy_or_cost_predicted=False,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),opportunity=bool(opportunity),cow_before=cow_before,cow_after=cow_after,focal_useful_leaders=int(useful.sum()),CPU_seconds=result['process_CPU_seconds'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
