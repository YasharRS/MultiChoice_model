"""Inspect fixed new evidence action without changing or fitting any weights."""
import hashlib,io,json,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(p):
    assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def run(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for v in reg['pins']:assert pin(v['path'])['sha256']==v['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        review=checked(reg['independent_fit_review']);assert review['status']=='passed' and review['qualified']
        report=checked(review['producer_report']);fitreg=checked(report['registration']);replay=checked(fitreg['inputs']['replay']);record=next(x for x in replay['tasks'] if x['task']=='4class')
        samples=checked(record['feature_plan'])['features']['samples']
        with zipfile.ZipFile(record['capsule']['path']) as z:raw=z.read('final_wang_frozen_inputs/evidence.npz')
        assert hashlib.sha256(raw).hexdigest()==record['original_evidence_sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:old=np.array(z['input_evidence']);index=np.array(z['index']);gain=float(z['gain_hz'])
        head=report['candidate_head'];evidence=report['candidate_evidence'];private=report['private_fit']
        for p in [head,evidence,private]:assert pin(p['path'])==p
        new=np.load(evidence['path'],allow_pickle=False);w=np.load(head['path'],allow_pickle=False)
        with np.load(private['path'],allow_pickle=False) as z:human=np.array(z['human']);native=np.array(z['native']);y=np.array(z['y']);a=np.array(z['final_direction']);base=np.array(z['original_head'])
        assert old.shape==new.shape==(720,30,4) and np.array_equal(index,np.arange(720)) and len(samples)==720
        assert np.isfinite(new).all() and new.min()>=0 and gain==record['gain_hz'] and record['contrast']==1.
        assert np.array_equal(np.zeros((1,256))@w,np.zeros((1,4)))
        # W'-W can round differently from the stored update, so authenticate the
        # construction itself rather than asserting subtraction equality.
        assert np.array_equal(w,base+a[:,None]*np.array([-1.,3.,-1.,-1.]))
        early_old=old[:,:6].mean(1);early_new=new[:,:6].mean(1);delta=early_new-early_old
        b=np.array([-1.,3.,-1.,-1.]);signed_delta=delta@b
        early_mass_old=early_old.sum(1);early_mass_new=early_new.sum(1)
        leaders_old=early_old.argmax(1);leaders_new=early_new.argmax(1);changed=leaders_old!=leaders_new
        ids=np.arange(720);agreement_delta=human[ids,leaders_new]-human[ids,leaders_old]
        helpful=changed&(agreement_delta>1e-12);harmful=changed&(agreement_delta< -1e-12)
        aligned=(signed_delta*y)>0
        width=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
        maxprob=float(np.max(new*gain*width[None,:,None])*.0001);assert maxprob<1
        cells=[]
        for c in range(4):
            for noise in sorted({s['noise_level'] for s in samples}):
                mask=np.array([s['label']==c and s['noise_level']==noise for s in samples]);assert mask.sum()==36
                cells.append(dict(label=c,noise_level=noise,images=int(mask.sum()),
                    mean_early_rate_Hz_old=(early_old[mask].mean(0)*gain).tolist(),mean_early_rate_Hz_new=(early_new[mask].mean(0)*gain).tolist(),
                    early_leader_flips=int(changed[mask].sum()),toward_human_fraction_flips=int(helpful[mask].sum()),away_from_human_fraction_flips=int(harmful[mask].sum()),
                    old_Cow_early_leaders=int((leaders_old[mask]==1).sum()),new_Cow_early_leaders=int((leaders_new[mask]==1).sum())))
        result=dict(schema='independent_W0_CowRest_frozen_input_action_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(registration),independent_fit_review=reg['independent_fit_review'],
            all_images=720,candidate_head=head,candidate_evidence=evidence,base_head=record['head'],basis=record['basis'],
            SNN_RFF_basis_q95_original_neural_parameters_unchanged=True,global_gain_and_contrast_unchanged=True,
            raw_nonnegative_evidence_and_exact_zero_preserved=True,maximum_scheduled_step_probability=maxprob,
            sensory_total_mass_not_claimed_preserved=True,
            mean_early_total_mass_relative_change=float((early_mass_new.sum()-early_mass_old.sum())/early_mass_old.sum()),
            mean_early_Cow_Hz_change=float(np.mean(delta[:,1])*gain),
            nonzero_residual_images=int((y!=0).sum()),signed_evidence_change_aligned_with_actual_choice_residual=int(aligned.sum()),
            early_leader_flips=int(changed.sum()),toward_human_fraction_flips=int(helpful.sum()),away_from_human_fraction_flips=int(harmful.sum()),
            no_early_leader_flip_does_not_prove_native_no_effect=True,cells=cells,
            input_argmax_is_not_Wang_choice=True,no_native_fit_or_DT_improvement_claimed=True,
            change_is_shared_weights_not_per_image_input_parameters=True,
            CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
    output=Path(reg['output']);output.mkdir(exist_ok=False)
    with (output/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(output/'report.json'),status='passed',early_leader_flips=result['early_leader_flips'],toward=result['toward_human_fraction_flips'],away=result['away_from_human_fraction_flips'])))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
