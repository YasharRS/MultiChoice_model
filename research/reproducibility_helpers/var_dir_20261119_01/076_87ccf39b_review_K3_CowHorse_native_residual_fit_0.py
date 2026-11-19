"""Rebuild targets, partitions and every saved Ridge fit without refitting."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True

def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def checked(receipt):
    actual=pin(receipt['path']);assert all(actual[k]==v for k,v in receipt.items()),receipt['path']
    return read(receipt['path'])
def score(y,p):return dict(MSE=float(((y-p)**2).mean()),MAE=float(abs(y-p).mean()))

def main(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        report=checked(reg['fit_report']);fitreg=checked(report['registration'])
        assert report['status']=='completed' and report['new_fits']==6 and report['grouped_proxy_qualified']
        assert report['fixed_b']==[-1.,0.,1.] and report['early_bins']==6 and not report['accepted']
        native=checked(report['native_review']);bank=checked(native['verified_bank']);target=checked(bank['target'])
        assert native['physical_parameters_by_role']['reference']['excitatory_tau_ms']==24.
        assert native['global_sensory_gains_by_role']['reference']==1.
        assert native['reference']['J']==1.205693777724774 and target['observations']==10785
        rows=checked(next(v['endpoints'] for v in bank['records'] if v['role']=='reference'))
        manifest=checked(report['base_input_manifest']);replay=checked(manifest['pins']['replay'])['tasks'][0]
        phi=np.load(replay['feature_array']['path'],allow_pickle=False)
        weights=np.load(manifest['payloads']['candidate_shared_head']['path'],allow_pickle=False)
        frozen=np.load(manifest['payloads']['candidate_DATA_evidence']['path'],allow_pickle=False)
        samples=checked(manifest['pins']['feature_plan'])['features']['samples']
        assert phi.shape==(540,30,256) and weights.shape==(256,3)
        human=np.zeros((540,3),dtype=np.int64);seen=set();people=set()
        with Path(target['input_pins']['dataset']['path']).open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                i=int(row['vision_sample_index']);p=row['subject_id'];choice=int(row['choice_vision'])
                assert i in range(540) and (i,p) not in seen and choice in range(3)
                assert [row['source_id'],float(row['noise_level']),int(row['true_label_vision'])]==target['image_metadata'][str(i)]
                assert row['valid_choice']==row['valid_DT']=='True'
                seen.add((i,p));people.add(p);human[i,choice]+=1
        assert len(seen)==10785 and len(people)==20 and set(human.sum(1))=={19,20}
        native_signed=np.zeros(540);seen_native=set()
        for row in rows:
            i=row['index'];assert i not in seen_native and row['repeat']==0
            assert [row['source_id'],row['noise_level'],row['label']]==target['image_metadata'][str(i)]
            assert row['choice'] in [-1,0,1,2]
            if row['choice']==-1:assert row['tie']!=row['timeout']
            else:assert not row['tie'] and not row['timeout']
            native_signed[i]=int(row['choice']==2)-int(row['choice']==0);seen_native.add(i)
        assert len(seen_native)==540
        y=(human[:,2]-human[:,0])/human.sum(1)-native_signed
        saved=np.load(report['private_fit_replay']['path'],allow_pickle=False)
        assert np.array_equal(saved['residual'],y)
        assert np.linalg.matrix_rank(weights)==3
        q,_=np.linalg.qr(weights,mode='reduced')
        early=phi[:,:6].sum(1)/6
        x=early-(early@q)@q.T
        protocol=checked(fitreg['protocol'])['tasks']['3class']['folds']['source']
        sources=np.array([v['source_id'] for v in samples]);assert len(set(sources))==108
        assert set(collections.Counter(sources).values())=={5}
        fold_id=np.full(540,-1,dtype=int);expected_prediction=np.full(540,np.nan);expected_intercept=np.full(540,np.nan)
        verified=[]
        for n,fold in enumerate(sorted(protocol,key=lambda v:v['fold'])):
            train=np.isin(sources,fold['train_ids']);held=np.isin(sources,fold['validation_ids'])
            assert not (train&held).any() and (train|held).all() and (fold_id[held]==-1).all()
            fold_id[held]=fold['fold'];coef=saved['coefficients'][n]
            gram=x[train].T@x[train];strength=float(np.trace(gram)/256);rhs=x[train].T@y[train]
            residual=gram@coef+strength*coef-rhs
            assert np.max(abs(residual))<=1e-8*max(1.,np.max(abs(rhs)))
            expected_prediction[held]=x[held]@coef;expected_intercept[held]=y[train].mean()
            producer=next(v for v in report['folds'] if v['fold']==fold['fold'])
            assert math.isclose(producer['ridge_strength'],strength,rel_tol=0,abs_tol=1e-12)
            for key,value in score(y[held],expected_prediction[held]).items():
                assert math.isclose(producer['held'][key],value,rel_tol=0,abs_tol=1e-12)
            verified.append(dict(fold=fold['fold'],train_images=int(train.sum()),held_images=int(held.sum()),
                                 ridge_strength=strength,normal_residual_inf=float(np.max(abs(residual)))))
        assert np.array_equal(fold_id,saved['folds']) and (fold_id>=0).all()
        assert np.allclose(expected_prediction,saved['prediction'],rtol=0,atol=1e-12)
        assert np.allclose(expected_intercept,saved['intercept'],rtol=0,atol=1e-12)
        metrics=dict(direction=score(y,expected_prediction),null=score(y,np.zeros(540)),intercept_only=score(y,expected_intercept))
        for name,values in metrics.items():
            for key,value in values.items():assert math.isclose(report['conditional_grouped_association'][name][key],value,rel_tol=0,abs_tol=1e-12)
        assert metrics['direction']['MSE']+1e-12<min(metrics['null']['MSE'],metrics['intercept_only']['MSE'])
        final=np.load(report['private_final_fit_replay']['path'],allow_pickle=False)
        coef=final['unprojected_coef'];gram=x.T@x;strength=float(np.trace(gram)/256);rhs=x.T@y
        final_residual=gram@coef+strength*coef-rhs
        assert np.max(abs(final_residual))<=1e-8*max(1.,np.max(abs(rhs)))
        projected=coef-q@(q.T@coef);b=np.array([-1.,0.,1.]);original=phi@weights
        limits=[.05*float(np.max(abs(original[:,:6]))),.05*float(np.max(abs(original)))]
        raw=(phi@projected)[:,:,None]*b
        maxima=[float(np.max(abs(raw[:,:6]))),float(np.max(abs(raw)))]
        scale=min(1.,*(limit/maximum for limit,maximum in zip(limits,maxima)))
        assert math.isclose(report['candidate']['scale'],scale,rel_tol=0,abs_tol=1e-12)
        assert np.allclose(final['a'],scale*projected,rtol=0,atol=1e-12) and np.array_equal(final['b'],b)
        candidate=np.load(report['candidate']['head']['path'],allow_pickle=False)
        assert np.array_equal(candidate,weights+final['a'][:,None]*b) and np.array_equal(candidate[:,1],weights[:,1])
        action=phi@candidate-original;action_maxima=[float(np.max(abs(action[:,:6]))),float(np.max(abs(action)))]
        assert all(a<=limit*(1+1e-10) for a,limit in zip(action_maxima,limits))
        def evidence(z):
            z=np.maximum(z,0.);return .25*z+.75*z.mean(-1,keepdims=True)
        assert np.array_equal(evidence(original),frozen)
        evidence_saved=np.load(report['candidate']['evidence']['path'],allow_pickle=False)
        assert np.array_equal(evidence(phi@candidate),evidence_saved) and np.isfinite(evidence_saved).all() and (evidence_saved>=0).all()
        assert np.array_equal(evidence(np.zeros((1,256))@candidate),np.zeros((1,3)))
        altered=phi[:1].copy();altered[:,6:]=17.
        assert np.array_equal(evidence(altered@candidate)[:,:6],evidence_saved[:1,:6])
        nominal=float(np.max(evidence_saved*np.exp([0.,.05,-.05])))*manifest['identity']['gain_hz']
        assert math.isclose(nominal,report['candidate']['nominal_pre_dose_max_Hz'],rel_tol=0,abs_tol=1e-10)
        result=dict(schema='independent_K3_CowHorse_shared_direction_fit_review_v1',status='passed',
            recorded_at=datetime.now(timezone.utc).isoformat(),registration=pin(registration),source=pin(__file__),fit_report=reg['fit_report'],
            human_rows_rebuilt=10785,people=20,images=540,groups=108,all_noise_siblings_grouped=True,
            normal_equations_replayed=6,folds=verified,final_normal_residual_inf=float(np.max(abs(final_residual))),
            independently_rebuilt_metrics=metrics,relative_MSE_gain_vs_intercept=1-metrics['direction']['MSE']/metrics['intercept_only']['MSE'],
            candidate_head=report['candidate']['head'],candidate_evidence=report['candidate']['evidence'],
            all_540_by_30_by_3_evidence_values_replayed=True,zero_input_exact=True,prefix_causality_checked=True,
            fixed_clean_scale_and_Dog_head_column_preserved=True,ReLU_contrast_can_change_all_class_rates=True,
            same_cohort_conditional_association_only=True,native_improvement_verified=False,
            next_step='Prepare one immutable full native paired comparison on unchanged tau24/gain1; no native acceptance from Ridge proxy.',
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,final_identity_locked=False)
        out=Path(reg['output']);out.mkdir(exist_ok=False)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),normal_equations_replayed=6,native_improvement_verified=False)))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True);main(parser.parse_args().registration)
