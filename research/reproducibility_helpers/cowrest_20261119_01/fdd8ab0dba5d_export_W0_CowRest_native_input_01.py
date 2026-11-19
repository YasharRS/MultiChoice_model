"""Export only one reviewed shared head and its model-derived sensory evidence."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,io,json,shutil,time,zipfile
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(v):
    assert pin(v['path'])['sha256']==v['sha256'];return read(v['path'])
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def run(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for v in reg['pins']:assert pin(v['path'])['sha256']==v['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from tools import shared_W0_CowRest_input as contract
        from tools.shared_W0_CowRest_wang_native import SUPERVISION
        review=checked(reg['independent_fit_review']);action=checked(reg['input_action_review'])
        assert review['status']==action['status']=='passed' and review['qualified'] and review['qualified_folds']==5
        fit=checked(review['producer_report']);fitreg=checked(fit['registration']);inputs=fitreg['inputs']
        record=next(x for x in checked(inputs['replay'])['tasks'] if x['task']=='4class')
        prepared=checked(inputs['prepared']);lockpin=prepared['tasks']['4class']['reference_lock'];lock=checked(lockpin);baseline=checked(lock['native_bank'])
        out=Path(reg['output']);out.mkdir(exist_ok=False)
        with zipfile.ZipFile(record['capsule']['path']) as z:technical=z.read('final_wang_frozen_inputs/evidence.npz')
        assert hashlib.sha256(technical).hexdigest()==record['original_evidence_sha256']
        with (out/'original_technical_evidence.npz').open('xb') as f:f.write(technical)
        for old,name in [(fit['candidate_head'],'candidate_shared_head.npy'),(fit['candidate_evidence'],'candidate_DATA_evidence.npy')]:
            shutil.copyfile(old['path'],out/name);assert pin(out/name)['sha256']==old['sha256']
        with np.load(fit['private_fit']['path'],allow_pickle=False) as z:a=np.array(z['final_direction'])
        direction=put(out/'direction_weights.json',dict(schema='one_shared_W0_CowRest_bounded_native_residual_weights_v1',a=a.tolist(),b=[-1.,3.,-1.,-1.],
            method=fitreg['method'],base_head=record['head'],basis=record['basis'],feature_array=record['feature_array'],bounds=fit['bounds'],
            human_supervision='same-cohort full DT3 behavioral-minus-actual-R3 residual',no_image_specific_weights=True,accepted=False))
        head=np.load(out/'candidate_shared_head.npy',allow_pickle=False);candidate=np.load(out/'candidate_DATA_evidence.npy',allow_pickle=False)
        with np.load(io.BytesIO(technical),allow_pickle=False) as z:index=np.array(z['index']);gain=float(z['gain_hz'])
        payloads={key:pin(out/name) for key,name in [('original_technical_evidence','original_technical_evidence.npz'),('candidate_DATA_evidence','candidate_DATA_evidence.npy'),('candidate_shared_head','candidate_shared_head.npy')]}
        identity=dict(schema='prospective_shared_W0_CowRest_rank_one_native_input_identity_v1',task='4class',base_head=record['head']['sha256'],basis=record['basis']['sha256'],
            feature_array=record['feature_array']['sha256'],direction=direction['sha256'],candidate_head=payloads['candidate_shared_head']['sha256'],candidate_evidence=payloads['candidate_DATA_evidence']['sha256'],
            original_technical_evidence=record['original_evidence_sha256'],candidate_evidence_canonical_float64_C_order_sha256=hashlib.sha256(candidate.tobytes()).hexdigest(),
            candidate_head_canonical_float64_C_order_sha256=hashlib.sha256(head.tobytes()).hexdigest(),original_index_canonical_int64_sha256=hashlib.sha256(index.tobytes()).hexdigest(),
            paired_plan=baseline['paired_plan']['sha256'],class_gain_spec=dict(schema='filtered_wang_post_frozen_class_scaling_v1',stage='post_frozen_nonnegative_evidence_class_scaling',coordinates=[0.,0.,0.],class_log_gains=[0.,0.,0.,-0.],multipliers=[1.,1.,1.,1.],dependent='-sum(v)',controls='unchanged_nominal_evidence',anchors='unchanged_zero_vector',global_gain_fixed=True,clean_train_q95_fixed=True,image_or_noise_normalization=False),
            intrinsic_parameters=lock['intrinsic_parameters'],geometry=lock['geometry'],native_protocol=lock['native_protocol'],static_q95=record['static_q95'],global_gain=8.,gain_hz=gain,contrast=1.,DT_slope=1.,DT_offset_s=lock['DT_offset_s'],**SUPERVISION)
        from tools.filtered_wang_native import zero_gain_spec
        assert identity['class_gain_spec']==zero_gain_spec(4)
        pins=dict(independent_fit_review=reg['independent_fit_review'],input_action_review=reg['input_action_review'],fit_report=review['producer_report'],direction=direction,
            base_head=record['head'],basis=record['basis'],feature_array=record['feature_array'],feature_plan=record['feature_plan'],original_capsule=record['capsule'],
            reference_lock=lockpin,paired_plan=baseline['paired_plan'],prepared=inputs['prepared'],reference_R3_bank=inputs['native_bank'],reference_R3_review=inputs['independent_native_review'])
        m=dict(schema='local_shared_W0_CowRest_native_input_export_v1',recorded_at=datetime.now(timezone.utc).isoformat(),identity=identity,
            input_identity_sha256=contract.digest(contract.encoded(identity)),payloads=payloads,pins=pins,full_schedule_domain=contract.domain(candidate,gain),
            candidate_stage='after_ReLU_before_fixed_zero_class_gains',raw_human_rows_or_targets_exported=False,per_image_fitted_parameters=False,
            original_technical_tensor_byte_exact=True,reference_phi_weight_reconstruction_tolerance=1e-12,reference_is_not_recomputed=True,accepted=False)
        exported=put(out/'export_manifest.json',m);contract.load_export(out/'export_manifest.json')
        result=dict(schema='W0_CowRest_model_only_export_receipt_v1',status='passed',registration=pin(registration),export_manifest=exported,
            full720_shared_head_and_input_reconstruction=True,new_raw_human_or_target_upload=False,original_reference_evidence_byte_exact=True,
            CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
        print(json.dumps(dict(report=put(out/'report.json',result),export_manifest=exported)))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
