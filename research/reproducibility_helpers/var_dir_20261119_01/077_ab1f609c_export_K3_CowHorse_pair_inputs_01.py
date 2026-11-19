"""Declare the two different supervised heads without relabeling the base input."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'];return read(receipt['path'])
def main(registration):
    reg=read(registration);assert pin(__file__)==reg['source']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        review=checked(reg['independent_fit_review']);assert review['status']=='passed' and review['normal_equations_replayed']==6
        assert not review['native_improvement_verified'] and not review['accepted']
        fit=checked(review['fit_report']);base=checked(fit['base_input_manifest']);native=checked(fit['native_review'])
        assert native['physical_parameters_by_role']['reference']['excitatory_tau_ms']==24.
        payloads={'reference_head':base['payloads']['candidate_shared_head'],
                  'reference_evidence':base['payloads']['candidate_DATA_evidence'],
                  'candidate_head':fit['candidate']['head'],'candidate_evidence':fit['candidate']['evidence'],
                  'original_technical_evidence':base['payloads']['original_technical_evidence']}
        roles={}
        for role in ('reference','candidate'):
            weights=np.load(payloads[role+'_head']['path'],allow_pickle=False)
            evidence=np.load(payloads[role+'_evidence']['path'],allow_pickle=False)
            assert weights.dtype==evidence.dtype==np.float64 and weights.shape==(256,3) and evidence.shape==(540,30,3)
            assert np.isfinite(weights).all() and np.isfinite(evidence).all() and (evidence>=0).all()
            roles[role]=dict(head_file_sha256=payloads[role+'_head']['sha256'],evidence_file_sha256=payloads[role+'_evidence']['sha256'],
                head_canonical_sha256=hashlib.sha256(weights.tobytes(order='C')).hexdigest(),
                evidence_canonical_sha256=hashlib.sha256(evidence.tobytes(order='C')).hexdigest())
        assert roles['reference']!=roles['candidate']
        identity=dict(schema='two_distinct_human_supervised_K3_CowHorse_input_identities_v1',task='3class',
            roles=roles,canonical_half_base_input_identity=base['input_identity_sha256'],
            basis=base['identity']['basis'],feature_array=base['identity']['feature_array'],
            new_direction_review_sha256=reg['independent_fit_review']['sha256'],
            new_direction_training_scope='Shared rank-one Horse-Cow direction fit to same-cohort human-minus-native choice residuals; no per-image weights.',
            base_training_scope='Previously human-TRAIN-supervised t11 head plus fixed half Dog-Horse rank-one correction; remains exploratory/unqualified.',
            source_capsule_sha256=base['pins']['original_capsule']['sha256'],
            static_q95=base['identity']['static_q95'],gain_hz=base['identity']['gain_hz'],global_gain=16.,global_DATA_multiplier=1.,
            contrast=base['identity']['contrast'],class_log_gains=[0.,.05,-.05],
            intrinsic_parameters=native['physical_parameters_by_role']['reference'],
            geometry=base['identity']['geometry'],native_protocol=base['identity']['native_protocol'],
            DT_slope=1.,DT_offset_s=.59814051609296,
            original_index_order_sha256=base['identity']['original_index_canonical_int64_sha256'],
            original_technical_evidence=payloads['original_technical_evidence']['sha256'])
        encoded=json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        manifest=dict(schema='local_K3_CowHorse_pair_native_input_export_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
            identity=identity,input_pair_identity_sha256=hashlib.sha256(encoded).hexdigest(),payloads=payloads,
            independent_fit_review=reg['independent_fit_review'],source=pin(__file__),
            raw_human_rows_target_counts_or_individuals_in_new_export=False,per_image_fitted_parameters=False,
            nominal_controls_and_technical_anchors_keep_original_inputs=True,physical_native_improvement_verified=False,
            uploads=0,native_submissions=0,accepted=False)
        out=Path(reg['output']);out.mkdir(exist_ok=False)
        with (out/'export_manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(manifest,f,indent=2,allow_nan=False);f.write('\n')
        result=dict(schema='local_K3_CowHorse_pair_input_export_receipt_v1',status='completed',registration=pin(registration),
            export_manifest=pin(out/'export_manifest.json'),reference_and_candidate_head_identities_are_different=True,
            original_half_evidence_not_relabelled_as_new_candidate=True,model_only_payloads=True,
            input_pair_identity_sha256=manifest['input_pair_identity_sha256'],process_CPU_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-wall,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),export_manifest=pin(out/'export_manifest.json'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
