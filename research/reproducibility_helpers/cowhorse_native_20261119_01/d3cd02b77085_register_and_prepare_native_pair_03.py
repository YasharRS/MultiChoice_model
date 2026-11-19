"""Prepare one complete two-head native packet, without network or simulation."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
from types import SimpleNamespace
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
from tools import prepare_shared_K3_cowhorse_pair as builder,shared_K3_cowhorse_pair_native as native
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(path)
def run(registration):
    reg=read(registration);assert pin(__file__)==reg['source']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    cpu,wall=time.process_time(),time.monotonic()
    parent=read(B/'work/K3_global_gain_01/study_registration_01.json')
    proposal=P/'native_study_01.json';assert pin(proposal)['sha256']==native.PROPOSAL_SHA256
    pair=O/'K3_CowHorse_pair_input_export_01/export_manifest.json'
    study=dict(schema='shared_K3_cowhorse_pair_native_study_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        correction_proposal=pin(proposal),correction_input_manifest=pin(pair),
        correction_input_identity=native.correction_identity(),canonical_base_diagnostic=parent['local_diagnostic'],
        parent_R3_independent_review=parent['parent_R3_independent_review'],
        timing_independent_review=parent['timing_independent_review'],
        parent_tau24_independent_review=parent['parent_tau24_independent_review'],
        research_head_qualified=False,parameters_by_role=native.parameters_by_role(),
        class_gain_spec_by_role=native.class_gain_specs(),global_sensory_gain_by_role=native.global_gains(),
        first_native_comparison=dict(expected_owner='yasharkhiabanian',task='3class',images_per_role=540,
            actual_paths=1080,repeat_ids=[0],masterseed=2026110201,
            role_inputs='Reference is frozen half-head; candidate is its one independently reviewed feature-dependent Cow-Horse correction. Both tauE24 and globalDATAgain1.',
            controls='Original full/masked raster anchors and nominal constructors stay unchanged; all351 actual reference arrays must match.'),
        supervision='Explicit human-supervised shared weights; same developed DT3 cohort. No per-image parameters or native improvement claimed.',
        metadata='input_identity authenticates the canonical half-head only; correction_input_identity and full physical/request IDs bind the two actual distinct heads.',
        previous_negative_native_review=pin(O/'K3_global_gain_independent_review_01/report.json'),
        new_CPU_fit_review=pin(O/'K3_CowHorse_shared_direction_independent_review_01/report.json'),
        prior_costs=pin(R/'research/reviews/var_dir_20261119_01/measured_costs.json'),
        parameter_grid=False,technical_retry=False,remote_submissions=0,accepted=False)
    studypin=put(P/'native_execution_study_03.json',study)
    args=SimpleNamespace(prepared=O/'prepared.json',study=Path(studypin['path']),
        input_manifest=O/'shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json',
        pair_input_manifest=pair,
        private_input=B/'work/K3_half_timing_native_preparation_01/YPK_cached_private_input_route_01.json',
        base_repo=R.parent/'Multichoice_goal38_approved_c119e37',output=B/'work/K3_CowHorse_feature_R1_03',
        half_support=I/'half_rank_one_preparation_01/half_rank_one_support_01.py',active_deployment=[])
    result=builder.prepare(args)
    receipt=put(P/'native_preparation_receipt_03.json',dict(schema='K3_CowHorse_pair_local_preparation_v1',
        study=studypin,result=result,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
        native_submissions=0,accepted=False))
    out=Path(reg['output']);out.mkdir(exist_ok=False)
    report=put(out/'report.json',dict(schema='registered_K3_CowHorse_pair_local_packet_preparation_v1',
        status='passed_local_packet_pending_independent_review',source=pin(__file__),registration=pin(registration),
        receipt=receipt,deployment=result['deployment'],new_native_DATA_paths=0,
        two_different_effective_heads_explicitly_registered=True,canonical_base_unchanged=True,
        no_new_fits=True,no_API=True,no_new_native_run=True,process_CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,accepted=False))
    print(json.dumps(dict(report=report,deployment=result['deployment'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
