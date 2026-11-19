"""Prepare one fresh all-image W0 head-only native comparison, without API."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
import argparse,hashlib,json,time
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def run(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        exportpath=O/'W0_CowRest_native_input_export_01/export_manifest.json';export=read(exportpath)
        oldpath=B/'work/W0_sensory_variance_fix_R1_01/yasharkhiabanian/w0-sensory-varfix-fe47294e7cb8/deployment.json';old=read(oldpath)
        cached=read(oldpath.with_name('remote_preflight.json'))['private_inputs']
        capsule=export['pins']['original_capsule'];source=pin(capsule['path'])
        expected=old['original_payload'];assert source['sha256']==expected['sha256'] and source['bytes']==expected['bytes']
        assert cached['readback']==expected and cached['remote']==dict(dataset=old['dataset']['ref'],version=1,is_private=True,pages=1,files=1)
        route=put(P/'cached_owned_private_input_route_02.json',dict(schema='cached_YPK_original_W0_private_v1_route_v1',
            plan=dict(account='yasharkhiabanian',profile='yasharkhiabanian',credential_store='os_keychain',task='4class',private=True,expected_version=1,
                source=source,dataset=old['dataset']['ref'],file=expected),status='verified_private_v1',
            readback=cached['readback'],remote=cached['remote'],prior_verification=pin(oldpath.with_name('remote_preflight.json')),
            cached_readback_only_fresh_readback_required_before_any_submission=True,accepted=False))
        study=put(P/'native_study_02.json',dict(schema='shared_W0_CowRest_connector_native_study_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
            scope='Full DT3+C1 same-cohort native fit; one fixed Cow-versus-rest shared feature direction on original W0.',
            local_diagnostic=dict(direction_sha256=export['identity']['direction'],fit_review=export['pins']['independent_fit_review'],action_review=export['pins']['input_action_review']),
            input_manifest=pin(exportpath),first_native_comparison=dict(expected_owner='yasharkhiabanian',task='4class',images_per_role=720,actual_paths=1440,
                repeat_ids=[0],masterseed=2026110201,batches=72,nominal_controls=4,
                reference='Original byte-exact visual-TRAIN W0 input; actual NMDAg.8705756446119527/tau115, default stored geometry center retained.',
                candidate='One new human-supervised shared Cow-versus-rest correction; every other stimulus, physical, decision and DT-mapping value fixed.'),
            native_target_original_R3=export['pins']['reference_R3_bank'],native_target_original_R3_review=export['pins']['reference_R3_review'],
            required_reference_raw_replay=pin(O/'W0_sensory_variance_fixed_independent_native_review_02/report.json'),
            fresh_CPU_CUDA_cases='Reuse the exact previously validated six W0 physical fixtures including actual retained-reference parameters; no new scientific variance setting.',
            admission='Fresh private source readback, actual quota/occupancy, exact absence and joint storage reserve required before single immutable submission.',
            primary_cost='max(accuracyMAE/.06138055280236431,meanDTMAE_s/.10453799040460847)',
            fixed_DT_slope=1.,fixed_DT_offset_s=.40484409904298024,
            immutable_acceptance='Separate HH accuracy/DT bounds and five raw-choice guards; actual pairedR3 for useful/ambiguous R1, then one final all-imageR10, zeroDATA and post-lockC1 confidence.',
            prior_costs=pin(R/'research/reviews/var_dir_20261119_01/measured_costs.json'),
            proxy_is_not_native_gain=True,per_image_weights=False,parameter_grid=False,technical_retry=False,remote_submissions=0,accepted=False))
        from tools import prepare_shared_W0_CowRest_wang_v2 as builder
        args=SimpleNamespace(base_repo=R.parent/'Multichoice_goal38_approved_c119e37',prepared=O/'prepared.json',study=Path(study['path']),
            input_manifest=exportpath,private_input=Path(route['path']),output=B/'work/W0_CowRest_feature_R1_02',
            active_deployment=[B/'work/K3_CowHorse_feature_R1_03/yasharkhiabanian/t11-cowhorsefeat-a84be87b8581/deployment.json'])
        result=builder.prepare(args)
        output=Path(reg['output']);output.mkdir(exist_ok=False)
        report=dict(schema='registered_W0_CowRest_local_native_packet_preparation_v1',status='prepared_local_pending_independent_full_packet_review',
            source=pin(__file__),registration=pin(registration),study=study,cached_private_route=route,preparation=result,
            deployment=result['deployment'],no_new_fits=True,no_API=True,no_new_native_run=True,
            CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,accepted=False)
        print(json.dumps(dict(report=put(output/'report.json',report),deployment=result['deployment'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
