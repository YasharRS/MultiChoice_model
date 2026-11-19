"""Prepare one preregistered full native lower-dose pair; no API or simulation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import prepare_shared_half_globalgain as builder, shared_half_globalgain_native as native


def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return pin(path)


def run(regpath):
    reg=json.loads(regpath.read_bytes());assert pin(__file__)['sha256']==reg['source']['sha256']
    cpu,wall=time.process_time(),time.monotonic()
    parent=json.loads((B/'work/K3_CowDog24_probe_preparation_01/study_registration_02.json').read_bytes())
    proposal=R/'research/K3_GLOBAL_SENSORY_GAIN_PROPOSAL_20261119.json'
    assert pin(proposal)['sha256']==native.PROPOSAL_SHA256
    study={k:v for k,v in parent.items() if k not in (
        'technical_retry','cause_verified_before_retry','exact_failed_attempt_class_gain_values_preserved',
        'companion_negative_native_review','scalar_rate_encoding')}
    study.update(schema='fixed_half_K3_globalgain_native_study_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),correction_proposal=pin(proposal),
        class_gain_spec_by_role=native.class_gain_specs(),global_sensory_gain_by_role=native.global_gains(),
        parameters_by_role=native.parameters_by_role(),
        first_native_comparison=dict(expected_owner='yasharkhiabanian',task='3class',full_images=540,
            actual_paths=1080,repeats=[0],seed=2026110201,
            role_inputs='Frozen same half-head DATA and relative class gains; candidate global gain.5 before class scaling. Expected sensory dose and natural event variance both change.',
            technical_anchor='Unchanged original capsule theta0 and zero class gains, original raster/count replay on both distinct T4.',
            controls='Unchanged nominal native constructor and original technical physics; separately require all27x13actual reference arrays to replay exact tau24 R0.'),
        supervision_scope='One global DATA-input strength identification point after two negative static class-strength directions. No new weight learning, optimizer convergence or improvement claim.',
        comparisons=['Fresh paired tau24 global1 reference','Frozen same-half tau20 R0','Original neutral R0'],
        effective_gain_identity='Canonical input identity remains the unchanged base tensor/clock/q95/gain. The separately registered global multiplier is mandatory in the full request, physical IDs, per-path metadata and collector replay.',
        dose_clock_clarification='The exact intervention is0.5 times every current DATA rate, not an assertion of exact binwise original Hz: integer timestep bin widths make current preserve-dose ratios slightly different from2.',
        previous_negative_CowHorse=pin(O/'K3_gain24_independent_review_01/report.json'),
        previous_negative_CowDog=pin(O/'K3_cowdog24p_independent_review_01/report.json'),
        cached_scope_audit=pin(O/'K3_global_gain_scope_01/report.json'),technical_retry=False,
        reference_replay_scope='27batches x13physicalarrays identical to prior measured tau24 reference; DATA per-neuron rasters not claimed; original technical spike rasters required.',
        parameter_grid=False,remote_submissions=0,accepted=False)
    study_pin=put(P/'study_registration_01.json',study)
    args=SimpleNamespace(prepared=O/'prepared.json',study=Path(study_pin['path']),
        input_manifest=O/'shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json',
        private_input=B/'work/K3_half_timing_native_preparation_01/YPK_cached_private_input_route_01.json',
        base_repo=R.parent/'Multichoice_goal38_approved_c119e37',output=B/'work/K3_global_gain_R1_01',
        half_support=I/'half_rank_one_preparation_01/half_rank_one_support_01.py',
        active_deployment=[B/'work/W0_sensory_variance_R1_02/yasharkhiabanian/w0-sensory-var-c9696d31eb2b/deployment.json'])
    result=builder.prepare(args)
    receipt=put(P/'preparation_receipt_01.json',dict(schema='one_K3_global_gain_packet_preparation_v1',
        study=study_pin,result=result,process_CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,remote_submissions=0,accepted=False))
    out=Path(reg['output']);out.mkdir()
    report=put(out/'report.json',dict(schema='registered_K3_global_gain_local_packet_preparation_v1',
        status='passed_local_packet_pending_independent_review',source=pin(__file__),registration=pin(regpath),
        receipt=receipt,deployment=result['deployment'],new_native_DATA_paths=0,
        new_frozen_INPUT_array_unchanged=True,no_new_fits=True,no_API=True,no_new_native_run=True,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,accepted=False))
    print(json.dumps(dict(report=report,deployment=result['deployment'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
