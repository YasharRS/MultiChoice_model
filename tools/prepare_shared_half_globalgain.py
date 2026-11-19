"""Prepare one registered lower-dose global-input test on the tau24 research head."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from tools import prepare_fixed_half_head_timing as previous
from tools import shared_half_globalgain_native as native
from tools import shared_half_globalgain_fixture as fixture
from tools.prepare_shared_K3_half_R3 import support,pin,read,replace
ROOT=Path(__file__).resolve().parents[1]

def builder(half):
    old,source=previous.builder(half)
    for before,after in (
        ('fixed_half_K3_timing_native_study_v1','fixed_half_K3_globalgain_native_study_v1'),
        ('t11-half-time-','t11-globalgain-'),
        ('fixed_half_K3_timing_native_request_v1','fixed_half_K3_globalgain_native_request_v1'),
        ('exploratory_fixed_half_head_E_tau20_to24_R1','exploratory_fixed_half_head_global_sensory_gain_tau24_R1'),
        ('fixed_half_K3_timing_progress_binding_v1','fixed_half_K3_globalgain_progress_binding_v1'),
        ('fixed_half_K3_timing_local_preparation_v1','fixed_half_K3_globalgain_local_preparation_v1'),
        ('fixed_half_head_timing_native.py','shared_half_globalgain_native.py'),
        ('fixed_half_head_timing_fixture.py','shared_half_globalgain_fixture.py'),
        ('fixed_half_head_timing_hosted_entry.py','shared_half_globalgain_hosted_entry.py'),
        ('tools.fixed_half_head_timing_hosted_entry','tools.shared_half_globalgain_hosted_entry')):
        assert before in source,before;source=source.replace(before,after)
    marker='    worker.validate_request(request)\n'
    source=replace(source,marker,
        '    request.update(class_gain_spec_by_role=worker.class_gain_specs(),global_sensory_gain_by_role=worker.global_gains(),\n'
        '        parent_tau24_review_sha256=worker.PARENT_TAU24_REVIEW_SHA256,correction_proposal_sha256=worker.PROPOSAL_SHA256,registered_gain_registry_sha256=worker.REGISTRY_SHA256)\n'+marker)
    marker='    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay('
    source=replace(source,marker,'    overlays["tools/fixed_half_head_timing_fixture.py"]=(local/"fixed_half_head_timing_fixture.py").read_bytes()\n'+marker)
    registry_marker='    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay('
    source=replace(source,registry_marker,'    overlays["tools/registered_cowdog24_gain_contract.py"]=(local/"registered_cowdog24_gain_contract.py").read_bytes()\n'+registry_marker)
    namespace=dict(old.__globals__,__file__=__file__,ROOT=ROOT,worker=native,fixture=fixture,half=half)
    exec(compile(source,__file__+':pinned_globalgain_builder','exec'),namespace)
    return namespace['prepare'],source

def prepare(args):
    import numpy as np
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    study=read(args.study)
    assert study['schema']=='fixed_half_K3_globalgain_native_study_v1' and not study['accepted'] and study['remote_submissions']==0 and study['research_head_qualified'] is False
    proposal_pin=study['correction_proposal'];assert pin(proposal_pin['path'])==proposal_pin and proposal_pin['sha256']==native.PROPOSAL_SHA256
    proposal=read(proposal_pin['path'])
    assert study['parameters_by_role']==native.parameters_by_role() and study['class_gain_spec_by_role']==native.class_gain_specs()
    assert study['parent_tau24_independent_review']['sha256']==native.PARENT_TAU24_REVIEW_SHA256
    for receipt in (study['parent_R3_independent_review'],study['timing_independent_review'],study['parent_tau24_independent_review']):assert pin(receipt['path'])==receipt
    assert proposal['global_sensory_gain_by_role']==native.global_gains() and study['global_sensory_gain_by_role']==native.global_gains()
    actual=native.class_gain_specs()['candidate'];registered=np.asarray(proposal['candidate_log_gains'])
    assert np.max(np.abs(registered-np.asarray(actual['class_log_gains'])))<1e-15
    assert np.array_equal(np.exp(registered),np.asarray(actual['multipliers'])),'Canonical encoding must not change any physical multiplier'
    half=support(args.half_support)
    with numerical_slot(state_lock,ROOT.parent/'work/native_intrinsic_observer_coordination'):
        inputs=half.load_half_export(args.input_manifest)
        fn,source=builder(half);result=fn(args)
    proof=dict(schema='shared_half_K3_globalgain_preparation_proof_v1',source=pin(__file__),study=pin(args.study),deployment=result['deployment'],
        generated_builder_sha256=hashlib.sha256(source.encode()).hexdigest(),input_manifest=pin(args.input_manifest),
        canonical_base_evidence_unchanged=True,effective_DATA_dose_halved_for_candidate=True,actual_global_sensory_gain_by_role=native.global_gains(),actual_parameters_by_role=native.parameters_by_role(),actual_class_gain_spec_by_role=native.class_gain_specs(),
        floating_log_encoding_max_abs_difference=float(np.max(np.abs(registered-np.asarray(actual['class_log_gains'])))),
        registered_and_canonical_actual_multipliers_bit_equal=True,head_lock_forged=False,fresh_DATA_batches=54,fresh_DATA_paths=1080,
        required_fixture_cases=sorted(fixture.CASES),new_fits=0,remote_submissions=0,accepted=False)
    path=Path(result['deployment']['path']).with_name('globalgain_preparation_proof.json')
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(proof,f,indent=2);f.write('\n')
    return dict(deployment=result['deployment'],proof=pin(path))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('prepared','study','input-manifest','private-input','base-repo','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',action='append',type=Path,default=[])
    print(json.dumps(prepare(p.parse_args())))
