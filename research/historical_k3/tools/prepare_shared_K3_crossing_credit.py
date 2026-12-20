"""Build one truthful full native two-head experiment; never submit."""
import argparse,hashlib,json
from pathlib import Path
from tools import prepare_shared_half_globalgain as previous
from tools import shared_K3_crossing_credit_native as native
from tools import shared_K3_crossing_credit_fixture as fixture
from tools.shared_K3_crossing_credit_support import paired_support
from tools.prepare_shared_K3_half_R3 import support,pin,read,replace
ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK_ENCODING='LZMA2_preset9_dictionary1MiB_base85_v1'

def builder(half):
    old,source=previous.builder(half)
    source=source.replace('shared_half_globalgain','shared_K3_crossing_credit').replace('fixed_half_K3_globalgain_','shared_K3_crossing_credit_')
    source=source.replace('t11-globalgain-','t11-crossingcredit-').replace('exploratory_fixed_half_head_global_sensory_gain_tau24_R1',native.MODE)
    source=replace(source,'registered["local_diagnostic"]["direction_sha256"]','registered["canonical_base_diagnostic"]["direction_sha256"]')
    source=replace(source,'    worker.validate_request(request)\n',
        '    request.update(correction_input_identity=worker.correction_identity())\n    worker.validate_request(request)\n')
    source=replace(source,'    seed = dict(owner=owner,',
        '    overlays[worker.CORRECTION_ASSET_FILE]=half.pair_payload_bytes["candidate_evidence"]\n'
        '    overlays[worker.CORRECTION_HEAD_FILE]=half.pair_payload_bytes["candidate_head"]\n'
        '    overlays["tools/shared_half_globalgain_fixture.py"]=(local/"shared_half_globalgain_fixture.py").read_bytes()\n'
        '    seed = dict(owner=owner,')
    source=replace(source,'candidate_input=pin(args.input_manifest), private_input_readback=pin(args.private_input),',
        'candidate_input=pin(args.input_manifest), correction_input=pin(args.pair_input_manifest), private_input_readback=pin(args.private_input),')
    namespace=dict(old.__globals__,__file__=__file__,ROOT=ROOT,worker=native,fixture=fixture,half=half)
    exec(compile(source,__file__+':two_explicit_heads','exec'),namespace)
    return namespace['prepare'],source

def prepare(args):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    study=read(args.study)
    assert study['schema']=='shared_K3_crossing_credit_native_study_v1' and not study['accepted'] and study['remote_submissions']==0
    assert study['parameters_by_role']==native.parameters_by_role() and study['class_gain_spec_by_role']==native.class_gain_specs()
    assert study['global_sensory_gain_by_role']==native.global_gains()==dict(reference=1.,candidate=1.)
    assert pin(study['correction_proposal']['path'])==study['correction_proposal']
    assert study['correction_proposal']['sha256']==native.PROPOSAL_SHA256
    assert pin(args.pair_input_manifest)==study['correction_input_manifest']
    assert study['correction_input_identity']==native.correction_identity()
    for receipt in (study['parent_R3_independent_review'],study['timing_independent_review'],study['parent_tau24_independent_review']):assert pin(receipt['path'])==receipt
    assert study['parent_R3_independent_review']['sha256']==native.PARENT_REVIEW_SHA256
    assert study['timing_independent_review']['sha256']==native.TIMING_REVIEW_SHA256
    assert study['parent_tau24_independent_review']['sha256']==native.PARENT_TAU24_REVIEW_SHA256
    half=paired_support(support(args.half_support),args.pair_input_manifest)
    with numerical_slot(state_lock,ROOT.parent/'work/native_intrinsic_observer_coordination'):
        half.load_half_export(args.input_manifest)
        function,source=builder(half);result=function(args)
    proof=dict(schema='shared_K3_CrossingCredit_two_head_preparation_proof_v1',source=pin(__file__),study=pin(args.study),
        deployment=result['deployment'],generated_builder_sha256=hashlib.sha256(source.encode()).hexdigest(),
        canonical_base_input=pin(args.input_manifest),effective_input_pair=pin(args.pair_input_manifest),
        actual_role_head_and_evidence_identities=native.correction_identity()['roles'],
        actual_parameters_by_role=native.parameters_by_role(),actual_DATA_gain_by_role=native.global_gains(),
        notebook_encoding=NOTEBOOK_ENCODING,controls_and_original_anchors_unchanged=True,research_head_qualified=False,
        fresh_DATA_batches=54,fresh_DATA_paths=1080,required_fixture_cases=sorted(fixture.CASES),
        new_fits=0,remote_submissions=0,accepted=False)
    path=Path(result['deployment']['path']).with_name('CrossingCredit_pair_preparation_proof.json')
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(proof,f,indent=2);f.write('\n')
    return dict(deployment=result['deployment'],proof=pin(path))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('prepared','study','input-manifest','pair-input-manifest','private-input','base-repo','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',action='append',type=Path,default=[])
    print(json.dumps(prepare(p.parse_args())))
