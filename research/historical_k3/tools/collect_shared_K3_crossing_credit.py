"""Strict raw collector for explicitly changed global DATA strength at fixed tau24."""
from __future__ import annotations
import argparse,hashlib,inspect,json,sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import collect_fixed_half_head_timing as previous
from tools import review_shared_rank_one_wang_native as raw_core
from tools import shared_K3_crossing_credit_native as native
from tools import shared_K3_crossing_credit_fixture as fixture
from tools.prepare_shared_K3_half_R3 import support,pin,read,replace
from tools.shared_K3_crossing_credit_support import paired_support
from tools.CowHorse_lossless_notebook import notebook_source


def uploaded_overlay(audit,sealed):
    import base64,lzma
    source=inspect.getsource(audit.verified_uploaded_overlay)
    assert hashlib.sha256(Path(audit.__file__).read_bytes()).hexdigest()=='2a80f11558a87ae59e74517a69a91a6f9b795b7e716d55a9ff02452d46e624a5'
    source=replace(source,'hashes["accuracy_dt_native_request.json"]','hashes["shared_K3_connector_request.json"]')
    source=replace(source,'    compressed = "decompress(b64decode(payload, validate=True))" in "".join(code[0])',
        '    require("decompress(b85decode(payload))" in "".join(code[0]) and "from lzma import decompress" in "".join(code[0]), "Exact registered lossless codec required")\n    compressed = True')
    source=replace(source,'raw = b64decode(value, validate=True)','raw = b85decode(value)')
    namespace=dict(audit.__dict__,b85decode=base64.b85decode,decompress=lzma.decompress)
    exec(compile(source,__file__+':verified_lossless_overlay','exec'),namespace)
    return namespace['verified_uploaded_overlay'](sealed)


def patch_expected_bootstrap(source):
    old='"recommended": report["recommended"]';new='"recommended": report.get("recommended")'
    assert source.count(old)==1 and source.count(new)==0
    return source.replace(old,new)

@contextmanager
def target_fixture_scope(audit):
    saved=audit.sized.verify_kinetic;expanded,_=fixture.verifier(audit.sized);audit.sized.verify_kinetic=expanded
    try:yield
    finally:audit.sized.verify_kinetic=saved

def actual_role_core():
    arm_source=inspect.getsource(raw_core.arm_identities)
    arm_source=replace(arm_source,'spec=request["input_identity"]["class_gain_spec"]','spec=request["class_gain_spec_by_role"][role]')
    namespace=dict(vars(raw_core));exec(compile(arm_source,__file__+':per_role_arm_identity','exec'),namespace)
    arm=namespace['arm_identities']
    _,source=previous.raw_function()
    source=replace(source,'approved_python_sources.get("tools/fixed_half_head_timing_native.py")','approved_python_sources.get("tools/shared_K3_crossing_credit_native.py")')
    source=replace(source,'spec=support.validate_gain_spec(request["input_identity"]["class_gain_spec"],3)',
        'spec=support.validate_gain_spec(request["class_gain_spec_by_role"][role],3)')
    source=replace(source,'expected=inputs[\"candidate_evidence\"]',
        'expected=native.effective_data_evidence(inputs,request,role)')
    namespace=dict(vars(raw_core),arm_identities=arm)
    exec(compile(source,__file__+':per_role_strength_raw_core','exec'),namespace)
    return namespace['raw_trial_core'],source,arm,arm_source

def references(base,ctx):
    target,clock,refs,costs=base(ctx)
    refs['half_tau20']=refs['working']
    study=read(ctx['preparation']['study']['path']);p=study['parent_tau24_independent_review']
    assert pin(p['path'])==p and p['sha256']==native.PARENT_TAU24_REVIEW_SHA256
    review=read(p['path']);assert review['status']=='passed' and review['repeats']==[0] and review['accepted'] is False
    p=review['verified_bank'];assert pin(p['path'])==p;bank=read(p['path']);record=bank['records'][1]
    assert record['role']=='candidate' and record['intrinsic_parameters']==native.parameters_by_role()['reference']
    assert record['class_gain_spec']==native.class_gain_specs()['reference']
    p=record['endpoints'];assert pin(p['path'])==p;rows=read(p['path'])
    raw_core.verify_streams(rows,ctx['inputs']['plan'],[0])
    refs['working']=dict(rows=rows,native_bank=review['verified_bank'],endpoints=record['endpoints'])
    costs=list(costs)+[review['cost_ledger']]
    return target,clock,refs,costs

def verify_tau24_reference_raw(ctx,archive,result):
    from behavioral.research.final_wang_native import load_archive
    study=read(ctx['preparation']['study']['path']);review=read(study['parent_tau24_independent_review']['path'])
    bank=read(review['verified_bank']['path']);old=read(bank['deployment']['path'])
    remote=dict(ref=old['job']['kernel_slug'],version=1,owner=old['job']['account'],job=old['job']['job'])
    stored,_=ctx['audit'].complete_inventory(bank['inventory']['path'],Path(bank['deployment']['path']).parent,remote)
    previous_id=bank['records'][1]['physical_trial_identity'];new_id=result['physical_trial_identity']
    for batch in range(27):
        paths=[f'wang_fit/native/trials/{identity}/repeat-00/batch-{batch:04d}/' for identity in (previous_id,new_id)]
        proofs=[read(a.verified[p+'verified.json']) for a,p in zip((stored,archive),paths)]
        arrays=[load_archive(a.verified[p+v['activity']]) for a,p,v in zip((stored,archive),paths,proofs)]
        previous.exact_reference_arrays(*arrays)
    return dict(complete_27_batches=True,all13physical_arrays_match_existing_tau24=True,DATA_per_neuron_rasters_claimed=False)

def collector(half):
    ns,sources,oldraw=previous.collector(half);old_references=ns['references']
    raw,raw_source,arm,arm_source=actual_role_core()
    core=SimpleNamespace(**dict(vars(ns['core']),raw_trial_core=raw,arm_identities=arm))
    ns.update(__file__=__file__,native=native,fixture=fixture,core=core,
        BANK_SCHEMA='shared_K3_crossing_credit_verified_native_bank_v1',target_fixture_scope=target_fixture_scope,
        verify_half_reference_raw=verify_tau24_reference_raw)
    adapted={}
    for name,source in sources.items():
        for before,after in (
            ('fixed_half_head_timing_native.py','shared_K3_crossing_credit_native.py'),
            ('fixed_half_head_timing_fixture.py','shared_K3_crossing_credit_fixture.py'),
            ('fixed_half_head_timing_hosted_entry.py','shared_K3_crossing_credit_hosted_entry.py'),
            ('tools.fixed_half_head_timing_hosted_entry','tools.shared_K3_crossing_credit_hosted_entry'),
            ('fixed_half_K3_timing_','shared_K3_crossing_credit_')):
            source=source.replace(before,after)
        if name=='intake':
            # Fresh attestations explicitly record this field; absence is NOT defaulted.
            assert 'attestation["enable_tpu"] is False' in source
        if name=='expected_overlay':
            marker='    result["decision/sized_kinetic_validation.py"]=fixture.overlay('
            source=replace(source,marker,'    result["tools/fixed_half_head_timing_fixture.py"]=(ROOT/"tools/fixed_half_head_timing_fixture.py").read_bytes()\n'+marker)
        if name=='collect':
            source=replace(source,'class_gain_spec=ctx["request"]["input_identity"]["class_gain_spec"],',
                'class_gain_spec=ctx["request"]["class_gain_spec_by_role"][role],')
            marker='        comparisons={role:dict(paired_working_reference=compare(scores[role],scores["reference"]),'
            source=replace(source,marker,
                '        tau20_score=score_native(target,refs["half_tau20"]["rows"],clock["DT_offset_s"],reference_rows=results["reference"]["rows"])\n'+marker)
            source=replace(source,'archived_original_neutral_R0=compare(scores[role],original_score)) for role in results}',
                'archived_original_neutral_R0=compare(scores[role],original_score),same_half_tau20_R0=compare(scores[role],tau20_score)) for role in results}')
            source=replace(source,'        original_pin=save(output/"archived_original_neutral_R0_score.json",original_score)',
                '        tau20_pin=save(output/"archived_half_tau20_R0_score.json",tau20_score)\n'
                '        original_pin=save(output/"archived_original_neutral_R0_score.json",original_score)')
            source=replace(source,'archived_original_neutral_R0_score=original_pin,records=records,',
                'archived_original_neutral_R0_score=original_pin,archived_half_tau20_R0_score=tau20_pin,records=records,')
        if name=='intake':
            source=replace(source,'study["local_diagnostic"]["direction_sha256"]','study["canonical_base_diagnostic"]["direction_sha256"]')
        if name=='expected_overlay':
            source=replace(source,'    return result\n',
                '    result[native.CORRECTION_ASSET_FILE]=Path(inputs["pair_manifest"]["payloads"]["candidate_evidence"]["path"]).read_bytes()\n'
                '    result[native.CORRECTION_HEAD_FILE]=Path(inputs["pair_manifest"]["payloads"]["candidate_head"]["path"]).read_bytes()\n'
                '    result["tools/shared_half_globalgain_fixture.py"]=(ROOT/"tools/shared_half_globalgain_fixture.py").read_bytes()\n'
                '    return result\n')
        if name=='expected_overlay':
            registry_marker='    result["decision/sized_kinetic_validation.py"]=fixture.overlay('
            source=replace(source,registry_marker,'    result["tools/registered_cowdog24_gain_contract.py"]=(ROOT/"tools/registered_cowdog24_gain_contract.py").read_bytes()\n'+registry_marker)
        if name=='collect':
            source=replace(source,'class_gain_spec=ctx[\"request\"][\"class_gain_spec_by_role\"][role],',
                'class_gain_spec=ctx[\"request\"][\"class_gain_spec_by_role\"][role],global_sensory_gain=ctx[\"request\"][\"global_sensory_gain_by_role\"][role],')
        if name=='collect':
            source=replace(source,'global_sensory_gain=ctx["request"]["global_sensory_gain_by_role"][role],',
                'global_sensory_gain=ctx["request"]["global_sensory_gain_by_role"][role],effective_head_identity=ctx["request"]["correction_input_identity"]["roles"][role],')
            source=replace(source,'archived_half_tau20_R0_score=tau20_pin,records=records,',
                'archived_half_tau20_R0_score=tau20_pin,effective_pair_input=ctx["preparation"]["correction_input"],records=records,')
        adapted[name]=source;exec(compile(source,__file__+':'+name,'exec'),ns)
    bootstrap=adapted['verify_bootstrap']
    marker='    require(len(cells)==1 and "".join(cells[0])==expected and package==sealed["package_sha256"],'
    bootstrap=replace(bootstrap,marker,'    expected=patch_expected_bootstrap(expected)\n'+marker)
    ns['patch_expected_bootstrap']=patch_expected_bootstrap
    exec(compile(bootstrap,__file__+':report_accessor_contract','exec'),ns)
    adapted['verify_bootstrap']=bootstrap
    ns['references']=lambda ctx:references(old_references,ctx)
    ns['rank_one_uploaded_overlay']=uploaded_overlay
    ns['verify_bootstrap']=half.verify_half_bootstrap
    adapted['verify_bootstrap']=inspect.getsource(half.verify_half_bootstrap)
    return ns,adapted,raw_source,arm_source

def collect(base_repo,deployment,inventory,output,half_support,pair_input_manifest):
    half=paired_support(support(half_support),pair_input_manifest);ns,sources,raw_source,arm_source=collector(half)
    receipt=ns['collect'](Path(base_repo),Path(deployment),Path(inventory),Path(output));bank=read(receipt['path'])
    report=dict(schema='shared_K3_crossing_credit_collector_scope_v1',source=pin(__file__),verified_bank=receipt,
        reference_actual_tau24_raw_replay=True,all_actual_per_role_gains_redecoded=True,
        canonical_base_input_identity_is_not_full_effective_model_identity=True,actual_global_sensory_gains=native.global_gains(),two_distinct_effective_head_identities=native.correction_identity()["roles"],head_learning_scope="same_cohort_human_native_residual_shared_weights",actual_parameters_and_gains_bound_by_full_request_and_physical_ID=True,
        controls_and_original_technical_anchors_unchanged=True,added_tau24_pair_CPU_CUDA_and_saved_isolation_verified=True,
        generated_raw_source_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),generated_arm_identity_sha256=hashlib.sha256(arm_source.encode()).hexdigest(),
        generated_functions_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},accepted=False,final_identity_locked=False)
    path=Path(output)/'globalgain_collector_scope.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(report,f,indent=2);f.write('\n')
    return dict(verified_bank=receipt,scope_review=pin(path))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base-repo','deployment','inventory','output','half-support','pair-input-manifest'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output,a.half_support,a.pair_input_manifest)))
