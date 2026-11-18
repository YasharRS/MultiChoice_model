"""Strict offline collector: same half evidence, tau20 versus tau24, all540.

Uses the frozen full native auditor. New target-specific CPU/CUDA fixtures are
checked in addition to its existing gates. No fit, API, upload or promotion.
"""
from __future__ import annotations
import argparse,hashlib,inspect,json,sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools import collect_shared_rank_one_wang as original
from tools import review_shared_rank_one_wang_native as raw_core
from tools import fixed_half_head_timing_native as native
from tools import fixed_half_head_timing_fixture as fixture
from tools.prepare_shared_K3_half_R3 import support,pin,read,replace

PHYSICAL_ARRAYS={'pool_counts','time_ms','input_evidence','gain_hz','class_log_gains','class_multipliers',
    'choice','crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz','tie','timeout','pre_stimulus_crossing'}

def exact_reference_arrays(old,new):
    native.require(PHYSICAL_ARRAYS<=old.keys() and PHYSICAL_ARRAYS<=new.keys(),'Missing archived reference population/raw readout arrays')
    for key in sorted(PHYSICAL_ARRAYS):
        a,b=np.asarray(old[key]),np.asarray(new[key])
        native.require(a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b,equal_nan=True),
            'Archived half-head repeat0 raw array mismatch: '+key)
    return sorted(PHYSICAL_ARRAYS)

@contextmanager
def target_fixture_scope(audit):
    saved=audit.sized.verify_kinetic
    expanded,_=fixture.verifier(audit.sized)
    audit.sized.verify_kinetic=expanded
    try:yield
    finally:audit.sized.verify_kinetic=saved

def raw_function():
    source=inspect.getsource(raw_core.raw_trial_core)
    source=replace(source,'approved_python_sources.get("tools/shared_rank_one_wang_native.py")',
        'approved_python_sources.get("tools/fixed_half_head_timing_native.py")')
    source=replace(source,'expected=inputs["candidate_evidence"] if role=="candidate" else original',
        'expected=inputs["candidate_evidence"]')
    source=replace(source,'parameters=request["input_identity"]["intrinsic_parameters"]',
        'parameters=request["parameters_by_role"][role]')
    namespace=dict(vars(raw_core));exec(compile(source,__file__+':same_half_raw_core','exec'),namespace)
    return namespace['raw_trial_core'],source

def add_half_reference(base_function,ctx):
    target,clock,refs,costs=base_function(ctx)
    study=read(ctx['preparation']['study']['path']);p=study['parent_R3_independent_review']
    assert pin(p['path'])==p and p['sha256']==native.PARENT_REVIEW_SHA256
    reviewed=read(p['path']);assert reviewed['status']=='passed' and reviewed['original_R1_repeat0_reproduced_exactly']
    assert reviewed['bridge_dual_reference_qualified'] is False and reviewed['final_identity_locked'] is False
    p=reviewed['verified_bank'];assert pin(p['path'])==p;bank=read(p['path'])
    record=bank['records'][1];assert record['role']=='candidate' and record['input_identity_sha256']==ctx['request']['input_identity_sha256']
    p=record['endpoints'];assert pin(p['path'])==p;rows=[r for r in read(p['path']) if r['repeat']==0]
    raw_core.verify_streams(rows,ctx['inputs']['plan'],[0])
    refs['original_working']=refs['working']
    refs['working']=dict(rows=rows,native_bank=reviewed['verified_bank'],endpoints=record['endpoints'])
    return target,clock,refs,costs

def verify_half_reference_raw(ctx,archive,result):
    from behavioral.research.final_wang_native import load_archive
    study=read(ctx['preparation']['study']['path']);reviewed=read(study['parent_R3_independent_review']['path'])
    bank=read(reviewed['verified_bank']['path']);old_deployment=read(bank['deployment']['path'])
    remote=dict(ref=old_deployment['job']['kernel_slug'],version=1,owner=old_deployment['job']['account'],job=old_deployment['job']['job'])
    previous,_=ctx['audit'].complete_inventory(bank['inventory']['path'],Path(bank['deployment']['path']).parent,remote)
    physical=bank['records'][1]['physical_trial_identity'];newphysical=result['physical_trial_identity']
    for i in range(27):
        oldbase=f'wang_fit/native/trials/{physical}/repeat-00/batch-{i:04d}/'
        newbase=f'wang_fit/native/trials/{newphysical}/repeat-00/batch-{i:04d}/'
        oldproof=read(previous.verified[oldbase+'verified.json']);newproof=read(archive.verified[newbase+'verified.json'])
        a=load_archive(previous.verified[oldbase+oldproof['activity']]);b=load_archive(archive.verified[newbase+newproof['activity']])
        exact_reference_arrays(a,b)
    return dict(complete_27_batches=True,all_population_counts_and_raw_inputs_readouts_byte_equal=True,
        DATA_per_neuron_rasters_available=False,technical_anchor_spike_rasters_verified_by_original_native_auditor=True)

def collector(half):
    assert pin(original.__file__)['sha256']=='e8344fe63b55cea55d8ccfba938aa08f18299260a4c95b5fc530b5589fc12404'
    assert pin(raw_core.__file__)['sha256']=='f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c'
    raw,raw_source=raw_function()
    core=SimpleNamespace(**dict(vars(raw_core),load_export=half.load_half_export,raw_trial_core=raw))
    ns=dict(vars(original),__file__=__file__,ROOT=ROOT,native=native,core=core,fixture=fixture,
        BANK_SCHEMA='fixed_half_K3_timing_verified_native_bank_v1',verify_half_reference_raw=verify_half_reference_raw,
        target_fixture_scope=target_fixture_scope)
    sources={}
    for name,value in vars(original).items():
        if not inspect.isfunction(value) or value.__module__!=original.__name__:continue
        src=inspect.getsource(value)
        if name=='expected_overlay':
            src=replace(src,'    return result\n',
                '    for name in ("fixed_half_head_timing_native.py","fixed_half_head_timing_fixture.py","fixed_half_head_timing_hosted_entry.py"):\n'
                '        result["tools/"+name]=(ROOT/"tools"/name).read_bytes()\n'
                '    result["decision/sized_kinetic_validation.py"]=fixture.overlay(result["decision/sized_kinetic_validation.py"].decode()).encode()\n'
                '    return result\n')
            src=replace(src,'b"from tools.shared_rank_one_wang_hosted_entry import run\\n"',
                'b"from tools.fixed_half_head_timing_hosted_entry import run\\n"')
            src=replace(src,'schema="shared_K3_connector_progress_binding_v1"','schema="fixed_half_K3_timing_progress_binding_v1"')
        if name=='intake':
            src=replace(src,'preparation["schema"]=="shared_K3_connector_local_preparation_v1"','preparation["schema"]=="fixed_half_K3_timing_local_preparation_v1"')
            src=replace(src,'study["schema"]=="shared_K3_connector_native_study_v1"','study["schema"]=="fixed_half_K3_timing_native_study_v1"')
        if name=='verify_stage':
            for a,b in [('shared_K3_connector_native_stage_identity_v1','fixed_half_K3_timing_native_stage_identity_v1'),
                ('shared_K3_connector_native_stage_v1','fixed_half_K3_timing_native_stage_v1'),
                ('shared_K3_connector_fresh_technical_gate_v1','fixed_half_K3_timing_fresh_technical_gate_v1')]:src=replace(src,a,b)
        if name=='decode_role':
            src=replace(src,'        result=core.raw_trial_core(',
                '        with target_fixture_scope(audit):\n            result=core.raw_trial_core(')
            # Existing continuation lines belong to a parenthesized call and need no indent change.
        if name=='collect':
            src=replace(src,'ctx["request"]["input_identity"]["intrinsic_parameters"],result["protocol"]',
                'ctx["request"]["parameters_by_role"][role],result["protocol"]')
            src=replace(src,'intrinsic_parameters=ctx["request"]["input_identity"]["intrinsic_parameters"],',
                'intrinsic_parameters=ctx["request"]["parameters_by_role"][role],')
            src=replace(src,'        scores={role:score_native(',
                '        verify_half_reference_raw(ctx,archive,results["reference"])\n'
                '        scores={role:score_native(')
            src=replace(src,'schema="shared_K3_connector_actual_native_cost_v1"','schema="fixed_half_K3_timing_actual_native_cost_v1"')
            src=replace(src,'schema="shared_K3_connector_trial_native_validation_v1"','schema="fixed_half_K3_timing_trial_native_validation_v1"')
        sources[name]=src;exec(compile(src,__file__+':'+name,'exec'),ns)
    base_references=ns['references'];ns['references']=lambda ctx:add_half_reference(base_references,ctx)
    ns['verify_bootstrap']=half.verify_half_bootstrap
    return ns,sources,raw_source

def collect(base_repo,deployment,inventory,output,half_support):
    half=support(half_support);ns,sources,raw_source=collector(half)
    receipt=ns['collect'](Path(base_repo),Path(deployment),Path(inventory),Path(output))
    bank=read(receipt['path']);study=read(bank['study']['path']);parent=read(study['parent_R3_independent_review']['path'])
    review=dict(schema='fixed_half_K3_timing_collector_scope_v1',source=pin(__file__),verified_bank=receipt,
        parent_R3_review=study['parent_R3_independent_review'],parent_R3_costs_retained=parent['cost_ledger'],
        scope='One actual shared unqualified half-head and a tau20/24 native sensitivity, both all540 pairedR1.',
        qualification_not_forged=True,DATA_raw_population_counts_and_inputs_and_readouts_exact_reference_replay=True,
        DATA_per_neuron_raster_claimed=False,original_technical_anchor_raster_replay_verified=True,
        added_target_CPU_CUDA_and_saved_isolation_cases_verified=True,
        generated_raw_core_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),
        generated_collector_function_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
        accepted=False,final_identity_locked=False)
    path=Path(output)/'timing_collector_scope.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(review,f,indent=2);f.write('\n')
    return dict(verified_bank=receipt,scope_review=pin(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base-repo','deployment','inventory','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output,a.half_support)))
if __name__=='__main__':main()
