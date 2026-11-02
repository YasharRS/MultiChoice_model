"""Retain full physical verification and exact newly declared repeat scope."""
import ast,json
from copy import deepcopy
from pathlib import Path
import pytest
from behavioral.pilot.common import fingerprint,sha
from behavioral.research.native_precision_validation import validate_rows
from behavioral.research.native_precision_plan import DATA_PHASE,NATIVE_SEED
from tools import collect_native_precision as collector
from tools.build_native_precision_jobs import owned_base_spec

ROOT=Path(__file__).resolve().parents[1]

def function(source,name):
    return ast.dump(next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)

def test_full_neural_collector_math_is_not_replaced_by_a_coverage_shortcut():
    old=(ROOT/'tools/collect_drive_matched_native.py').read_text()
    new=(ROOT/'tools/collect_native_precision.py').read_text()
    for a,b in [('native_precision_validation','drive_matched_native_validation'),('native_precision_gpu','drive_matched_native_gpu'),('native_precision_plan','drive_matched_native_plan'),('native_precision_TRAIN_coverage','drive_matched_TRAIN_pilot_coverage')]:new=new.replace(a,b)
    assert function(old,'verify')==function(new,'verify')

@pytest.mark.parametrize('name',['verify_old_anchor','verify_parallel'])
def test_actual_source_spike_cpu_cuda_and_overlap_checks_are_retained(name):
    old=(ROOT/'behavioral/research/drive_time_native_validation.py').read_text()
    new=(ROOT/'behavioral/research/native_precision_validation.py').read_text()
    assert function(old,name)==function(new,name)

def fixture():
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    item=dict(index=7,repeat=1,source_id='cow/image7',label=0,noise_level=.68,expected_slot=4,split='test_noisy')
    setting=dict(id='fixed-head');batch=dict(index=3,setting=setting,phase=DATA_PHASE,items=[None]*20);batch['items'][4]=item
    plan=dict(batches=[dict(items=[])]*3+[batch],reference_repeat=1,gain_rule='original',coverage=dict(native_data_paths=1,
        contexts=['source_0__drive_time'],image_indices_by_context={'source_0__drive_time':[7]},full_presented_noisy_coverage=False,final_R10_confirmation=False))
    row=dict(item,phase=DATA_PHASE,candidate='fixed-head',setting=setting,batch=3,slot=4,native_seed=NATIVE_SEED,
        threshold_hz=20.,readout_gate_fraction=.25,readout_rule=policy['rule'],readout_dwell_ms=50.,readout_margin_hz=0.,
        physical_native_path=dict(ref='account/run',version=1,seed=NATIVE_SEED,batch=3,slot=4))
    return row,plan,policy

def test_only_the_new_exact_stream_is_accepted_and_never_counted_as_R3_alone():
    row,plan,policy=fixture();result=validate_rows([row],plan,policy)
    assert result['new_reference_repeat']==1 and result['native_repeats_per_image_per_head']==1
    assert result['combined_R3_requires_cached_R1_and_both_extensions'] and not result['final_R10_confirmation']
    for repeat in (0,2):
        bad=deepcopy(row);bad['repeat']=repeat
        with pytest.raises(ValueError,match='slot differs'):validate_rows([bad],plan,policy)

def test_duplicate_physical_path_cannot_supply_extra_repetitions():
    row,plan,policy=fixture()
    with pytest.raises(ValueError,match='duplicate'):validate_rows([row,row],plan,policy)

def test_new_task_on_account_uses_owned_private_clone_not_an_access_grant(tmp_path):
    private=tmp_path/'new_frozen_base.zip';private.write_bytes(b'unique known frozen test source')
    spec=dict(account='barekati77',profile='barekati77',task='3class')
    source,clone=owned_base_spec(spec,private)
    assert clone and source['ref'].startswith('barekati77/') and source['version']==1 and source['is_private']
    assert source['sha256']==sha(private)

def test_new_monitor_is_read_only_and_does_not_fit_or_submit():
    text=(ROOT/'tools/monitor_native_precision.py').read_text()
    assert "'--action','submit'" not in text and 'collect_native_precision.py' in text
    assert 'human_fitting_performed=False' in text and 'native_bank_verified' in text
