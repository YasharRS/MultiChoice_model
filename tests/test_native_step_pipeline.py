import ast,copy
from pathlib import Path
import pytest
import importlib
from behavioral.research.native_step_validation import validate_rows
from behavioral.research.native_step_plan import DATA_PHASE,NATIVE_SEED
from behavioral.research.case_locked_readout import row_metadata


@pytest.mark.parametrize('name',[
    'tools.prepare_native_step_capsule','tools.prepare_native_step_transfer','tools.build_native_step_jobs',
    'tools.preflight_native_step','tools.collect_native_step','tools.native_step_inventory','tools.native_step_source',
])
def test_all_new_scientific_stage_entry_points_import_before_preparation(name):
    assert importlib.import_module(name).__file__


def fixture():
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    setting={'id':'step-3c-source_0-g025','evidence_case':'source_0__native_step_g025'}
    batches=[{}, {}, {}];rows=[]
    for repeat in range(3):
        slot=4+repeat;item=dict(index=7,repeat=repeat,expected_slot=slot,split='test_noisy',source_id='cow/source',label=0,noise_level=.68)
        batch=dict(index=3+repeat,setting=setting,items=[None]*20);batch['items'][slot]=item;batches.append(batch)
        rows.append(dict(phase=DATA_PHASE,candidate=setting['id'],setting=setting,batch=batch['index'],slot=slot,**item,
            native_seed=NATIVE_SEED,threshold_hz=20.,readout_gate_fraction=.25,**row_metadata(policy),
            physical_native_path=dict(ref='owner/exact-v1',version=1,batch=batch['index'],slot=slot,seed=NATIVE_SEED)))
    plan=dict(batches=batches,coverage=dict(native_data_paths=3,contexts=[setting['evidence_case']],
        image_indices_by_context={setting['evidence_case']:[7]},native_repeats_per_image_per_head=3,
        full_presented_noisy_coverage=False,final_R10_confirmation=False))
    return plan,policy,rows


def test_r3_is_complete_distinct_actual_streams_not_r10_or_duplicate_views():
    plan,policy,rows=fixture();r=validate_rows(rows,plan,policy)
    assert r['native_data_paths']==3 and r['native_repeats_per_image_per_head']==3
    assert not r['full_presented_stimulus_coverage'] and not r['final_R10_confirmation']
    for changed in (rows[:2],rows+[rows[0]]):
        with pytest.raises(ValueError):validate_rows(changed,plan,policy)
    for key,value in (('repeat',3),('slot',5),('label',1),('noise_level',.92)):
        changed=copy.deepcopy(rows);changed[0][key]=value
        with pytest.raises(ValueError):validate_rows(changed,plan,policy)


def test_every_native_function_and_independent_cpu_cuda_anchor_check_is_retained():
    from tools.native_step_source import derive_gpu
    root=Path(__file__).resolve().parents[1]
    parent=(root/'behavioral/research/drive_time_native_gpu.py').read_bytes()
    assert derive_gpu(parent)==(root/'behavioral/research/native_step_gpu.py').read_bytes()
    with pytest.raises(ValueError):derive_gpu(parent+b'\n')
    def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    old=functions(root/'behavioral/research/drive_time_native_validation.py');new=functions(root/'behavioral/research/native_step_validation.py')
    for name in ('verify_parallel','verify_old_anchor'):assert old[name]==new[name]


def test_new_collector_scopes_supervised_link_and_r3_explicitly():
    from tools.collect_native_step import controlled_coupling_scope
    from tools.native_step_inventory import ADDITIONS
    assert 'bridge/native_step_capsule.py' in ADDITIONS
    assert 'behavioral/research/native_step_gpu.py' in ADDITIONS
    with pytest.raises((ValueError,KeyError)):controlled_coupling_scope(dict(current_rank1_native_step_v29=False))


def test_monitor_observation_timeout_preserves_same_child_and_does_not_kill(tmp_path,monkeypatch):
    import json,subprocess
    import tools.monitor_native_step as monitor
    jobs=tmp_path/'jobs.json';jobs.write_text(json.dumps(dict(jobs=[dict(current_rank1_native_step_v29=True)]*6)))
    class Unresolved:
        pid=99000001
        def __init__(self,*args,**kwargs):pass
        def wait(self,timeout):raise subprocess.TimeoutExpired('same child',timeout)
        def kill(self):raise AssertionError('Must not kill or silently duplicate unresolved child')
        def terminate(self):raise AssertionError('Must not terminate unresolved child')
    monkeypatch.setattr(monitor.subprocess,'Popen',Unresolved)
    r=monitor.monitor(jobs,tmp_path/'deployment.json',Path('api.exe'),Path('science.exe'))
    assert r['status']=='needs_review' and r['phase']=='child_liveness_unresolved'
    assert r['child_pid']==99000001 and not r['software_submits_or_cancels']
