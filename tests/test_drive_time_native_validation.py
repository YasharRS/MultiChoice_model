import ast,copy
from pathlib import Path
import pytest
from behavioral.research.drive_time_native_validation import validate_rows
from behavioral.research.drive_time_native_plan import DATA_PHASE,NATIVE_SEED
from behavioral.research.case_locked_readout import row_metadata


def fixture():
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    setting={'id':'drive-source_0__full','evidence_case':'source_0__full'}
    item=dict(index=7,repeat=0,expected_slot=4,split='test_noisy',source_id='cow/source',label=0,noise_level=.68)
    batch=dict(index=3,setting=setting,items=[None]*20);batch['items'][4]=item
    plan=dict(batches=[{}, {}, {}, batch],coverage=dict(native_data_paths=1,contexts=['source_0__full'],image_indices_by_context={'source_0__full':[7]},full_presented_noisy_coverage=False,final_R10_confirmation=False))
    row=dict(phase=DATA_PHASE,candidate=setting['id'],setting=setting,batch=3,slot=4,**item,native_seed=NATIVE_SEED,threshold_hz=20.,readout_gate_fraction=.25,**row_metadata(policy),physical_native_path=dict(ref='owner/run',version=1,batch=3,slot=4,seed=NATIVE_SEED))
    return plan,policy,row


def test_registered_subset_is_not_mislabeled_full_coverage_and_keeps_slot_pairing():
    plan,policy,row=fixture();proof=validate_rows([row],plan,policy)
    assert proof['native_data_paths']==1 and proof['full_presented_stimulus_coverage'] is False
    for key,value in [('slot',5),('label',2),('repeat',1),('noise_level',.92)]:
        bad=copy.deepcopy(row);bad[key]=value
        with pytest.raises(ValueError):validate_rows([bad],plan,policy)
    with pytest.raises(ValueError):validate_rows([row,row],plan,policy)
    with pytest.raises(ValueError):validate_rows([],plan,policy)


def test_all_original_physical_cpu_cuda_and_old_anchor_comparisons_are_retained():
    root=Path(__file__).resolve().parents[1]/'behavioral/research'
    def functions(path):return {f.name:ast.dump(f,include_attributes=False) for f in ast.parse(path.read_text()).body if isinstance(f,ast.FunctionDef)}
    old,new=functions(root/'human_bridge_validation.py'),functions(root/'drive_time_native_validation.py')
    for name in ('verify_parallel','verify_old_anchor','require'):assert old[name]==new[name]
