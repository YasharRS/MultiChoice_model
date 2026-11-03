from pathlib import Path
from copy import deepcopy
import ast
import pytest
from behavioral.pilot.common import read
from behavioral.research.wang_bo_plan import DATA_PHASE
from behavioral.research.wang_bo_validation_v2 import validate_rows
from behavioral.research.case_locked_readout import row_metadata
from tools.collect_wang_bo_initial_v2 import controlled_coupling_scope

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bo-init-20261103t005211z'

def jobs():return read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json')['jobs']

def test_declared_search_scope_all_six():
    for j in jobs():
        r=controlled_coupling_scope(j);assert r['human_supervision_used'] is False
        wrong=deepcopy(j);wrong['recurrent_fitting']=False
        with pytest.raises(ValueError):controlled_coupling_scope(wrong)

def test_full_actual_R3_alignment_and_omission_rejection():
    j=jobs()[0];p=j['native_plan'];policy=j['decision_readout'];rows=[]
    for b in p['batches']:
        if b['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(item,candidate=b['setting']['id'],setting=b['setting'],batch=b['index'],slot=slot,phase=DATA_PHASE,
                threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],native_seed=2026110201,**row_metadata(policy),
                physical_native_path=dict(ref=j['kernel_slug'],version=1,batch=b['index'],slot=slot,seed=2026110201)))
    assert validate_rows(rows,p,policy)['native_data_paths']==p['coverage']['native_data_paths']
    with pytest.raises(ValueError):validate_rows(rows[:-1],p,policy)
    wrong=deepcopy(rows);wrong[-1]['expected_slot']=(wrong[-1]['expected_slot']+1)%20
    # Expected slot in the source plan is also checked against actual physical slot.
    wrong[-1]['slot']=(wrong[-1]['slot']+1)%20
    with pytest.raises(ValueError):validate_rows(wrong,p,policy)

def test_physical_device_parity_and_old_anchor_checks_preserved():
    def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    a=funcs(ROOT/'behavioral/research/native_precision_validation.py');b=funcs(ROOT/'behavioral/research/wang_bo_validation.py')
    for n in ('verify_parallel','verify_old_anchor'):assert a[n]==b[n]
