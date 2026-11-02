from copy import deepcopy
from pathlib import Path
import ast
import numpy as np
import pytest
from behavioral.research.drive_matched_native_plan import make_plan,dispatch,DATA_PHASE
from behavioral.research.drive_time_native_plan import make_plan as prior_plan
from tools.drive_matched_native_source import derive_gpu


@pytest.mark.parametrize('k',[3,4])
def test_only_one_train_mean_gain_changes_and_original_streams_are_paired(k):
    from tests.test_shared_variability_native import inputs
    cap,reference,_=inputs(k)
    allowed=sorted({r['source_id'] for r in cap.samples['test_noisy']})
    name='source_0__drive_time' if k==3 else 'source_0__full'
    cap.human_contexts={name:dict(allowed_TRAIN_source_ids=allowed)}
    cap.cases[name]=dict(mapping_sha256=name)
    shape=(len(cap.samples['test_noisy']),30,k)
    cap.arrays={'causal-kernel':{'test_noisy':np.ones(shape)},name:{'test_noisy':np.ones(shape)*4}}
    gains={name:reference['gain']/4}
    plan=make_plan(cap,f'{k}class',reference,[name],gains)
    old=prior_plan(cap,f'{k}class',reference,[name])
    assert plan['coverage']['image_indices_by_context']==old['coverage']['image_indices_by_context']
    assert plan['batches'][:3]==old['batches'][:3]
    assert plan['coverage']['native_data_paths']==15*k
    assert plan['calibrated_gain_by_context']==gains
    for new,previous in zip(plan['batches'][3:],old['batches'][3:]):
        assert new['phase']==DATA_PHASE
        assert new['setting']['mapping_sha256']==previous['setting']['mapping_sha256']
        assert new['setting']['gain']==previous['setting']['gain']/4
        assert [(i['index'],s) for s,i in enumerate(new['items']) if i] == [(i['index'],s) for s,i in enumerate(previous['items']) if i]
    with pytest.raises(ValueError,match='mean-drive rule'):
        make_plan(cap,f'{k}class',reference,[name],{name:gains[name]*1.01})
    bad=deepcopy(plan);bad['batches'][3]['setting']['gain']*=1.01
    with pytest.raises(ValueError):
        dispatch(bad)


def test_cuda_worker_ast_is_identical_to_validated_full_wang_parent():
    root=Path(__file__).resolve().parents[1]
    raw=(root/'behavioral/research/human_bridge_gpu.py').read_bytes()
    actual=(root/'behavioral/research/drive_matched_native_gpu.py').read_bytes()
    assert derive_gpu(raw)==actual
    def functions(source):
        return {f.name:ast.dump(f,include_attributes=False) for f in ast.parse(source).body if isinstance(f,ast.FunctionDef)}
    assert functions(raw)==functions(actual)
    with pytest.raises(ValueError):
        derive_gpu(raw+b'\n')
