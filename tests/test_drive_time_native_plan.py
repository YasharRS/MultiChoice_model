from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.research.drive_time_native_plan import make_plan,selected_indices,dispatch,DATA_PHASE
from bridge.drive_time_capsule import batch_input,ANCHOR
from pathlib import Path


@pytest.mark.parametrize('k',[3,4])
def test_native_probe_is_balanced_TRAIN_only_and_preserves_actual_reference_slots(k):
    from tests.test_shared_variability_native import inputs
    cap,reference,_=inputs(k);allowed=sorted({r['source_id'] for r in cap.samples['test_noisy']})
    omitted={next(r['source_id'] for r in cap.samples['test_noisy'] if r['label']==c) for c in range(k)}
    allowed=[s for s in allowed if s not in omitted]
    cap.human_contexts={n:dict(allowed_TRAIN_source_ids=allowed) for n in ('source_0__full','source_0__drive_time')}
    cap.cases.update({n:dict(mapping_sha256=n) for n in cap.human_contexts})
    plan=make_plan(cap,f'{k}class',reference,list(cap.human_contexts))
    assert plan['coverage']['native_data_paths']==2*15*k and not plan['coverage']['full_presented_noisy_coverage']
    ids=selected_indices(cap,'source_0__full',f'{k}class')
    assert ids==selected_indices(cap,'source_0__drive_time',f'{k}class')
    assert not {cap.samples['test_noisy'][i]['source_id'] for i in ids}&omitted
    for c in range(k):
        assert sum(cap.samples['test_noisy'][i]['label']==c for i in ids)==15
    seen=set()
    for batch in plan['batches']:
        if batch['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            assert slot==item['expected_slot'] and item['repeat']==0
            uid=batch['setting']['id'],item['index'];assert uid not in seen;seen.add(uid)
    assert len(seen)==30*k
    bad=deepcopy(plan);bad['batches'][3]['setting']['gain']*=2
    with pytest.raises(ValueError):dispatch(bad)


def test_physical_batch_wrapper_keeps_zero_future_clock_and_scale_audit():
    from tests.test_shared_variability_capsule import inputs
    from behavioral.research.connector_gpu import batch_input as original
    cap,b,cfg=inputs('unchanged');b['setting'].pop('sensory_variability');cap.cases={'causal-kernel':dict(mapping_sha256='fixed')}
    cap.base=SimpleNamespace(cases={'causal-kernel':dict(positive_scale95=.81)})
    old=original(cap,b,cfg);new=batch_input(cap,b,cfg)
    np.testing.assert_array_equal(new[0],old[0]);np.testing.assert_array_equal(new[4],old[4])
    assert new[5]['scale_anchor']==ANCHOR and new[5]['original_visual_scale95']==.81
    cap.raw[:]=0;assert not batch_input(cap,b,cfg)[4].any()
    cap.raw[:]=100
    with pytest.raises(ValueError):batch_input(cap,b,cfg)


def test_native_worker_functions_are_unchanged_from_validated_parent():
    from tools.drive_time_native_source import derive_gpu
    root=Path(__file__).resolve().parents[1];old=(root/'behavioral/research/human_bridge_gpu.py').read_bytes()
    assert derive_gpu(old)==(root/'behavioral/research/drive_time_native_gpu.py').read_bytes()
    with pytest.raises(ValueError):derive_gpu(old+b'\n')
