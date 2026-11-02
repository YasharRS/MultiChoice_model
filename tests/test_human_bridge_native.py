"""Transport/clock/source checks; actual CUDA replay remains a worker gate."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from tools.human_bridge_source import derive_gpu
from behavioral.research.human_bridge_plan import make_plan,reconstruct_plan,dispatch,NATIVE_SEED,BACKEND,DATA_PHASE
from bridge.human_bridge_capsule import batch_input

ROOT=Path(__file__).resolve().parents[1]


def test_qualified_native_executor_is_preserved():
    parent=(ROOT/'behavioral/research/input_compression_gpu.py').read_bytes()
    assert derive_gpu(parent).decode().replace('\r\n','\n')==(ROOT/'behavioral/research/human_bridge_gpu.py').read_text()
    with pytest.raises(ValueError):derive_gpu(parent+b'\n')


def test_every_head_preserves_reference_replica_streams_and_full_coverage():
    from tests.test_shared_variability_native import inputs
    from behavioral.research.current_noisy_r10 import make_plan as original
    cap,candidate,_=inputs(3)
    cap.human_contexts={'source_0':{},'subject_4':{}}
    cap.cases.update({c:dict(mapping_sha256=c) for c in cap.human_contexts})
    plan=make_plan(cap,'3class',candidate,list(cap.human_contexts))
    old=original(cap,'3class',candidate,shard_index=0,shard_count=1)
    slots={i['index']:s for b in old['batches'][2:] for s,i in enumerate(b['items']) if i is not None and i['repeat']==0}
    paths=set()
    for b in plan['batches'][3:]:
        assert b['phase']==DATA_PHASE
        for slot,i in enumerate(b['items']):
            if i is None:continue
            assert slot==i['expected_slot']==slots[i['index']] and i['repeat']==0
            key=b['setting']['id'],i['index'];assert key not in paths;paths.add(key)
    assert len(paths)==1080
    job=dict(tasks=['3class'],native_execution=BACKEND,native_seed=NATIVE_SEED,native_plan=plan,
        required_GPU_workers=2,recurrent_fitting=False,snn_training=False,human_data_uploaded=False)
    assert reconstruct_plan(job,cap)==plan
    bad=deepcopy(plan);bad['batches'][3]['setting']['gain']=32.
    with pytest.raises(ValueError):dispatch(bad)
    with pytest.raises(ValueError):make_plan(cap,'3class',candidate,['source_2'])


def test_no_image_normalization_or_new_spikes_padding_and_gate_are_exact():
    from tests.test_shared_variability_capsule import inputs
    from behavioral.research.connector_gpu import batch_input as original
    cap,b,cfg=inputs('unchanged');b['setting'].pop('sensory_variability')
    old=original(cap,b,cfg);actual=batch_input(cap,b,cfg)
    np.testing.assert_array_equal(old[0],actual[0]);np.testing.assert_array_equal(old[4],actual[4])
    assert actual[1:4]==old[1:4]
    assert not actual[0][:,5].any() and not actual[0][18:].any()
    assert not actual[4][:500].any() and not actual[4][10500:].any()
    cap.raw[15:]*=2
    later=batch_input(cap,b,cfg)
    np.testing.assert_array_equal(actual[0][:,:15],later[0][:,:15])
    cap.raw[:]=0
    assert not batch_input(cap,b,cfg)[0].any()
    cap.raw[:]=100
    with pytest.raises(ValueError):batch_input(cap,b,cfg)


def test_intermediate_save_binds_raw_spikes_and_explicit_human_scope(tmp_path):
    from tests.test_case_parallel_gpu import fixture
    from tests.test_shared_variability_capsule import Capsule
    from behavioral.research.human_bridge_gpu import save_batch
    from behavioral.pilot.common import read,sha
    cap=Capsule();cap.cases={'causal-kernel':dict(mapping_sha256='unchanged-mapping')}
    cfg,raw,b,job=fixture();e,g,v,p,_,audit=batch_input(cap,b,cfg)
    path=tmp_path/'saved';meta=save_batch(path,b,raw,e,g,v,p,cap,cfg,job,audit)
    assert meta['human_bridge_sha256']==sha(path/'human_bridge.json')
    assert read(path/'human_bridge.json')==audit
    with np.load(path/'activity.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['pool_counts'],raw['pool_counts'])
        np.testing.assert_array_equal(z['input_evidence'],e)
    with pytest.raises(ValueError):save_batch(tmp_path/'bad',b,raw,e*0,g,v,p,cap,cfg,job,audit)
