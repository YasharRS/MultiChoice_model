"""Native-link transport and source tests; actual CUDA remains a worker gate."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from tools.native_link_source import derive_gpu,derive_validation,derive_collector
from behavioral.research.native_link_plan import make_plan,reconstruct_plan,dispatch,NATIVE_SEED,BACKEND,DATA_PHASE
from bridge.native_link_capsule import batch_input

ROOT=Path(__file__).resolve().parents[1]


def inputs():
    from tests.test_shared_variability_native import inputs as original
    cap,candidate,_=original(4);cap.human_contexts={f'{g}_{i}':{} for g in ('source','subject') for i in range(5)}
    cap.cases.update({c:dict(mapping_sha256=c) for c in cap.human_contexts});return cap,candidate


def test_executor_and_all_independent_raw_checks_are_exact_derived_sources():
    for kind,fn in [('gpu',derive_gpu),('validation',derive_validation)]:
        raw=(ROOT/f'behavioral/research/human_bridge_{kind}.py').read_bytes()
        assert fn(raw)==(ROOT/f'behavioral/research/native_link_{kind}.py').read_bytes()
        with pytest.raises(ValueError):fn(raw+b'\n')
    entry=(ROOT/'tools/native_link_collect_entry.py').read_text();entry=entry[entry.index('def collect('):]
    assert derive_collector((ROOT/'tools/collect_human_bridge_native.py').read_bytes())+entry==(ROOT/'tools/collect_native_link.py').read_text()


def test_two_head_shards_cover_all7200paths_once_with_exact_reference_slots():
    from behavioral.research.current_noisy_r10 import make_plan as reference
    cap,candidate=inputs();old=reference(cap,'4class',candidate,shard_index=0,shard_count=1)
    slots={i['index']:s for b in old['batches'][2:] for s,i in enumerate(b['items']) if i is not None and i['repeat']==0}
    seen=set()
    for grouping in ('source','subject'):
        plan=make_plan(cap,'4class',candidate,[c for c in cap.human_contexts if c.startswith(grouping+'_')])
        assert len(plan['batches'])==183 and plan['coverage']['native_data_paths']==3600
        for batch in plan['batches'][3:]:
            assert batch['phase']==DATA_PHASE
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                assert slot==item['expected_slot']==slots[item['index']] and item['repeat']==0
                key=batch['setting']['evidence_case'],item['index'];assert key not in seen;seen.add(key)
        job=dict(tasks=['4class'],native_execution=BACKEND,required_GPU_workers=2,recurrent_fitting=False,
            snn_training=False,human_data_uploaded=False,native_seed=NATIVE_SEED,native_plan=plan)
        assert reconstruct_plan(job,cap)==plan
    assert len(seen)==7200


def test_unregistered_head_or_changed_native_gain_is_rejected():
    cap,candidate=inputs();plan=make_plan(cap,'4class',candidate,['source_0'])
    wrong=deepcopy(plan);wrong['batches'][-1]['setting']['gain']=16.
    with pytest.raises(ValueError):dispatch(wrong)
    with pytest.raises(ValueError):make_plan(cap,'4class',candidate,['source_0','source_0'])
    with pytest.raises(ValueError):make_plan(cap,'3class',candidate,['source_0'])


def test_zero_clock_future_order_padding_and_Hz_domain_remain_exact():
    from decision.config import WangConfig
    from decision.extended import ExtendedCircuit
    class Cap:
        cases={'source_0':dict(mapping_sha256='fixed')}
        raw=np.tile([.2,.5,1.,.8],(30,1))
        def evidence(self,name,item):return self.raw.copy()
        def gain_hz(self,name,multiplier):return 40.*multiplier
    cap=Cap();cfg=WangConfig(4,batch_size=20,stim_off_ms=1050.)
    items=[dict(source_id='source'+str(i),label=i%4,noise_level=.8,repeat=0,split='test_noisy',index=i) for i in range(18)]+[None,None]
    batch=dict(setting=dict(evidence_case='source_0',window_ms=1000.,contrast=1.,gain=8.,circuit=ExtendedCircuit().to_dict()),items=items)
    before=batch_input(cap,batch,cfg)
    assert not before[0][18:].any() and not before[4][:500].any() and not before[4][10500:].any()
    cap.raw[15:]*=2;after=batch_input(cap,batch,cfg)
    np.testing.assert_array_equal(before[0][:,:15],after[0][:,:15]);np.testing.assert_array_equal(before[4][:5500],after[4][:5500])
    cap.raw[:]=0;zero=batch_input(cap,batch,cfg)
    assert not zero[0].any() and not zero[4].any() and not zero[-1]['image_normalization']
    cap.raw[:]=100
    with pytest.raises(ValueError):batch_input(cap,batch,cfg)


def test_independent_alignment_rejects_a_shifted_physical_replica():
    from behavioral.research.native_link_validation import validate_rows
    from behavioral.research.case_locked_readout import row_metadata
    cap,candidate=inputs();plan=make_plan(cap,'4class',candidate,['source_0'])
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25);rows=[]
    for b in plan['batches'][3:]:
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(phase=DATA_PHASE,candidate=b['setting']['id'],setting=b['setting'],batch=b['index'],slot=slot,
                **item,native_seed=NATIVE_SEED,threshold_hz=20.,readout_gate_fraction=.25,**row_metadata(policy),
                physical_native_path=dict(ref='test/private',version=1,batch=b['index'],slot=slot,seed=NATIVE_SEED)))
    assert validate_rows(rows,plan,policy)['native_data_paths']==720
    rows[-1]['slot']=(rows[-1]['slot']+1)%20
    with pytest.raises(ValueError):validate_rows(rows,plan,policy)
