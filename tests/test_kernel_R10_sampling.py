import copy
from collections import Counter, defaultdict
import numpy as np
import pytest
from behavioral.research.repeated_subset_plan import make_subset_plan
from decision.extended import ExtendedCircuit
from tools.collect_kernel_sampling import controlled_coupling_scope
from tools.build_kernel_wang_sampling import qualified_account


def test_replication_collector_cannot_accept_a_new_intrinsic_parameter_search():
    job=dict(kernel_repeated_comparison=True,kernel_comparison=False,recurrent_fitting=False,
             component='selected',native_plan=dict(stage='robust_subset_repeated',
                 candidates=[dict(circuit=ExtendedCircuit().to_dict())]))
    assert controlled_coupling_scope(job) is None
    changed=copy.deepcopy(job);changed['native_plan']['candidates'][0]['circuit']['w_plus']=1.8
    with pytest.raises(ValueError):controlled_coupling_scope(changed)
    with pytest.raises(ValueError):controlled_coupling_scope(dict(job,kernel_comparison=True))


def test_prior_account_qualification_is_explicit_and_never_skips_a_fresh_worker_gate(tmp_path,monkeypatch):
    import json
    from tools import kaggle_parallel_vision,wang_account_qualification
    monkeypatch.setattr(kaggle_parallel_vision,'registered_profiles',lambda:{'yshahir':{}})
    seen=[]
    def verify(root,account,phase,path):
        seen.append((account,phase))
        return dict(kind='verified_full_wang_cpu_cuda_parity')
    monkeypatch.setattr(wang_account_qualification,'native_qualification',verify)
    path=tmp_path/'prior.json';path.write_text(json.dumps(dict(run_id='20261031t005400z-repeat')))
    evidence=qualified_account('yshahir','20261031t201300z',path)
    assert seen==[('yshahir','20261031t005400z')]
    assert evidence['current_phase']=='20261031t201300z'
    assert evidence['requires_fresh_worker_CUDA_gate']


def test_two_shards_supply_ten_distinct_slots_for_every_locked_image_and_never_duplicate_trials():
    class Capsule:
        classes=('car','cow','cup','pear')
        cases={'causal-kernel':dict(mapping_sha256='a'*64)}
        def __init__(self):
            self.samples=dict(test_clean=[],test_noisy=[])
            for c in range(4):
                for i in range(36):
                    source=f'{c}/{i:02d}'
                    self.samples['test_clean'].append(dict(source_id=source,label=c,noise_level=0.))
                    for noise in (.68,.74,.8,.86,.92):
                        self.samples['test_noisy'].append(dict(source_id=source,label=c,noise_level=noise))
        def gain_hz(self,*args):return 40.
        def evidence(self,*args):return np.zeros((30,4))
    capsule=Capsule();sources=[f'{c}/{i:02d}' for c in range(4) for i in range(10)]
    candidate=dict(id='coupling-2',evidence_case='causal-kernel',gain=16.,contrast=1.,
                   window_ms=1000.,circuit=ExtendedCircuit().to_dict())
    rows=[]
    for shard in range(2):
        plan=make_subset_plan(capsule,'4class',candidate,sources,repeats=10,
                              shard_index=shard,shard_count=2,neural_seed=20261101)
        assert plan['batch_size']==20 and len(plan['batches'])==52
        rows.extend(item for batch in plan['batches'][2:] for item in batch['items'] if item is not None)
    keys=[(r['source_id'],r['noise_level'],r['repeat']) for r in rows]
    assert len(rows)==len(set(keys))==2000
    slots=defaultdict(set)
    for r in rows:slots[r['source_id'],r['noise_level']].add(r['expected_slot'])
    assert len(slots)==200 and {len(s) for s in slots.values()}=={10}
    assert set(r['source_id'] for r in rows)==set(sources)
