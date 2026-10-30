"""Full stimulus coverage and distinct native paths must survive sharding/padding."""
from collections import Counter,defaultdict
import numpy as np
import pytest
from behavioral.research.repeated_plan import make_repeated_plan
from decision.extended import ExtendedCircuit
from behavioral.research.intrinsic_gpu import neural_seed_for_job


class Capsule:
    def __init__(self,k):
        self.classes=tuple(range(k));self.cases={'locked':dict(mapping_sha256='fixed')}
        self.samples={split:[dict(source_id=f'{c}/{i}',label=c,noise_level=n) for c in range(k) for i in range(36) for n in levels]
            for split,levels in [('test_clean',[0.]),('test_noisy',[.68,.74,.8,.86,.92])]}
    def gain_hz(self,name,multiplier):return multiplier*40
    def evidence(self,name,item):
        x=np.zeros((30,len(self.classes)));x[12,0]=1.;return x


@pytest.mark.parametrize('k',[3,4])
def test_full_10_native_paths_have_distinct_slots_with_no_shard_overlap(k):
    capsule=Capsule(k);setting=dict(id='locked-circuit',evidence_case='locked',gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())
    visits=defaultdict(list);keys=Counter()
    for shard in range(3):
        plan=make_repeated_plan(capsule,f'{k}class',setting,shard_index=shard,shard_count=3)
        assert plan['neural_seed']==20261031 and plan['seed']==1729
        assert [b['index'] for b in plan['batches']]==list(range(len(plan['batches'])))
        for batch in plan['batches'][2:]:
            assert len(batch['items'])==20
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=item['split'],item['source_id'],item['noise_level']
                visits[key].append(slot);keys[key,item['repeat']]+=1
                assert item['expected_slot']==slot
    assert len(visits)==216*k and all(len(v)==10 and len(set(v))==10 for v in visits.values())
    assert set(keys.values())=={1}
    with pytest.raises(ValueError,match='Ten to twenty'):make_repeated_plan(capsule,f'{k}class',setting,repeats=21)
    with pytest.raises(ValueError,match='fresh native seed'):make_repeated_plan(capsule,f'{k}class',setting,neural_seed=1729)


def test_test_labels_cannot_change_sampling_streams_or_evidence_rates():
    capsule=Capsule(3);setting=dict(id='locked-circuit',evidence_case='locked',gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())
    first=make_repeated_plan(capsule,'3class',setting,shard_count=4)
    for rows in capsule.samples.values():
        for row in rows:row['label']=(row['label']+1)%3
    second=make_repeated_plan(capsule,'3class',setting,shard_count=4)
    def placement(plan):return [[None if item is None else tuple(item.get(key) for key in ('split','index','source_id','noise_level','repeat','expected_slot')) for item in batch['items']] for batch in plan['batches']]
    assert placement(first)==placement(second)
    assert first['coverage']==second['coverage'] and first['candidates']==second['candidates']


def test_native_seed_is_executed_explicitly_without_mutating_legacy_search():
    assert neural_seed_for_job(dict(native_plan=dict(stage='intrinsic_search')))==1729
    full=dict(native_plan=dict(stage='robust_full_repeated',neural_seed=20261031),native_seed=20261031)
    assert neural_seed_for_job(full)==20261031
    with pytest.raises(ValueError,match='explicit fresh'):neural_seed_for_job(dict(full,native_seed=1729))
    with pytest.raises(ValueError,match='retain'):neural_seed_for_job(dict(native_plan=dict(stage='intrinsic_search'),native_seed=20261031))


def test_raw_collector_reconstructs_complete_shard_and_its_fixed_readout():
    from tools.collect_robust_wang import reconstruct_plan
    capsule=Capsule(3);setting=dict(id='locked',evidence_case='locked',gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())
    plan=make_repeated_plan(capsule,'3class',setting,shard_count=4,shard_index=1)
    job=dict(tasks=['3class'],native_plan=plan,native_seed=20261031,recurrent_fitting=False,decision_readout=dict(threshold_hz=25.,gate_fraction=.75))
    assert reconstruct_plan(job,capsule)==plan
    with pytest.raises(ValueError,match='locked circuit'):reconstruct_plan(dict(job,recurrent_fitting=True),capsule)
    with pytest.raises(ValueError,match='readout'):reconstruct_plan(dict(job,decision_readout=dict(threshold_hz=22.,gate_fraction=.75)),capsule)
