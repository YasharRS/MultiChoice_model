"""A repeated search subset cannot masquerade as full stimulus coverage."""
from collections import Counter,defaultdict
import pytest
from tests.test_repeated_wang_plan import Capsule
from decision.extended import ExtendedCircuit
from behavioral.research.repeated_subset_plan import make_subset_plan
from behavioral.research.repeated_validation import validate_rows
from behavioral.research.repeated_subset_validation import validate_subset_rows


def setting():
    return dict(id='locked',evidence_case='locked',gain=8.,contrast=1.,
                window_ms=1000.,circuit=ExtendedCircuit().to_dict())


@pytest.mark.parametrize('k',[3,4])
def test_explicit_subset_preserves_five_noise_levels_and_distinct_native_slots(k):
    capsule=Capsule(k);sources=[f'{c}/{i}' for c in range(k) for i in range(10)]
    paths=Counter();slots=defaultdict(set);rows=[]
    for shard in range(3):
        plan=make_subset_plan(capsule,f'{k}class',setting(),sources,
                              shard_index=shard,shard_count=3)
        assert plan['stage']=='robust_subset_repeated'
        assert not plan['coverage']['full_evaluation']
        assert plan['coverage']['selected_noisy_images']==50*k
        assert plan['coverage']['subset_data_batches']==10*((50*k+19)//20)
        for batch in plan['batches'][2:]:
            assert len(batch['items'])==20
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                assert item['split']=='test_noisy' and item['expected_slot']==slot
                key=item['index'],item['repeat'];paths[key]+=1
                slots[item['index']].add(slot)
                rows.append(dict(item,phase=batch['phase']))
    assert len(paths)==500*k and set(paths.values())=={1}
    assert all(len(v)==10 for v in slots.values())
    with pytest.raises(ValueError,match='incomplete'):
        validate_rows(rows,capsule,setting(),dict(threshold_hz=25.,gate_fraction=.75),
                      repeats=10,neural_seed=20261101)


def test_subset_sources_are_explicit_and_sampling_does_not_use_test_labels():
    capsule=Capsule(3);sources=['0/0','1/0','2/0']
    first=make_subset_plan(capsule,'3class',setting(),sources)
    for values in capsule.samples.values():
        for row in values:row['label']=(row['label']+1)%3
    second=make_subset_plan(capsule,'3class',setting(),reversed(sources))
    def positions(plan):
        return [[None if item is None else tuple(item.get(k) for k in
            ('split','index','source_id','noise_level','repeat','expected_slot'))
            for item in batch['items']] for batch in plan['batches']]
    assert positions(first)==positions(second) and first['coverage']==second['coverage']
    with pytest.raises(ValueError,match='nonduplicated'):
        make_subset_plan(capsule,'3class',setting(),['0/0','0/0'])
    with pytest.raises(ValueError,match='five original'):
        make_subset_plan(capsule,'3class',setting(),['absent'])


def test_subset_native_validator_rejects_reused_streams_and_incomplete_coverage():
    import copy
    capsule=Capsule(3);plan=make_subset_plan(capsule,'3class',setting(),['0/0','1/0','2/0'])
    fixed=plan['batches'][0]['setting'];readout=dict(threshold_hz=25.,gate_fraction=.75)
    rows=[]
    for batch in plan['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is not None:
                rows.append(dict(item,phase=batch['phase'],setting=fixed,candidate=fixed['id'],
                    threshold_hz=25.,readout_gate_fraction=.75,native_seed=20261101,
                    batch=batch['index'],slot=slot,physical_native_path=dict(
                        ref='owner/exact-v1',version=1,batch=batch['index'],slot=slot,seed=20261101)))
    def verify(values):
        return validate_subset_rows(values,capsule,fixed,readout,plan['coverage'],neural_seed=20261101)
    result,_=verify(rows)
    assert result['native_data_paths']==150 and not result['full_evaluation']
    with pytest.raises(ValueError,match='incomplete'):verify(rows[:-1])
    corrupted=copy.deepcopy(rows);first=corrupted[0]
    other=next(r for r in corrupted if r['index']==first['index'] and r['repeat']!=first['repeat'])
    other['slot']=other['expected_slot']=first['slot'];other['physical_native_path']['slot']=first['slot']
    with pytest.raises(ValueError,match='reused'):verify(corrupted)


def test_subset_gpu_contract_requires_its_new_actual_seed():
    from behavioral.research.intrinsic_gpu import neural_seed_for_job
    job=dict(native_plan=dict(stage='robust_subset_repeated',neural_seed=20261101),native_seed=20261101)
    assert neural_seed_for_job(job)==20261101
    with pytest.raises(ValueError,match='explicit fresh'):
        neural_seed_for_job(dict(job,native_seed=1729))


@pytest.mark.parametrize('k',[3,4])
def test_full_slot_subset_pairs_every_image_repeat_to_the_full_reference(k):
    from behavioral.research.repeated_plan import make_repeated_plan
    from behavioral.research.repeated_scope import reconstruct_repeated_plan
    capsule=Capsule(k);candidate=setting();sources=[f'{c}/{i}' for c in range(k) for i in range(10)]
    full=make_repeated_plan(capsule,f'{k}class',candidate,neural_seed=20261101)
    wanted={(i['index'],i['repeat']):slot for batch in full['batches'][2:] for slot,i in enumerate(batch['items'])
            if i is not None and i['split']=='test_noisy' and i['source_id'] in sources}
    seen={}
    for shard in range(2):
        plan=make_subset_plan(capsule,f'{k}class',candidate,sources,neural_seed=20261101,shard_index=shard,
            shard_count=2,pairing='full_reference_slots_v1')
        job=dict(tasks=[f'{k}class'],native_plan=plan,native_seed=20261101,recurrent_fitting=False,
                 decision_readout=dict(threshold_hz=25.,gate_fraction=.75))
        assert reconstruct_repeated_plan(job,capsule)==plan
        for batch in plan['batches'][2:]:
            for slot,item in enumerate(batch['items']):
                if item is not None:
                    key=item['index'],item['repeat'];assert key not in seen
                    seen[key]=slot;assert item['expected_slot']==slot
    assert seen==wanted


def test_pairing_cannot_be_claimed_by_relabeling_a_packed_subset():
    capsule=Capsule(3);candidate=setting();sources=[f'{c}/{i}' for c in range(3) for i in range(10)]
    plan=make_subset_plan(capsule,'3class',candidate,sources)
    coverage=dict(plan['coverage'],native_pairing='full_reference_slots_v1');fixed=plan['batches'][0]['setting']
    rows=[]
    for b in plan['batches'][2:]:
        for slot,i in enumerate(b['items']):
            if i is not None:rows.append(dict(i,phase=b['phase'],setting=fixed,candidate=fixed['id'],threshold_hz=25.,
                readout_gate_fraction=.75,native_seed=20261101,batch=b['index'],slot=slot,
                physical_native_path=dict(ref='owner/packed',version=1,batch=b['index'],slot=slot,seed=20261101)))
    with pytest.raises(ValueError,match='full-reference native stream'):
        validate_subset_rows(rows,capsule,fixed,dict(threshold_hz=25.,gate_fraction=.75),coverage,neural_seed=20261101)
