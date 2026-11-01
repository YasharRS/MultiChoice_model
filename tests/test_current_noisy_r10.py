from copy import deepcopy
from collections import defaultdict
import pytest
from behavioral.research.current_noisy_r10 import make_plan,validate_rows,validate_union,NATIVE_SEED,PHASE
from behavioral.research.case_locked_readout import row_metadata
from tests.test_locked_full_pilot import setup


def rows(plan,candidate,policy,ref):
    result=[]
    for b in plan['batches'][2:]:
        for slot,i in enumerate(b['items']):
            if i is not None:result.append(dict(i,phase=b['phase'],batch=b['index'],slot=slot,
                setting=candidate,candidate=candidate['id'],threshold_hz=policy['threshold_hz'],
                readout_gate_fraction=policy['gate_fraction'],**row_metadata(policy),native_seed=NATIVE_SEED,
                physical_native_path=dict(ref=ref,version=1,batch=b['index'],slot=slot,seed=NATIVE_SEED)))
    return result


@pytest.mark.parametrize('k,shards',[ (3,2),(4,3)])
def test_all_noisy_stimuli_have_ten_real_disjoint_slots_across_shards(k,shards):
    c,s,p=setup(k);parts=[]
    for i in range(shards):
        plan=make_plan(c,f'{k}class',s,shard_index=i,shard_count=shards)
        part=rows(plan,s,p,f'user/shard{i}')
        assert not plan['coverage']['final_R10_confirmation']
        assert validate_rows(part,c,s,p,plan)['native_data_paths']==len(part)
        assert {r['split'] for r in part}=={'test_noisy'}
        parts.append(dict(plan=plan,rows=part))
    result=validate_union(parts,c,s,p)
    assert result['native_data_paths']==180*k*10
    assert result['final_R10_confirmation'] and not result['goal_complete']
    with pytest.raises(ValueError):validate_union(parts[:-1],c,s,p)
    wrong=deepcopy(parts);wrong[0]['rows'].append(wrong[0]['rows'][0])
    with pytest.raises(ValueError):validate_union(wrong,c,s,p)


def test_labels_and_human_outcomes_cannot_set_streams_or_the_fixed_model():
    c,s,p=setup();first=make_plan(c,'3class',s,shard_index=0,shard_count=2)
    for row in c.samples['test_noisy']:row['label']=(row['label']+1)%3;row['human_choice']=0
    second=make_plan(c,'3class',s,shard_index=0,shard_count=2)
    for a,b in zip(first['batches'],second['batches']):
        assert a['setting']==b['setting']
        assert [(i['source_id'],i.get('repeat'),i.get('expected_slot')) for i in a['items'] if i]==[
            (i['source_id'],i.get('repeat'),i.get('expected_slot')) for i in b['items'] if i]


def test_wrong_native_seed_or_readout_cannot_count_as_confirmation():
    c,s,p=setup();plan=make_plan(c,'3class',s,shard_index=0,shard_count=2)
    actual=rows(plan,s,p,'user/run')
    wrong=deepcopy(actual);wrong[0]['physical_native_path']['seed']=1729
    with pytest.raises(ValueError):validate_rows(wrong,c,s,p,plan)
    wrong=deepcopy(actual);wrong[0]['readout_dwell_ms']=100
    with pytest.raises(ValueError):validate_rows(wrong,c,s,p,plan)
