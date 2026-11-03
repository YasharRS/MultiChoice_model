from copy import deepcopy
import pytest
from behavioral.research.native_step_plan import make_plan,dispatch,DATA_PHASE


@pytest.mark.parametrize('k',[3,4])
def test_restricted_head_transfer_preserves_three_actual_reference_slots_and_own_sources(k):
    from tests.test_shared_variability_native import inputs
    cap,reference,_=inputs(k);samples=cap.samples['test_noisy']
    all_sources={s['source_id']:s['label'] for s in samples}
    pilot=set()
    for label in range(k):pilot.update(sorted(s for s,c in all_sources.items() if c==label)[:12])
    indices=[i for i,s in enumerate(samples) if s['source_id'] in pilot]
    omitted={next(s for s in sorted(pilot) if all_sources[s]==c) for c in range(k)}
    allowed=sorted(pilot-omitted);names=['source_0__native_step_g025','source_0__native_step_g050']
    cap.human_contexts={n:dict(allowed_TRAIN_source_ids=allowed,context=n.split('__')[0],gamma_id=n.rsplit('_',1)[-1],gamma=.25 if n.endswith('025') else .5) for n in names}
    cap.cases.update({n:dict(mapping_sha256=n) for n in names})
    plan=make_plan(cap,f'{k}class',reference,indices,names)
    assert plan['coverage']['native_data_paths']==2*3*55*k
    assert plan['coverage']['native_repeats_per_image_per_head']==3
    seen={}
    for batch in plan['batches'][3:]:
        assert batch['phase']==DATA_PHASE
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            assert item['source_id'] in allowed and slot==item['expected_slot']
            seen.setdefault((batch['setting']['id'],item['index']),set()).add((item['repeat'],slot))
    assert all(len(v)==len({s for _,s in v})==3 for v in seen.values())
    assert all({r for r,_ in v}=={0,1,2} for v in seen.values())
    bad=deepcopy(plan);bad['batches'][3]['setting']['gain']*=2
    with pytest.raises(ValueError):dispatch(bad)
