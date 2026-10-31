from collections import Counter, defaultdict
from copy import deepcopy
import pytest
from tests.test_repeated_wang_plan import Capsule
from behavioral.research.parameter_screen import make_plan, memory_pair, qualified_pair, STAGE
from behavioral.research.repeated_scope import STAGES
from behavioral.pilot.gpu import validate_plan
from decision.extended import ExtendedCircuit
from tools.collect_robust_wang import reconstruct_plan


@pytest.mark.parametrize('k', [3, 4])
def test_intrinsic_r3_screen_pairs_real_paths_without_weakening_confirmation(k):
    capsule = Capsule(k); capsule.cases['reference-global-temporal'] = capsule.cases['locked']
    candidates = memory_pair(f'{k}class')
    plan = make_plan(capsule, f'{k}class', candidates)
    validate_plan(plan)
    assert plan['stage'] == STAGE and STAGE not in STAGES
    assert plan['coverage']['native_repeats_per_image'] == 3
    assert not plan['coverage']['full_evaluation'] and not plan['full_human_fit_acceptance_met']
    paths = defaultdict(list); controls = Counter(); slots = defaultdict(set)
    for batch in plan['batches']:
        for slot, item in enumerate(batch['items']):
            if item is None: continue
            if 'control' in item:
                controls[batch['setting']['id']] += 1; continue
            assert item['split'] == 'test_noisy' and item['noise_level'] > 0
            assert slot == item['expected_slot']
            paths[batch['setting']['id']].append((item['index'], item['repeat'], slot))
            slots[batch['setting']['id'], item['index']].add(slot)
    assert set(controls.values()) == {40}
    assert paths[candidates[0]['id']] == paths[candidates[1]['id']]
    assert all(len(v) == 3 for v in slots.values())
    assert len(paths[candidates[0]['id']]) == 150*k
    assert len(plan['batches']) == 64  # five noise levels, two class-balanced base batches/noise
    changed = [key for key in ExtendedCircuit.__dataclass_fields__
               if candidates[0]['circuit'][key] != candidates[1]['circuit'][key]]
    assert changed == ['tau_nmda_ms']
    assert reconstruct_plan(dict(native_plan=plan,tasks=[f'{k}class']),capsule)==plan


def test_same_physical_source_plan_is_independent_of_human_outcomes_and_does_not_add_clean_data():
    capsule = Capsule(3); capsule.cases['reference-global-temporal'] = capsule.cases['locked']
    plan=make_plan(capsule,'3class',memory_pair('3class'))
    assert not plan['human_outcomes_included'] and not plan['independent_final_test']
    assert plan['coverage']['images_per_circuit']==150
    assert plan['coverage']['native_image_paths_per_circuit']==450
    assert set(plan['parameter_order'])==set(ExtendedCircuit.__dataclass_fields__)


def test_historical_mapping_alias_is_preserved_without_substituting_another_connector():
    capsule=Capsule(3);capsule.cases['activation-linear_temporal']=capsule.cases['locked']
    pair=memory_pair('3class','activation-linear_temporal')
    plan=make_plan(capsule,'3class',pair)
    assert all(b['setting']['evidence_case']=='activation-linear_temporal' for b in plan['batches'])
    assert all(b['setting']['mapping_sha256']=='fixed' for b in plan['batches'])


def test_intrinsic_screen_cannot_hide_input_or_reference_changes():
    capsule = Capsule(3); capsule.cases['reference-global-temporal'] = capsule.cases['locked']
    candidates = memory_pair('3class')
    bad = deepcopy(candidates); bad[1]['gain'] = 16.
    with pytest.raises(ValueError, match='sensory input fixed'): make_plan(capsule, '3class', bad)
    bad = deepcopy(candidates); bad[0]['circuit'] = ExtendedCircuit(w_plus=1.7).to_dict()
    with pytest.raises(ValueError, match='actual original'): make_plan(capsule, '3class', bad)
    bad = deepcopy(candidates); bad[1]['circuit'] = ExtendedCircuit().to_dict()
    with pytest.raises(ValueError, match='actual intrinsic'): make_plan(capsule, '3class', bad)
    bad = deepcopy(candidates); bad[1]['circuit'] = ExtendedCircuit(tau_nmda_ms=200.).to_dict()
    with pytest.raises(ValueError, match='search domain'): make_plan(capsule, '3class', bad)


def test_measured_joint_nominee_changes_intrinsics_without_changing_input_or_replica_pairing():
    capsule=Capsule(4);capsule.cases['reference-global-temporal']=capsule.cases['locked']
    setting=dict(id='balance-05',circuit=ExtendedCircuit(tau_nmda_ms=150.,inhibition_scale=1.1,
                 background_scale=.95).to_dict(),evidence_case='reference-global-temporal',
                 gain=8.,contrast=1.,window_ms=1000.)
    pair=qualified_pair('4class','reference-global-temporal',setting)
    plan=make_plan(capsule,'4class',pair)
    actual={c['id']:[] for c in pair}
    for batch in plan['batches']:
        for slot,item in enumerate(batch['items']):
            if item is not None and 'control' not in item:
                actual[batch['setting']['id']].append((item['index'],item['repeat'],slot))
    assert actual['paired-original']==actual['qualified-balance-05']
    assert len(actual['paired-original'])==600
    assert pair[1]['circuit']==setting['circuit']
    for key,value in [('gain',16.),('contrast',2.),('window_ms',500.),('evidence_case','different')]:
        bad=dict(setting,**{key:value})
        with pytest.raises(ValueError,match='exact reference sensory'):qualified_pair('4class','reference-global-temporal',bad)
