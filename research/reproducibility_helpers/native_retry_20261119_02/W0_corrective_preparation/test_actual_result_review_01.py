"""Reject corrupted native stream coverage or fabricated unique decisions."""
import copy
import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/filtered_wang_fit_20261118_01_independent/review_actual_W0_sensory_variance_fixed_R1_01.py')
spec = importlib.util.spec_from_file_location('W0_feedback_review_test', SOURCE)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)

def fixture():
    identity = dict(geometry=dict(geometry_sha256='geometry4000'), native_protocol=dict(protocol_sha256='strict25_500ms'))
    rows, images, batches = [], {}, []
    for start in range(0, 720, 20):
        batches.append([dict(index=i) for i in range(start, start+20)])
    for i in range(720):
        images[str(i)] = ['source'+str(i//5), .68, i%4]
        rows.append(dict(repeat=0, index=i, native_seed=2026110201, slot=i%20, total_neurons=4000,
            geometry_sha256='geometry4000', native_protocol_sha256='strict25_500ms',
            source_id=images[str(i)][0], noise_level=.68, label=i%4,
            choice=i%4, tie=False, timeout=False, L_s=.08))
    return rows, dict(image_metadata=images), identity, dict(repeats=[dict(repeat=0, seed=2026110201, batches=batches)])

def test_valid_full_paired_R1_and_explicit_undefined_outcomes():
    rows, target, identity, plan = fixture()
    rows[0].update(choice=-1, tie=True, L_s=None)
    rows[1].update(choice=-1, timeout=True, L_s=None)
    review.validate_rows(rows, target, identity, plan)

@pytest.mark.parametrize('change', ['missing', 'duplicate', 'seed', 'slot', 'geometry', 'metadata', 'undefined', 'latency'])
def test_foreign_or_incomplete_native_results_are_rejected(change):
    rows, target, identity, plan = fixture()
    if change == 'missing': rows.pop()
    elif change == 'duplicate': rows[-1] = copy.deepcopy(rows[0])
    elif change == 'seed': rows[0]['native_seed'] += 1
    elif change == 'slot': rows[0]['slot'] += 1
    elif change == 'geometry': rows[0]['total_neurons'] = 3000
    elif change == 'metadata': rows[0]['label'] = 3
    elif change == 'undefined': rows[0].update(choice=-1, tie=False, timeout=False)
    elif change == 'latency': rows[0]['L_s'] = float('nan')
    with pytest.raises(AssertionError):
        review.validate_rows(rows, target, identity, plan)

def test_lower_cost_does_not_hide_worse_response_bias(monkeypatch):
    reference = dict(J=1.5, metrics=dict(accuracy_mae=.09, choice_jsd=.05, max_response_bias=.06, tie_fraction=0., timeout_fraction=0.))
    candidate = dict(J=1.4, metrics=dict(accuracy_mae=.08, choice_jsd=.04, max_response_bias=.08, tie_fraction=0., timeout_fraction=0.))
    deltas = {key:candidate['metrics'][key]-reference['metrics'][key] for key in review.GUARDS}
    flags = {key:value<=1e-12 for key,value in deltas.items()}
    scope = dict(scores=dict(reference=reference, candidate=candidate), J_reference=1.5, J_candidate=1.4,
        five_guard_deltas=deltas, five_guards=flags, all_five_guards_noninferior=False,
        accepted=False, confidence_not_scored=True, no_fitted_choice_readout=True, no_fitted_DT_regression=True)
    monkeypatch.setattr(review, 'checked', lambda value:value)
    scalar = type('Scalar', (), {'compare_score':staticmethod(lambda left,right:None)})
    _, actual = review.compare_scope(reference, candidate, scope, scalar)
    assert not all(actual.values()) and actual['max_response_bias'] is False
    scope['five_guards']['max_response_bias'] = True
    with pytest.raises(AssertionError):
        review.compare_scope(reference, candidate, scope, scalar)


def test_full_frozen_R10_plan_does_not_turn_R1_rows_into_ten_repeats():
    rows, target, identity, plan = fixture()
    for rep in range(1, 10):
        future = copy.deepcopy(plan['repeats'][0])
        future['repeat'] = rep
        plan['repeats'].append(future)
    review.validate_rows(rows, target, identity, plan)

def test_duplicate_repeat_zero_in_physical_plan_is_rejected():
    rows, target, identity, plan = fixture()
    plan['repeats'].append(copy.deepcopy(plan['repeats'][0]))
    with pytest.raises(AssertionError):
        review.validate_rows(rows, target, identity, plan)
