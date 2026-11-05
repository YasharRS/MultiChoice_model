from pathlib import Path
from copy import deepcopy
import ast
import pytest
from tools import preflight_incumbent_repeat_compare_review02 as review


def proof(cpu=2.,wall=3.):
    return dict(schema='nominal',status='verified',background_crossings=0,
        controls=dict(rotating=dict(preferred=.6875,wall_seconds='scientific_nested_metadata')),
        actual_process_seconds=cpu,wall_seconds=wall)


def test_only_two_top_level_runtime_cost_differences_pass_and_both_are_saved():
    producer=proof(2.,3.);replayed=proof(1.5,2.5)
    actual=review.compare_nominal_proofs(producer,replayed)
    assert actual['all_other_fields_exact']
    assert actual['original_producer']==dict(actual_process_seconds=2.,wall_seconds=3.)
    assert actual['fresh_independent_replay']==dict(actual_process_seconds=1.5,wall_seconds=2.5)
    assert actual['ignored_exact_top_level_fields']==['actual_process_seconds','wall_seconds']
    assert actual['costs_discarded_or_zeroed'] is False


def test_scientific_or_nested_cost_named_field_changes_still_fail():
    for field in ('background_crossings','nested_wall'):
        producer=proof();replayed=deepcopy(producer)
        if field=='background_crossings':replayed[field]=1
        else:replayed['controls']['rotating']['wall_seconds']='changed'
        with pytest.raises(ValueError,match='scientific proof differs'):
            review.compare_nominal_proofs(producer,replayed)


def test_missing_zero_nonfinite_or_boolean_costs_cannot_be_hidden():
    producer=proof()
    for invalid in (0.,float('nan'),float('inf'),False):
        replayed=proof(invalid,3.)
        with pytest.raises(ValueError,match='positive finite'):
            review.compare_nominal_proofs(producer,replayed)
    missing=proof();missing.pop('wall_seconds')
    with pytest.raises(ValueError,match='keys/cost'):
        review.compare_nominal_proofs(producer,missing)


def test_unregistered_or_broadened_correction_is_rejected_before_input_inspection(monkeypatch):
    with pytest.raises(ValueError,match='prospective independent review registration'):
        review.review_policy(None,'no-native-file','no-output')
    reg=dict(schema=review.REVIEW_SCHEMA,status='registered_before_preflight_replay',
        allowed_exact_cost_fields=['actual_process_seconds','wall_seconds','background_crossings'])
    monkeypatch.setattr(review,'read',lambda _:reg)
    monkeypatch.setattr(review,'bind',lambda _:pytest.fail('Input inspection happened before review authorization'))
    with pytest.raises(ValueError,match='two explicitly registered'):
        review.review_policy('registration','no-native-file','no-output')


def test_clock_physics_input_and_embedded_job_verifiers_are_unchanged():
    original=Path(review.ROOT/'tools/preflight_incumbent_repeat_compare_jobs.py').read_text(encoding='utf-8')
    current=Path(review.__file__).read_text(encoding='utf-8')
    def function(source,name):
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        return ast.dump(node,include_attributes=False)
    for name in ('independent_input_check','anchor_input','embedded_job'):
        assert function(original,name)==function(current,name)
