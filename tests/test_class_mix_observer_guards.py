from pathlib import Path

import pytest

from tools.fit_class_mix_observers import prepared
from tools.screen_class_mix_native import inputs, GUARDS
from tools.seal_nmda_charge_image_review import write_new, meta


def test_failed_native_choice_guard_stops_before_human_parsing(tmp_path, monkeypatch):
    choice_policy = tmp_path/'choice_policy.json'; write_new(choice_policy, {})
    choices = tmp_path/'choices.json'
    guards = {g: True for g in GUARDS}; guards['max_response_bias'] = False
    write_new(choices, dict(registration=meta(choice_policy),
        eligible_for_matched_TRAIN_observer_calibration=False,
        native_controls_eligible=True, choice_guards=guards))
    review = tmp_path/'review.json'
    write_new(review, dict(status='verified', producer=meta(choices), registration=meta(choice_policy),
        eligible_for_matched_TRAIN_observer_calibration=False,
        scope=dict(native_controls_eligible=True), choice_guards=guards))
    policy = tmp_path/'policy.json'; write_new(policy, dict(choice_policy=meta(choice_policy)))
    def forbidden(*args):
        pytest.fail('Failed choices must not start human target reconstruction or calibration')
    monkeypatch.setattr('tools.fit_class_mix_observers.inputs', forbidden)
    with pytest.raises(ValueError, match='no observer rescue'):
        prepared(policy, choices, review)


def test_incomplete_native_bank_stops_before_human_rows(tmp_path, monkeypatch):
    jobs = tmp_path/'jobs.json'; design = tmp_path/'design.json'
    write_new(jobs, {}); write_new(design, {})
    registration = tmp_path/'registration.json'
    write_new(registration, dict(source_sha256={}, choice_guards=list(GUARDS), nonworse_tolerance=1e-12,
        jobs_manifest=meta(jobs), design=meta(design)))
    bank = tmp_path/'bank.json'
    write_new(bank, dict(schema='verified_class_mix_fixed_Wang_source0_R3_v29', status='incomplete'))
    monkeypatch.setattr('tools.screen_class_mix_native.own_rows', lambda *args: pytest.fail('No human rows before verified full native bank'))
    with pytest.raises(ValueError, match='verified600-path'):
        inputs(registration, bank)
