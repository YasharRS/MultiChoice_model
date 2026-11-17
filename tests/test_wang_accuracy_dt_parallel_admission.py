from copy import deepcopy
import json

import pytest

from tools import run_wang_accuracy_dt_controller as controller
from tools import validate_wang_accuracy_dt_admission as validator


@pytest.fixture
def parallel_receipt(tmp_path):
    def write(name, data):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return controller.bind(path)

    task = "3class"
    registration = {"path": "sealed-registration", "sha256": "r" * 64}
    remote = dict(ref="alternate/wang-stage", owner="alternate", job="pilot", version=1)
    parameters = {"w_plus": 1.52}
    trial = dict(repeat_ids=[0], thresholds_hz=[25.0], parameters=parameters)
    request = dict(registration=registration, phase="train_full", trials=[trial])
    deployment = write("deployment", dict(task=task, phase="train_full", request=request,
        status="exact_private_v1", submission={"version_number": 1},
        job=dict(kernel_slug=remote["ref"], account=remote["owner"], job=remote["job"],
                 expected_version_number=1)))
    inventory = write("inventory", dict(ref=remote["ref"], account=remote["owner"],
        job=remote["job"], version_number=1, session_status="COMPLETE", backup_complete=True,
        listing_stale=False, listing_source="exact_version_session_outputs"))
    bank = write("bank", dict(phase="train_full", repeat_ids=[0], threshold_hz=25.0,
        status="native_controls_ineligible", endpoints=None, physical_trial_identity="native-physical",
        parameters=parameters, requests=deployment, inventory=inventory, remote=remote))
    review = write("review", dict(schema="wang_accuracy_dt_native_review_v1", task=task,
        registration=registration, raw_human_outcomes_used=False, requests=deployment,
        inventory=inventory, banks=[bank]))
    receipt = write("receipt", dict(schema="wang500_parallel_train_review_v1",
        references={task: {"registration": registration}},
        jobs={"alternate": dict(task=task, status="measured", remote_status="COMPLETE",
            review=review, deployment=deployment, remote=remote, physical_identity="native-physical",
            measurement={"path": str(tmp_path / "must-not-open"), "sha256": "0" * 64})}))
    validation = dict(schema="wang500_parallel_train_admission_validation_v1", task=task,
        registration=registration, held_outcomes_used=False, behavioral_scores_used=False)
    return receipt, task, registration, review, validation


def test_admit_negative_without_scores_once(parallel_receipt):
    receipt, task, registration, review, validation = parallel_receipt
    state = {"verified": [{"path": "prior-review"}], "decisions": ["sealed"], "state": "running"}
    calls = []

    def validate(known):
        calls.append(list(known))
        return validation

    assert controller.admit_parallel_train([receipt], state, task, registration, validate=validate)
    first = deepcopy(state)
    assert not controller.admit_parallel_train([receipt], state, task, registration, validate=validate)
    assert state == first
    assert state["decisions"] == ["sealed"]
    assert state["verified"] == [{"path": "prior-review"}, review]
    assert state["parallel_train_admissions"] == [
        dict(receipt=receipt, review=review, identity="native-physical", validation=validation)]
    assert calls == [state["verified"]]


@pytest.mark.parametrize("boundary", ["current", "pending_decision", "final_lock", "final"])
def test_existing_decision_boundaries_preclude_admission(boundary, parallel_receipt):
    receipt, task, registration, _, _ = parallel_receipt
    state = {"verified": [], boundary: "sealed"}
    before = deepcopy(state)

    def validate(_):
        pytest.fail("A sealed boundary must never consult new inputs")

    if boundary in {"current", "pending_decision"}:
        with pytest.raises(ValueError, match="before the next decision is sealed"):
            controller.admit_parallel_train([receipt], state, task, registration, validate=validate)
    else:
        assert not controller.admit_parallel_train([receipt], state, task, registration, validate=validate)
    assert state == before


def test_receipt_pin_and_catalog_failure_leave_state_unchanged(parallel_receipt):
    receipt, task, registration, _, _ = parallel_receipt
    state = {"verified": []}

    def duplicate(_):
        raise ValueError("duplicate physical result")

    with pytest.raises(ValueError, match="duplicate physical result"):
        controller.admit_parallel_train([receipt], state, task, registration, validate=duplicate)
    assert state == {"verified": []}
    invalid = receipt | {"sha256": "0" * 64}
    with pytest.raises(ValueError, match="sealed study evidence changed"):
        controller.admit_parallel_train([invalid], state, task, registration,
                                        validate=lambda _: pytest.fail("Invalid proof reached validator"))
    assert state == {"verified": []}


def test_episode_replays_already_sealed_next_decision(tmp_path, monkeypatch):
    step = tmp_path / "step_01"
    step.mkdir()
    next_path = step / "next.json"
    next_path.write_text('{"action":"waiting_existing_study","dispatch":null}')
    original_bytes = next_path.read_bytes()
    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps(dict(task="3class", preflight={"path": "unused"})))
    state = {"verified": [{"path": "prior-review"}], "decisions": []}
    monkeypatch.setattr(controller, "admit_parallel_train", lambda *a, **k: pytest.fail("Already sealed"))
    monkeypatch.setattr(controller, "numeric", lambda *a, **k: pytest.fail("Already planned"))
    controller.episode(tmp_path / "reference_state.json", ref, tmp_path, state, parallel_train=[{}])
    assert state["decisions"] == [controller.bind(next_path)]
    assert next_path.read_bytes() == original_bytes


def test_validator_rejects_held_bank_before_reading_endpoints(parallel_receipt, tmp_path, monkeypatch):
    _, task, registration, _, _ = parallel_receipt
    bank = tmp_path / "held.json"
    bank.write_text(json.dumps(dict(phase="all", endpoints={"path": "must-not-open"})))
    review = tmp_path / "held-review.json"
    review.write_text(json.dumps(dict(banks=[controller.bind(bank)])))
    monkeypatch.setattr(validator, "archive_study", lambda *a: (None, registration, None, {}, {}, {}, {"task": task}))
    monkeypatch.setattr(validator, "append_reviews", lambda *a: pytest.fail("Held bank reached catalog"))
    with pytest.raises(ValueError, match="bank with held stimuli"):
        validator.validate(None, None, [controller.bind(review)])
