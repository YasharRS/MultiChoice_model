from copy import deepcopy
from dataclasses import replace

import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research import final_wang_native as native
from decision.extended import ExtendedCircuit
from tools.build_final_wang_candidates import make_plan, render_worker, requests


def request(task="3class", **updates):
    center = native.incumbent(task)
    account, profile = ("yasharrs", "yasharrs") if task == "3class" else ("yasharrshahir", "personal")
    row = dict(task=task, account=account, profile=profile, request_id=f"trial-{task}", repeat_ids=[0],
               parameters=replace(center, w_plus=1.58).to_dict(), search_stage="initial")
    return dict(row, **updates)


def original(task):
    fixed = native.PROTECTED[task]
    center = native.incumbent(task).to_dict() if task == "3class" else ExtendedCircuit().to_dict()
    setting = dict(id="reference", mapping_sha256=fixed["mapping"], evidence_case=native.CASE, window_ms=1000.,
                   circuit=center, gain=fixed["gain"], contrast=fixed["contrast"])
    k = int(task[0])
    rows = []
    for label in range(k):
        for number in range(36):
            for noise in sorted(native.NOISES):
                index = len(rows)
                rows.append(dict(index=index, label=label, source_id=f"{label}/{number}", noise_level=noise,
                                 repeat=0, expected_slot=index % 20, split="test_noisy"))
    anchor = rows[:20]
    items = [[dict(control="background")]*20,
             [dict(control="equal"), *[dict(control="preferred")]*19], anchor,
             [row if slot % 2 == 0 else None for slot, row in enumerate(anchor)]]
    batches = [dict(index=index, items=v, setting=setting, phase=phase)
               for index, (v, phase) in enumerate(zip(items, native.TECHNICAL, strict=True))]
    for start in range(0, len(rows), 20):
        batches.append(dict(index=len(batches), items=rows[start:start+20], setting=setting, phase="old_images",
                            protected_ref=fixed["refs"][0], protected_batch=fixed["batch"]+start//20, protected_version=1))
    plan = dict(task=task, seed=1729, batch_size=20, neural_seed=native.SEED, human_outcomes_included=False,
                coverage=dict(image_indices=list(range(len(rows))), native_data_paths=len(rows),
                              native_repeats_per_image=1, final_R10_confirmation=False), batches=batches)
    plan["plan_sha256"] = fingerprint(plan)
    return plan


@pytest.mark.parametrize("task,count", [("3class", 31), ("4class", 40)])
def test_paired_plan_holds_identical_groups_and_reference_replays(task, count):
    baseline = original(task)
    plan = make_plan(baseline, request(task))
    assert len(plan["batches"]) == count
    assert plan["batches"][2:4] == baseline["batches"][2:4]
    for old, changed in zip(baseline["batches"][4:], plan["batches"][4:], strict=True):
        assert old["items"] == changed["items"] and old["protected_ref"] == changed["protected_ref"]
        assert old["protected_batch"] == changed["protected_batch"] and changed["phase"] == native.DATA
        assert changed["setting"]["mapping_sha256"] == old["setting"]["mapping_sha256"]
        assert native.physical_parameters(plan, changed).w_plus == 1.58


def test_rehash_cannot_hide_corrupted_slot():
    plan = make_plan(original("3class"), request())
    corrupted = deepcopy(plan)
    corrupted["batches"][-1]["items"][0]["expected_slot"] = 1
    corrupted["plan_sha256"] = fingerprint({key: value for key, value in corrupted.items() if key != "plan_sha256"})
    with pytest.raises(ValueError, match="physical replica slot"):
        native.dispatch(corrupted)


def test_only_registered_knobs_can_change_and_expansion_is_explicit():
    center = native.incumbent("3class")
    trial = replace(center, gaba_decay_ms=5.2).to_dict()
    with pytest.raises(ValueError, match="registered parameter"):
        native.candidate_parameters("3class", trial, "initial")
    assert native.candidate_parameters("3class", trial, "expanded")[1] == ["gaba_decay_ms"]
    with pytest.raises(ValueError, match="bounded domain"):
        native.candidate_parameters("3class", replace(center, w_plus=1.3).to_dict(), "initial")
    with pytest.raises(ValueError, match="registered parameter"):
        native.candidate_parameters("3class", replace(center, ampa_decay_ms=2.1).to_dict(), "expanded")


def test_wave_keeps_account_profiles_and_candidates_distinct():
    payload = dict(schema="final_wang_native_requests_v1", requests=[request(), request("4class")])
    assert len(list(requests(payload))) == 2
    payload["requests"][1]["profile"] = "yasharrshahir"
    with pytest.raises(ValueError, match="request identity"):
        list(requests(payload))


def test_generated_executor_dispatches_candidate_parameters_per_batch():
    worker = render_worker().decode()
    assert "model.run_args(RateSchedule(schedule), physical_parameters(plan, batch))" in worker
    assert "'TimedArray'" in worker and "physical_rate_mixture" not in worker
    assert "from behavioral.research.final_wang_native import" in worker
