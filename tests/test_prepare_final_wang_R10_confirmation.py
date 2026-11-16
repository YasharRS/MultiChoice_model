from pathlib import Path

import pytest

from tools import prepare_final_wang_R10_confirmation as plan


def document(root, name, value):
    path = root / name
    plan.write_json(path, value)
    return plan.bind(path)


def test_W0_assignments_cover_all_remaining_in_bounded_seed_groups():
    accounts = ["ibrainbytes", "aahm18766", "barekati77"]
    groups = plan.assignments("4class", accounts, list(plan.REMAINING))
    assert groups == [(accounts[0], [3, 4, 5]), (accounts[1], [6, 7]), (accounts[2], [8, 9])]
    assert plan.assignments("4class", accounts[:1], list(plan.REMAINING))[0][1] == [3, 4, 5]
    with pytest.raises(ValueError, match="enough available accounts"):
        plan.assignments("4class", accounts[:1], list(plan.REMAINING), list(plan.REMAINING))


def test_t11_uses_one_actual_seed_per_enrolled_account():
    accounts = ["yshahir", "barekati77"]
    assert plan.assignments("3class", accounts, list(plan.REMAINING)) == [
        ("yshahir", [3]), ("barekati77", [4]),
    ]
    assert plan.assignments("3class", accounts, [5, 8, 9], [8, 9]) == [
        ("yshahir", [8]), ("barekati77", [9]),
    ]
    with pytest.raises(ValueError, match="distinct enrolled"):
        plan.assignments("3class", [accounts[0]]*2, list(plan.REMAINING))
    with pytest.raises(ValueError, match="distinct remaining"):
        plan.assignments("3class", accounts, [5, 8, 9], [4, 5])


@pytest.mark.parametrize("eligible,objective", [(False, "expected"), (True, "different")])
def test_unqualified_or_foreign_R3_review_rejected_before_artifact_use(tmp_path, eligible, objective):
    receipt = document(tmp_path, "bad_review.json", dict(status="R3_reviewed_paired_full_corpus",
        eligible_to_lock=eligible, contributed_to_R1_BO=False,
        pooled_score=dict(registration=objective, task="4class", repeats=3)))
    with pytest.raises(ValueError, match="qualifying paired R3"):
        plan.confirm_candidate(Path(receipt["path"]), ("expected", {}, {}, {}), "4class", [])


def test_no_automatic_reference_fallback(tmp_path):
    with pytest.raises(ValueError, match="Record the actual reason"):
        plan.confirm_reference(tmp_path / "score.json", "", (), "4class", None)


def test_t11_requires_actual_R10_reference(monkeypatch):
    monkeypatch.setattr(plan, "read_t11_certificate", lambda path: ({}, {"repeats_per_image": 3}))
    with pytest.raises(ValueError, match="R3 reference certificate"):
        plan.reference_evidence("3class", {}, "only_R3")
    with pytest.raises(ValueError, match="frozen registration"):
        plan.reference_evidence("4class", {}, "wrong_reference")


@pytest.fixture
def exact_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(plan.repeats, "WORK", tmp_path)
    parent = tmp_path / "candidate"
    parent.mkdir()
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(plan, "RUNS", runs)
    objective = document(tmp_path, "objective.json", {})
    pooled = document(tmp_path, "pooled.json", {})
    starter = document(tmp_path, "starter.json", {})
    certificate = document(tmp_path, "certificate.json", {})
    endpoints = document(tmp_path, "endpoints.json", {})
    lock = document(parent, plan.LOCK_NAME, dict(schema=plan.LOCK_SCHEMA, status="locked",
        identity_kind="paired_R3_candidate", remaining_repeat_ids=list(plan.REMAINING), task="3class",
        objective=objective, pooled_registration=pooled, starter_bank=starter,
        reference_R10=dict(certificate=certificate, endpoints=endpoints),
        request_id="candidate", search_stage="initial", parameters={"w_plus": 1.65}))

    def reference(request, registration):
        assert request["reference_bank"] == certificate
        return endpoints, None, [{"seed": 300 + request["repeat_ids"][0]}]

    def grouped_reference(rows):
        return [(("gpu", 1, 0, rows[0]["seed"]), [])]

    def prepare(request, root, stamp):
        data = plan.read(request)
        assert data["starter_R3_bank"] == starter and data["fit_identity_lock"] == lock
        assert root == runs / ("final-wang-repeat-" + stamp)
        root.mkdir()
        return document(root, "preparation.json", dict(repeats=data["repeat_ids"], native_paths=1,
            native_seed=300 + data["repeat_ids"][0]))

    monkeypatch.setattr(plan.scorer, "open_lock", lambda path: (objective, {"pooled_registration": pooled}, {}, {}))
    monkeypatch.setattr(plan.repeats, "reference", reference)
    monkeypatch.setattr(plan.repeats, "grouped_reference", grouped_reference)
    monkeypatch.setattr(plan.repeats, "prepare", prepare)
    return Path(lock["path"]), parent


def test_check_only_writes_nothing(exact_lock):
    lock, parent = exact_lock
    result = plan.prepare_wave(lock, parent / "dry_run", ["yshahir"], [4], check_only=True)
    assert result["repeat_ids"] == [4] and not (parent / "dry_run").exists()
    assert sorted(p.name for p in parent.iterdir()) == [plan.LOCK_NAME]


def test_wave_reservation_is_immutable_and_prevents_overlapping_seeds(exact_lock):
    lock, parent = exact_lock
    index = plan.prepare_wave(lock, parent / "wave_01", ["yshahir"])
    result = plan.read(plan.checked(index))
    assert result["status"] == "prepared_not_submitted" and result["remote_submissions"] == 0
    assert result["preparations"][0]["repeat_ids"] == [3]
    assert result["preparations"][0]["native_seed"] == 303
    assert result["unreserved_repeat_ids"] == [4, 5, 6, 7, 8, 9]
    assert plan.prepare_wave(lock, parent / "wave_02", ["barekati77"], check_only=True)["repeat_ids"] == [4]
    with pytest.raises(ValueError, match="distinct remaining"):
        plan.prepare_wave(lock, parent / "overlap", ["barekati77"], [3], check_only=True)
    with pytest.raises(ValueError, match="fresh wave directory"):
        plan.prepare_wave(lock, parent / "wave_01", ["yshahir"])
    assert plan.bind(parent / "wave_01" / "preparation_index.json") == index
