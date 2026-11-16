from dataclasses import replace

import pytest

from tools import prepare_final_wang_R3_confirmation as plan


def candidate(task):
    parameters = replace(plan.repeats.original.incumbent(task), w_plus=1.61).to_dict()
    return dict(task=task, request_id="live-candidate", search_stage="initial", parameters=parameters,
                pooled_registration=dict(path="pooled", sha256="a"*64),
                starter_bank=dict(path="R1-bank", sha256="b"*64),
                feedback=dict(path="live-feedback", sha256="c"*64))


def test_W0_groups_matching_repeats_in_one_job():
    source = candidate("4class")
    request, = plan.planned_requests(source, ["yasharrshahir"])
    assert request["repeat_ids"] == [1, 2] and request["profile"] == "personal"
    assert request["parameters"] == source["parameters"] and request["reference_bank"] is None
    assert request["starter_R1_bank"] == source["starter_bank"]
    with pytest.raises(ValueError, match="one enrolled account"):
        plan.planned_requests(source, ["yasharrshahir", "ibrainbytes"])


def test_t11_uses_one_job_per_physical_seed_with_verified_reference(monkeypatch):
    source = candidate("3class")
    reference = dict(path="verified-R3", sha256="d"*64)
    monkeypatch.setattr(plan, "read_t11_certificate", lambda path: (reference, {}))
    first, second = plan.planned_requests(source, ["yasharrs", "yshahir"], reference["path"])
    assert first["repeat_ids"] == [1] and second["repeat_ids"] == [2]
    assert first["reference_bank"] == second["reference_bank"] == reference
    assert first["parameters"] == second["parameters"] == source["parameters"]
    with pytest.raises(ValueError, match="verified t11"):
        plan.planned_requests(source, ["yasharrs", "yshahir"])


@pytest.mark.parametrize("archive,promoted,match", [
    (True, True, "live R1 feedback"), (False, False, "exactly one promoted"),
])
def test_unselected_or_archive_score_cannot_create_request(tmp_path, archive, promoted, match):
    receipt = tmp_path / "feedback.json"
    plan.write_json(receipt, dict(status="R1_feedback_reviewed", task="3class", archive_replay=archive,
                                  R3_shortlist=[dict(promote_to_R3=promoted, score=dict(sha256="a"*64))]))
    output = tmp_path / "never_created"
    with pytest.raises(ValueError, match=match):
        plan.prepare(receipt, output, ["yasharrs", "yshahir"])
    assert not output.exists()


def test_two_promotions_require_exact_score_selection(tmp_path):
    receipt = tmp_path / "feedback.json"
    plan.write_json(receipt, dict(status="R1_feedback_reviewed", task="4class", archive_replay=False,
                                  R3_shortlist=[dict(promote_to_R3=True, score=dict(sha256=digest*64)) for digest in "ab"]))
    with pytest.raises(ValueError, match="score-sha256"):
        plan.live_selection(receipt)


def test_prepared_index_binds_starter_and_never_overwrites(tmp_path, monkeypatch):
    source = candidate("4class")
    registration = tmp_path / "pooled.json"
    plan.write_json(registration, {})
    source["pooled_registration"] = plan.bind(registration)
    monkeypatch.setattr(plan, "live_selection", lambda path, digest: source)
    monkeypatch.setattr(plan.repeats, "WORK", tmp_path)
    monkeypatch.setattr(plan, "RUNS", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(plan.repeats, "reference", lambda request, reg: (None, None, list(range(1440))))
    monkeypatch.setattr(plan.repeats, "grouped_reference", lambda rows: [(("stub", 1, batch, 123), []) for batch in range(72)])

    def pack(request, root, stamp):
        assert root.name == "final-wang-repeat-" + stamp
        body = plan.read(request)
        assert body["starter_R1_bank"] == source["starter_bank"]
        root.mkdir()
        receipt = root / "preparation.json"
        plan.write_json(receipt, dict(repeats=body["repeat_ids"], native_seed=123, native_paths=1440))
        return plan.bind(receipt)

    monkeypatch.setattr(plan.repeats, "prepare", pack)
    output = tmp_path / "index"
    index = plan.prepare(tmp_path / "feedback.json", output, ["ibrainbytes"])
    document = plan.read(plan.checked(index))
    assert document["candidate"]["starter_bank"] == source["starter_bank"]
    shard, = document["preparations"]
    assert shard["batches"] == 76 and shard["repeat_ids"] == [1, 2]
    assert document["remote_submissions"] == 0
    with pytest.raises(ValueError, match="new directory"):
        plan.prepare(tmp_path / "feedback.json", output, ["ibrainbytes"])
    assert plan.bind(output / "preparation_index.json") == index
