from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import run_final_wang_repeat_confirmation as runner


def document(path, value):
    runner.write_json(path, value)
    return runner.bind(path)


@pytest.fixture
def selection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.r3.repeats, "WORK", tmp_path)
    return dict(task="4class", request_id="candidate", parameters={"w_plus": 1.67}, search_stage="initial",
                starter_bank=document(tmp_path/"starter.json", {}),
                pooled_registration=document(tmp_path/"pooled.json", {}),
                objective=document(tmp_path/"objective.json", {}))


def wave(root, selection, lock, repeat_ids, account):
    root.mkdir()
    certificate = document(root/"request.json", dict(selection, account=account, fit_identity_lock=lock,
                           starter_R3_bank=selection["starter_bank"], reference_bank=None))
    native_paths = 720*len(repeat_ids)
    batches = 36*len(repeat_ids)+4
    shard = dict(account=account, repeat_ids=repeat_ids, native_paths=native_paths, native_seed=100, batches=batches)
    preparation = document(root/"preparation.json", dict(schema=runner.launcher.PAIRED_SCHEMA, request=certificate,
                           repeats=repeat_ids, native_seed=100, native_paths=native_paths))
    index = document(root/"preparation_index.json", dict(status="prepared_not_submitted", remote_submissions=0,
                     schema=runner.r10.WAVE_SCHEMA, task="4class", identity=lock, repeat_ids=repeat_ids, shards=[shard],
                     preparations=[dict(shard, preparation=preparation, request=certificate)]))
    return Path(index["path"])


def test_append_only_R10_waves_are_disjoint(tmp_path, selection, monkeypatch):
    lock = document(tmp_path/"identity.json", {})
    inputs = [wave(tmp_path/name, selection, lock, ids, account) for name, ids, account in (
        ("first", [3, 4], "account"), ("second", [5, 6, 7], "account"),
    )]
    monkeypatch.setattr(runner, "selected_identity", lambda indices, plans: (10, selection, lock, None))

    def load(path):
        prep = runner.read(path)
        request = runner.read(runner.checked(prep["request"]))
        batches = 36*len(prep["repeats"])+4
        return SimpleNamespace(repeats=tuple(prep["repeats"]), job=dict(account=request["account"],
            new_native_image_paths=prep["native_paths"], native_plan=dict(neural_seed=100, batches=[None]*batches)))

    monkeypatch.setattr(runner.launcher, "load_shard", load)
    report = runner.confirm(inputs, None, check_only=True)
    assert report["planned_repeat_ids"] == [3, 4, 5, 6, 7]
    assert report["unprepared_repeat_ids"] == [8, 9]
    assert not report["gpu_dispatch_requested"]

    overlap = wave(tmp_path/"overlap", selection, lock, [7, 8], "second-account")
    with pytest.raises(ValueError, match="one exact shard"):
        runner.prepared_shards([*inputs, overlap])


def test_unfinished_tier_preserves_shards_without_dispatch_or_score(tmp_path, selection, monkeypatch):
    first = document(tmp_path/"first.json", {})
    second = document(tmp_path/"second.json", {})
    static = (10, selection, first, [first, second], [first, second], set(range(3, 10)))
    monkeypatch.setattr(runner, "prepared_shards", lambda paths: static)
    statuses = {
        first["path"]: {"status": "verified", "eligible": True, "repeat_ids": [3, 4, 5], "bank": first},
        second["path"]: {"status": "paused_at_Kaggle_rate_limit", "repeat_ids": [6, 7, 8, 9]},
    }
    monkeypatch.setattr(runner, "collect_shard", lambda shard: statuses[shard["path"]])
    monkeypatch.setattr(runner, "dispatch", lambda *args: pytest.fail("no explicit --run"))
    monkeypatch.setattr(runner.repeats, "merge", lambda *args: pytest.fail("tier is incomplete"))
    report = runner.read(runner.checked(runner.confirm([], tmp_path/"report")))
    assert report["missing_repeat_ids"] == [6, 7, 8, 9]
    assert report["status"] == "incomplete_paired_repeats"
    assert report["shards"][0]["bank"] == first
    assert report["shards"][1]["status"] == "paused_at_Kaggle_rate_limit"


def test_complete_R3_uses_existing_pair_merge_and_review(tmp_path, selection, monkeypatch):
    recorded = document(tmp_path/"native_repeats.json", {})
    identity = document(tmp_path/"approved_R1_promotion.json", {})
    monkeypatch.setattr(runner, "prepared_shards", lambda paths: (3, selection, identity, [identity], [recorded], {1, 2}))
    monkeypatch.setattr(runner, "collect_shard",
                        lambda shard: dict(eligible=True, repeat_ids=[1, 2], bank=recorded))

    def merge(starter, shards, registration, output, tier):
        assert runner.bind(starter) == selection["starter_bank"]
        assert [runner.bind(shard) for shard in shards] == [recorded]
        assert runner.bind(registration) == selection["pooled_registration"]
        assert tier == 3
        output.mkdir()
        document(output/"bank.json", {"physical_parameters": selection["parameters"]})

    monkeypatch.setattr(runner.repeats, "merge", merge)
    monkeypatch.setattr(runner, "review_R3", lambda registration, bank, output: document(output,
                        dict(eligible_to_lock=True, bank=runner.bind(bank))))
    report = runner.read(runner.checked(runner.confirm([], tmp_path/"report")))
    assert report["status"] == "R3_paired_scored"
    assert report["eligible_to_lock"] is True
    assert report["contributed_to_R1_BO"] is False
    assert report["goal_complete"] is False


def test_complete_R10_scores_locked_candidate_once(tmp_path, selection, monkeypatch):
    first = document(tmp_path/"batch_one.json", {})
    second = document(tmp_path/"batch_two.json", {})
    identity = document(tmp_path/"identity_lock.json", {})
    monkeypatch.setattr(runner, "prepared_shards",
                        lambda paths: (10, selection, identity, [first, second], [first, second], set(range(3, 10))))
    monkeypatch.setattr(runner, "collect_shard", lambda shard: dict(eligible=True, bank=shard,
                        repeat_ids=[3, 4, 5] if shard == first else [6, 7, 8, 9]))

    def merge(starter, shards, registration, output, tier):
        assert tier == 10
        assert [runner.bind(shard) for shard in shards] == [first, second]
        output.mkdir()
        document(output/"bank.json", {"physical_parameters": selection["parameters"]})

    def score(objective, details, baseline, pooled, task, tier, *, bank):
        assert task == "4class" and tier == 10 and objective == selection["objective"]
        assert bank["physical_parameters"] == selection["parameters"]
        return dict(pooled_fit_accepted=False, J=1.3)

    monkeypatch.setattr(runner.repeats, "merge", merge)
    monkeypatch.setattr(runner.scorer, "open_lock", lambda path: (runner.bind(path), {}, {}, {}))
    monkeypatch.setattr(runner.scorer, "score", score)
    report = runner.read(runner.checked(runner.confirm([], tmp_path/"report")))
    assert report["status"] == "R10_paired_scored"
    assert report["pooled_fit_accepted"] is False
    assert report["identity"] == identity
    score_receipt = runner.read(runner.checked(report["score"]))
    assert score_receipt["identity"] == identity
    assert score_receipt["bank"] == report["bank"]
