from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from behavioral.research.selective_wang_native_jobs import collect_evaluation, evaluation_failures


@pytest.fixture
def evaluation(tmp_path):
    split = {"train_panel": [1, 5], "held": [7, 9]}
    seeds = [31, 32, 33]
    calibration_seeds = [11, 12]
    binding = {"selection": "locked"}
    available, failures = {}, {}

    def add_request(phase, ids, request_seeds):
        request = dict(schema="joint_fit_request_v1", task="3class", phase=phase, indices=ids,
                       seeds=request_seeds, arms={"reference": {}, "candidate": {}}, binding=binding)
        key = sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:28]
        directory = tmp_path / "jobs" / key
        directory.mkdir(parents=True)
        (directory / "request.json").write_text(json.dumps(dict(request, rates_sha256="extra")), encoding="utf-8")
        available[key] = dict(task="3class", endpoints={name: [dict(index=image, repeat=repeat, slot=slot)
                              for repeat in range(len(request_seeds)) for slot, image in enumerate(ids)]
                              for name in request["arms"]})
        return key

    receipt = dict(calibration_job=add_request("calibration", split["train_panel"], calibration_seeds),
                   held_jobs=[add_request("held", split["held"], [seed]) for seed in seeds],
                   aliases={"reference": "reference", "human": "candidate", "same": "candidate"},
                   binding=binding, calibration_seeds=calibration_seeds)
    legacy = SimpleNamespace(result=lambda work, key: available.get(key),
                             technical_failure=lambda work, key: failures.get(key),
                             endpoints=lambda result, name: result["endpoints"][name])
    return legacy, tmp_path, receipt, split, seeds, available, failures


def test_collect_combines_exact_seeds_and_recovers_aliases(evaluation):
    legacy, work, receipt, split, seeds, _, _ = evaluation
    banks = collect_evaluation(legacy, work, receipt, split, seeds, task="3class")
    assert set(banks) == {"reference", "human", "same"}
    rows = banks["human"]
    assert [(row["repeat"], row["seed"]) for row in rows if row["index"] == 7] == list(enumerate(seeds))
    assert [(row["repeat"], row["seed"]) for row in rows if row["index"] == 1] == [(0, 11), (1, 12)]
    assert [dict(row, arm="same") for row in rows] == banks["same"]


def test_pending_or_technical_failure_has_no_partial_result(evaluation):
    legacy, work, receipt, split, seeds, available, failures = evaluation
    failed = receipt["held_jobs"][1]
    del available[failed]
    assert collect_evaluation(legacy, work, receipt, split, seeds) is None
    assert evaluation_failures(legacy, work, receipt) == {}
    failures[failed] = {"status": "technical_failure", "failure": "test"}
    assert collect_evaluation(legacy, work, receipt, split, seeds) is None
    assert evaluation_failures(legacy, work, receipt) == failures


def test_reordered_jobs_and_changed_endpoints_are_rejected(evaluation):
    legacy, work, receipt, split, seeds, available, _ = evaluation
    bad_receipt = dict(receipt, held_jobs=list(reversed(receipt["held_jobs"])))
    with pytest.raises(ValueError, match="locked evaluation"):
        collect_evaluation(legacy, work, bad_receipt, split, seeds)

    key = receipt["held_jobs"][0]
    endpoint = available[key]["endpoints"]["candidate"][0]
    endpoint["slot"] = 20
    with pytest.raises(ValueError, match="unpaired native endpoint"):
        collect_evaluation(legacy, work, receipt, split, seeds)

    path = work / "jobs" / key / "request.json"
    request = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(request, seeds=[99])), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen key"):
        collect_evaluation(legacy, work, receipt, split, seeds)


def test_cuda_result_must_bind_the_exact_request(evaluation):
    legacy, work, receipt, split, seeds, available, _ = evaluation
    key = receipt["held_jobs"][0]
    job = work / "jobs" / key
    attempt = job / "gpu" / "attempt-test"
    attempt.mkdir(parents=True)
    prepared = dict(work_sha256="test-work", request_sha256=sha256((job / "request.json").read_bytes()).hexdigest())
    payload = json.dumps(prepared).encode()
    plan = attempt / "plan.json"
    plan.write_bytes(payload)
    result = available[key]
    result.update(schema="joint_fit_result_v1", plan_sha256=sha256(payload).hexdigest(), work_sha256="test-work")
    assert collect_evaluation(legacy, work, receipt, split, seeds)

    result["work_sha256"] = "other-work"
    with pytest.raises(ValueError, match="not bound to its frozen request"):
        collect_evaluation(legacy, work, receipt, split, seeds)
