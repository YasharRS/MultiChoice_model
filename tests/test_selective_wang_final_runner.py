from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("run_selective_wang_protocol")


@pytest.fixture
def folder():
    with TemporaryDirectory(prefix="final-wang-runner-test-") as path:
        yield Path(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_score(objective):
    guards = {name: {"delta": -.1} for name in ("choice_jsd", "accuracy_mae", "easy_accuracy_mae",
                                               "unresolved_fraction", "cow_to_dog")}
    return dict(objective=objective, native_controls_passed=True, guards=guards, round_one_sufficient=objective <= 1.,
                errors=dict.fromkeys(("choice_jsd", "accuracy_mae", "DT", "RT", "C"), objective))


def fake_search_study(runner, folder, ranks, *, reward_larger):
    scores, smokes, fits = {}, [], []
    point = runner.intrinsic.sobol(123)[0]

    def smoke_bank(label, memberships):
        smokes.append((label, list(memberships)))
        specs = [runner.make_spec(members, (1., 1., 4.), point, kind) for members, kind in memberships.items()]
        values = {spec["id"]: build_score(1. if not reward_larger else 1000. - len(spec["members"][0]))
                  for spec in specs}
        scores.update(values)
        write_json(folder / "banks" / f"{label}.json", {"label": label, "scores": values})
        return runner.rank_specs(specs, values, distinct_members=True)

    def fit(stage, spec):
        fits.append((stage, spec))
        return True, dict(spec=spec, score=scores[spec["id"]])

    study = SimpleNamespace(ranks=ranks, folder=folder, smoke_bank=smoke_bank, fit=fit,
                            legacy=SimpleNamespace(common=SimpleNamespace(read=read_json), write_json=write_json))
    return study, smokes, fits


def test_round_one_screens_at_most_eight_memberships_and_fits_only_two(runner, folder):
    rank = tuple(tuple(range(i * 675, (i + 1) * 675)) for i in range(3))
    ranks = runner.inputs.VisualRanks(rank, tuple(tuple(reversed(order)) for order in rank))
    study, smokes, fits = fake_search_study(runner, folder, ranks, reward_larger=False)
    state, winner = runner.round_one(study)

    assert state == "round_one_ready" and winner["score"]["round_one_sufficient"]
    assert [label for label, _ in smokes] == ["visual-initial", "visual-refinement"]
    assert [len(members[0]) for members in smokes[0][1]] == [16, 32, 64, 128]
    assert len(smokes[1][1]) == 4 and len(set(smokes[0][1] + smokes[1][1])) == 8
    assert len(fits) == 2 and all(stage == "round-one" for stage, _ in fits)


@pytest.mark.parametrize("sufficient", [True, False])
def test_round_two_runs_only_when_round_one_is_insufficient(runner, folder, monkeypatch, sufficient):
    study = SimpleNamespace(folder=folder, qualify=lambda: ("qualified", "job"),
                            legacy=SimpleNamespace(common=SimpleNamespace(read=read_json), write_json=write_json))
    visual = dict(spec={"id": "selected"}, score=build_score(.8 if sufficient else 1.2))
    guided = {"guided": True}
    calls = []
    monkeypatch.setattr(runner, "round_one", lambda study: ("round_one_ready", visual))

    def round_two(study, first):
        assert first is visual
        calls.append("round-two")
        return "round_two_ready", guided

    def final_report(study, first, second):
        assert first is visual and second is (None if sufficient else guided)
        calls.append("report")
        return True

    monkeypatch.setattr(runner, "round_two", round_two)
    monkeypatch.setattr(runner, "final_report", final_report)
    assert runner.run_study(study, prepare_only=False) == "complete"
    assert calls == (["report"] if sufficient else ["round-two", "report"])
    assert read_json(folder / "round_one_gate.json") == dict(sufficient=sufficient,
        objective=.8 if sufficient else 1.2, threshold=1., spec_id="selected")


def test_guided_round_uses_noisy_humans_and_attempts_beyond_128(runner, folder, monkeypatch):
    rank = tuple(tuple(range(i * 300, (i + 1) * 300)) for i in range(3))
    ranks = runner.inputs.VisualRanks(rank, rank)
    study, smokes, fits = fake_search_study(runner, folder, ranks, reward_larger=True)
    study.k = 3
    study.all_ids = list(range(6))
    study.data = SimpleNamespace(human=np.full((6, 4, 6), 1 / 3), first_bin=np.ones((6, 1)))
    study.labels, study.noise = [0, 0, 1, 1, 2, 2], [.68, .92] * 3
    seen_sizes = []

    def guided(first_bin, supplied_ranks, labels, noise, ids, choices, size, incumbent, seen):
        assert first_bin is study.data.first_bin and supplied_ranks is ranks and ids == study.all_ids
        np.testing.assert_allclose(choices, np.full((6, 3), 1 / 3))
        seen_sizes.append(size)
        candidate = tuple(tuple(order[-min(size, len(order)):]) for order in supplied_ranks.margin)
        return {candidate: .3} if candidate not in seen else {}

    monkeypatch.setattr(runner.inputs, "guided_memberships", guided)
    state, winner = runner.round_two(study, None)
    assert state == "round_two_ready" and len(fits) == 2
    assert seen_sizes == [16, 32, 64, 128, 256, 512]
    assert [label for label, _ in smokes] == [f"guided-size-{size}" for size in seen_sizes]
    assert len(winner["spec"]["members"][0]) == 300


def test_bank_distinguishes_smoke_from_full_and_waits_for_all_paired_seeds(runner, folder, monkeypatch):
    study = object.__new__(runner.Study)
    study.folder = study.out = folder
    study.task, study.k = "3class", 3
    study.all_ids, study.calibration, study.smoke = list(range(8)), [0, 2], [3, 5]
    study.limits, study.data = {}, SimpleNamespace(rows=list(range(8)), human=None)
    study.materialize = lambda spec, seed, ids: (None, None)
    queued, scored = {}, []
    paused = {runner.FINAL_SEEDS[-1]}

    def queue(out, task, ids, seeds, arms, phase, *, binding):
        seed, = seeds
        key = runner.digest((ids, seeds, list(arms), binding))[:20]
        queued[key] = (ids, seed, arms, phase)
        return key

    def result(out, key):
        ids, seed, _, _ = queued[key]
        if seed in paused:
            return None
        return {"endpoints": [dict(index=i, repeat=0) for i in reversed(ids)]}

    def score(task, rows, human, paths, calibration, scoring, limits, *, native_controls):
        assert calibration == study.calibration and native_controls
        scored.append((paths, scoring))
        return build_score(.6)

    def read(path):
        return {} if path.name == "request.json" else read_json(path)

    study.legacy = SimpleNamespace(queue=queue, result=result, technical_failure=lambda *args: None,
                                   endpoints=lambda result, name: result["endpoints"], common=SimpleNamespace(read=read),
                                   write_json=write_json)
    monkeypatch.setattr(runner.intrinsic, "control_eligibility", lambda *args: True)
    monkeypatch.setattr(runner.report, "score_absolute", score)
    params = runner.intrinsic.sobol(123)[0]
    spec = runner.make_spec(((0,), (1,), (2,)), (1., 1., 4.), params, "test")

    smoke, _ = study.bank("smoke", [spec])
    assert smoke[spec["id"]]["objective"] == .6
    assert scored[-1][1] == study.smoke
    assert sorted(row["index"] for row in scored[-1][0]) == [0, 2, 3, 5]

    assert study.bank("final-comparison", [spec], seeds=runner.FINAL_SEEDS, full=True, keep_paths=True) == (None, None)
    assert len(scored) == 1
    paused.clear()
    full, native = study.bank("final-comparison", [spec], seeds=runner.FINAL_SEEDS, full=True, keep_paths=True)
    assert full[spec["id"]]["objective"] == .6 and scored[-1][1] == study.all_ids
    paths = native[spec["id"]]
    assert len(paths) == 3 * len(study.all_ids)
    assert {(row["repeat"], row["seed"]) for row in paths if row["index"] == 7} == set(enumerate(runner.FINAL_SEEDS))
    assert {phase for ids, _, _, phase in queued.values() if ids == study.all_ids} == {"held"}


def test_final_report_binds_matched_controls_but_keeps_test_noisy_descriptive(runner, folder, monkeypatch):
    point_a, point_b = runner.intrinsic.sobol(176)[:2]
    visual = dict(spec=runner.make_spec(((0,), (1,), (2,)), (1., .8, 2.), point_a, "visual"), score=build_score(1.3))
    guided = dict(spec=runner.make_spec(((3,), (4,), (5,)), (1., 1.2, 8.), point_b, "guided"), score=build_score(.8))
    requested = {}

    def bank(label, specs, *, seeds, full, keep_paths):
        assert label == "final-comparison" and seeds == runner.FINAL_SEEDS and full and keep_paths
        requested.update({spec["kind"]: spec for spec in specs})
        return {spec["id"]: build_score(.8) for spec in specs}, {spec["id"]: [] for spec in specs}

    def paired(task, rows, human, paths, before, after, calibration, score, limits):
        assert set((before, after)) <= set(paths) and score == [1, 2]
        return dict(matched_report_support=True, objective_delta=0.)

    study = SimpleNamespace(task="3class", folder=folder, bank=bank, calibration=[1], all_ids=[1, 2], limits={},
                            data=SimpleNamespace(rows=[], human=None), binding={"source": "frozen"},
                            legacy=SimpleNamespace(common=SimpleNamespace(read=read_json), write_json=write_json))
    monkeypatch.setattr(runner.report, "compare_paired", paired)
    assert runner.final_report(study, visual, guided)
    report = read_json(folder / "comparison.json")
    control = requested["fixed-sigma-gain-circuit"]
    assert control["members"] == visual["spec"]["members"]
    assert control["input"] == guided["spec"]["input"] and control["unit"] == guided["spec"]["unit"]
    assert report["evaluation"] == "descriptive" and not report["independent_generalization"]
    assert report["roles"]["scoring"]["id"] == "test_noisy"
    assert report["comparisons"]["round_two_vs_gain_sigma_control"]["matched_report_support"]
    assert not report["round_one_sufficient"] and report["round_one_gate"]["replay_sufficient"]
    assert report["settings"]["incumbent"]["input_source"] == "frozen_visual_only_causal_kernel"
    assert report["settings"]["historical_same_input"]["circuit_source"] == "t11"


@pytest.mark.parametrize("last_eligible", [True, False])
def test_synthetic_qualification_resumes_exact_requests_then_falls_back(runner, folder, monkeypatch, last_eligible):
    receipts, results, exhausted, verified = {}, {}, {}, []
    schedules = {}

    def queue(out, task, indices, seeds, arms, phase, *, binding):
        rates, circuit = arms["reference"]
        request = dict(task=task, indices=indices, seeds=list(seeds), phase=phase,
                       circuit=circuit, binding=binding)
        key = runner.digest(request)[:28]
        path = out / "jobs" / key / "request.json"
        if key not in receipts:
            write_json(path, request)
            receipts[key] = request
            schedules[key] = rates
        else:
            assert path.read_bytes() == json.dumps(receipts[key]).encode()
        return key

    def verify(out, key, result, request):
        assert request == receipts[key] and result == results[key]
        verified.append(key)

    legacy = SimpleNamespace(queue=queue, result=lambda out, key: results.get(key),
                             technical_failure=lambda out, key: exhausted.get(key),
                             common=SimpleNamespace(read=read_json))
    monkeypatch.setattr(runner, "_verify_remote_result", verify)
    monkeypatch.setattr(runner.intrinsic, "control_eligibility", lambda result, arm, k: result["passes"])
    def qualify():
        return runner.native_qualification(legacy, folder, "4class", [0, 4], [1, 7])

    status, first = qualify()
    assert status == "qualification_pending" and list(receipts) == [first]
    assert receipts[first]["binding"] == dict(protocol=runner.SCHEMA, use="synthetic_physical_qualification")
    assert receipts[first]["circuit"] == runner.intrinsic.circuit([.5] * 8)
    assert qualify() == (status, first) and len(receipts) == 1

    results[first] = {"passes": False}
    status, second = qualify()
    assert status == "qualification_pending" and list(receipts) == [first, second]
    assert receipts[second]["binding"]["prior"] == dict(job=first, status="qualification_controls_failed")
    assert qualify() == (status, second) and len(receipts) == 2

    exhausted[second] = dict(status="technical_failure", attempt=3)
    status, third = qualify()
    assert status == "qualification_pending" and list(receipts) == [first, second, third]
    assert receipts[third]["binding"]["prior"] == dict(job=second, status="qualification_technical_failure")
    results[third] = {"passes": last_eligible}
    expected = "qualified" if last_eligible else "qualification_controls_failed"
    assert qualify() == (expected, third) and len(receipts) == 3
    assert set(verified) == {first, third}
    assert all(row["phase"] == "reference" and row["indices"] == [0, 1, 4, 7] for row in receipts.values())
    assert len({runner.digest(row["circuit"]) for row in receipts.values()}) == 3
    for rates in schedules.values():
        np.testing.assert_array_equal(rates, schedules[first])
