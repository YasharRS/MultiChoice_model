from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from tools import fit_selective_conv3_wang as runner


def test_previews_and_expansion_smoke_are_inner_only():
    rows = [{"source_id": f"{name}-{view}-01"}
            for name, view in (("A", 1), ("A", 2), ("B", 1), ("C", 1), ("val", 1), ("held", 1))]
    split = dict(fold=0, train=[0, 1, 2, 3], validation=[4], held=[5], train_panel=[0], validation_panel=[4])

    def panel(stimuli, available, classes, seed):
        assert stimuli == rows and classes == 3
        assert available == [2, 3] and seed == (0, "selective-expansion")
        return [2]

    expansion = runner.smoke_split(SimpleNamespace(panel=panel), rows, "3class", split)
    assert expansion["validation"] == []
    assert runner.screen_indices(expansion) == [0, 2]
    assert runner.inner_indices(expansion) == split["train"]
    assert split["validation_panel"] == [4]

    normalized = np.full((6, 30, 3), 5.)
    normalized[4] = 100.
    normalized[5] = 12_000.
    rates = {"pool": {"normalized": normalized}}
    preview = runner.preview_rates(rates, split)
    assert preview["pool"]["normalized"]["inner_max_hz"] == 100.
    assert preview["pool"]["normalized"]["percentiles_hz"] == [[5.] * 5] * 3
    normalized[5] = np.nan
    assert runner.preview_rates(rates, split) == preview


def test_final_selection_is_frozen_before_held_and_gaussian_pairs_by_seed(monkeypatch):
    calls = []
    physical_rates = runner.physical_rates
    split = dict(fold=2, train_panel=[0, 1], held=[3, 4])
    rates = {name: dict(normalized=np.full((5, 30, 3), level), raw=np.full((5, 30, 3), level + 2))
             for name, level in (("visual", 20.), ("supervised", 25.))}
    data = SimpleNamespace(baseline=np.full((5, 30, 3), 15.))

    def model(candidate, sigma, unit):
        return dict(candidate=candidate, sigma_hz=sigma, fit=dict(unit=unit))

    visual, expanded = model("visual", 0., [.2] * 3), model("supervised", 4., [.8] * 3)
    raw = model("supervised", 4., [.5] * 3)
    choice = dict(visual=visual, expanded=expanded, final=expanded, raw_fit=raw, qualified_inner=True)

    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def queue(out, task, ids, seeds, arms, phase, *, binding):
        assert len(seeds) == 1 and 1 <= len(arms) <= 12
        calls.append((task, ids, seeds[0], arms, phase, binding))
        return f"native-{seeds[0]}"

    legacy = SimpleNamespace(FEEDBACK_SEEDS=(11,), SEEDS=(21, 22, 23), write_json=write_json, queue=queue,
                             circuit=lambda *args: args, rates_digest=lambda a: sha256(a.tobytes()).hexdigest())

    with TemporaryDirectory(prefix="wang-runner-test-") as scratch:
        folder = Path(scratch)

        def checked_schedules(schedule, ids):
            assert ids == split["held"]
            assert (folder / "selection.json").is_file()
            return physical_rates(schedule, ids)

        monkeypatch.setattr(runner, "physical_rates", checked_schedules)
        receipt = runner.evaluation(legacy, data, folder, "3class", split, rates, choice, folder)
        assert receipt["calibration_job"] == "native-11"
        assert receipt["held_jobs"] == ["native-21", "native-22", "native-23"]
        assert receipt["unavailable"] == {}
        assert receipt["aliases"]["final_normalized_refit"] == receipt["aliases"]["expanded_normalized_refit"]
        selected = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        assert receipt["binding"]["selection_sha256"] == runner.search.digest(selected)

    noisy_key = receipt["aliases"]["final_normalized_refit"]
    raw_key = receipt["aliases"]["final_raw_refit"]
    noiseless_key = receipt["aliases"]["final_without_gaussian"]
    assert noisy_key != noiseless_key
    expected = rates["supervised"]["normalized"] * runner.settings(expanded["fit"])["gain"]
    for task, ids, seed, arms, phase, binding in calls:
        assert task == "3class" and binding == receipt["binding"]
        assert (phase, ids) == (("calibration", [0, 1]) if seed == 11 else ("held", [3, 4]))
        np.testing.assert_array_equal(arms[noiseless_key][0][ids], expected[ids])
        np.testing.assert_array_equal(np.delete(arms[noiseless_key][0], ids, axis=0), 0.)
        assert not np.array_equal(arms[noisy_key][0][ids], expected[ids])
        # Away from physical bounds, the same seed gives both Gaussian arms
        # exactly the same offset relative to their own noiseless schedule.
        np.testing.assert_allclose(arms[noisy_key][0][ids] - expected[ids],
                                   arms[raw_key][0][ids] - rates["supervised"]["raw"][ids], atol=1e-12)
    assert not np.array_equal(calls[1][3][noisy_key][0], calls[2][3][noisy_key][0])


def test_native_screen_banks_keep_at_most_twelve_arms_and_only_inner_panels():
    calls = []
    split = dict(train=[0, 1], validation=[2], held=[3], train_panel=[0], validation_panel=[2])
    rates = {f"pool{i}": {"normalized": np.full((4, 30, 3), 8. + i)} for i in range(14)}
    specs = [(name, runner.FIXED, "normalized") for name in rates]

    def queue(out, task, ids, seeds, arms, phase, *, binding):
        assert task == "3class" and ids == [0, 2] and seeds == (45,) and phase == "search"
        assert len(arms) == len(binding["variants"])
        calls.append(len(arms))
        return f"batch-{len(calls)}"

    legacy = SimpleNamespace(SCREEN_SEED=(45,), queue=queue, circuit=lambda *args: args,
                             result=lambda *args: None, technical_failure=lambda *args: None)
    assert runner.score_bank(legacy, None, None, "3class", split, {}, None, rates, specs, {}, "stage-two") is None
    assert calls == [12, 2]
