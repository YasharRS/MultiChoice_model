import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import diagnose_shared_K3_connector_direction as d


def fixture_arrays():
    rng = np.random.default_rng(1947)
    phi = rng.normal(size=(100, 30, 12))
    weights = np.zeros((12, 3)); weights[:3] = np.eye(3)
    sources = [f"s{i//5}" for i in range(100)]
    folds = np.repeat(np.arange(20) % 5, 5)
    return phi, weights, sources, folds


def test_projection_removes_frozen_column_span():
    phi, w, _, _ = fixture_arrays()
    x, q = d.projected_early(phi, w)
    assert np.max(np.abs(x @ w)) < 1e-13
    assert q.shape == (12, 3)
    assert np.array_equal(x[:, 3:], phi[:, :6, 3:].mean(axis=1))


def test_only_first_six_bins_enter_fit():
    phi, w, _, _ = fixture_arrays()
    x, _ = d.projected_early(phi, w)
    phi[:, 6:] *= 1e6
    assert np.array_equal(x, d.projected_early(phi, w)[0])


def test_ridge_strength_is_training_gram_trace_without_grid():
    x = np.array([[1., 0.], [0., 2.], [1., 2.]])
    y = np.array([1., 2., 3.])
    coef, strength = d.ridge_direction(x, y)
    assert strength == np.trace(x.T@x)/2
    assert np.allclose((x.T@x+strength*np.eye(2))@coef, x.T@y)


def test_known_feature_signal_beats_both_held_baselines():
    phi, w, sources, folds = fixture_arrays()
    y = 2*phi[:, :6, 6].mean(axis=1)
    result, _, _ = d.crossfit(phi, w, y, sources, folds)
    assert result["qualified"]
    assert result["aggregate_out_of_source"]["direction"]["MSE"] < .25*result["aggregate_out_of_source"]["null"]["MSE"]
    assert len(result["folds"]) == 5


def test_intercept_only_signal_does_not_qualify_direction():
    phi, w, sources, folds = fixture_arrays()
    result, _, _ = d.crossfit(phi, w, np.ones(100), sources, folds)
    assert not result["qualified"]
    assert result["aggregate_out_of_source"]["intercept_only"]["MSE"] == 0


def test_held_outcomes_cannot_change_that_fold_training_fit():
    phi, w, sources, folds = fixture_arrays()
    y = phi[:, :6, 6].mean(axis=1)
    first, _, _ = d.crossfit(phi, w, y, sources, folds)
    y[folds == 0] += 7
    second, _, _ = d.crossfit(phi, w, y, sources, folds)
    assert first["folds"][0]["train"] == second["folds"][0]["train"]
    assert first["folds"][0]["ridge_strength"] == second["folds"][0]["ridge_strength"]


def test_noise_variants_must_share_source_fold():
    phi, w, sources, folds = fixture_arrays()
    folds[0] = 1
    with pytest.raises(ValueError, match="leak"):
        d.crossfit(phi, w, np.zeros(100), sources, folds)


def test_original_source_folds_exact_and_disjoint():
    sources = [f"s{i//5}" for i in range(25)]
    unique = set(sources)
    original = {"tasks": {"3class": {"folds": {"source": [
        dict(fold=i, validation_ids=[f"s{i}"], train_ids=sorted(unique-{f"s{i}"})) for i in range(5)]}}}}
    folds, method = d.source_folds(sources, original)
    assert folds.tolist() == [i//5 for i in range(25)]
    assert method == "original_protocol_source_folds"
    bad = copy.deepcopy(original)
    bad["tasks"]["3class"]["folds"]["source"][0]["train_ids"].append("s0")
    with pytest.raises(ValueError, match="leak"):
        d.source_folds(sources, bad)


def test_duplicate_or_omitted_validation_source_rejected():
    sources = [f"s{i//5}" for i in range(25)]
    original = {"tasks": {"3class": {"folds": {"source": [
        dict(fold=i, validation_ids=["s0"], train_ids=[f"s{j}" for j in range(1,5)]) for i in range(5)]}}}}
    with pytest.raises(ValueError):
        d.source_folds(sources, original)


def test_full_schedule_bound_prevents_large_late_action():
    phi, w, _, _ = fixture_arrays()
    phi[:, 6:, 6] *= 1e5
    x, q = d.projected_early(phi, w)
    y = x[:, 6]
    a, b, changed, bound = d.bounded_direction(phi, w, x, q, y)
    assert np.array_equal(b, [0, 1, -1])
    assert np.max(np.abs(changed-phi@w)) <= bound["whole_schedule_action_limit"]*(1+1e-10)
    assert bound["scale"] < 1e-3
    assert np.linalg.norm(w.T@a) < 1e-12


def test_global_feature_rescaling_preserves_ridge_predictions():
    phi, w, _, _ = fixture_arrays()
    x, _ = d.projected_early(phi, w)
    y = x[:, 6]
    a, _ = d.ridge_direction(x, y)
    scaled, _ = d.ridge_direction(x*4, y)
    assert np.allclose(x@a, (x*4)@scaled, atol=1e-12)


def test_zero_projected_action_and_nonfinite_input_rejected():
    with pytest.raises(ValueError, match="No projected"):
        d.ridge_direction(np.zeros((10,3)), np.ones(10))
    phi, w, _, _ = fixture_arrays(); phi[0,0,0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        d.projected_early(phi, w)


def test_method_does_not_select_native_or_a_readout():
    assert d.METHOD["fixed_class_contrast"] == [0., 1., -1.]
    assert d.METHOD["early_bins"] == 6
    assert d.METHOD["total_bins"] == 30
    assert d.METHOD["ridge_relative_strength"] == 1
    assert d.METHOD["intercept_in_direction"] is False
    assert d.METHOD["physical_or_selection_acceptance"] is False


def test_deadline_stops_before_fold_fit():
    phi, w, sources, folds = fixture_arrays()
    with pytest.raises(ValueError, match="budget"):
        d.crossfit(phi, w, np.ones(100), sources, folds, deadline=0)


def choice_fixture():
    samples = [dict(source_id=f"s{i//5}", label=(i//5)%3, noise_level=[.68,.74,.8,.86,.92][i%5]) for i in range(540)]
    target = dict(task="3class", images=540, observations=10785, image_ids=list(range(540)),
        image_metadata={str(i):[s["source_id"],s["noise_level"],s["label"]] for i,s in enumerate(samples)})
    human, native = [], []
    for i,s in enumerate(samples):
        for person in range(19 if i<15 else 20):
            human.append(dict(task="3class", valid_choice="True", source_id=s["source_id"],
                noise_level=str(s["noise_level"]), subject_id=str(person), choice_vision="1",
                true_label_vision=str(s["label"]), valid_C="False"))
        for r in range(3):
            native.append(dict(index=i,repeat=r,source_id=s["source_id"],noise_level=s["noise_level"],
                label=s["label"],choice=1 if r<2 else -1,tie=r==2,timeout=False))
    return target,samples,native,human


def test_all540_choice_images_and_ties_remain_despite_invalid_C():
    target,samples,native,human = choice_fixture()
    residual,coverage = d.choice_residual(target,samples,native,human)
    assert np.allclose(residual,1/3)
    assert coverage["images"] == 540
    assert coverage["human_rows"] == 10785
    assert coverage["C_mask_applied_to_choice"] is False


@pytest.mark.parametrize("mutation", ["duplicate_native","duplicate_person","source_mismatch","missing_native"])
def test_choice_join_fails_closed(mutation):
    target,samples,native,human = choice_fixture()
    if mutation == "duplicate_native": native[-1] = dict(native[0])
    if mutation == "duplicate_person": human[-1] = dict(human[0])
    if mutation == "source_mismatch": native[0]["source_id"] = "foreign"
    if mutation == "missing_native": native.pop()
    with pytest.raises(ValueError):
        d.choice_residual(target,samples,native,human)
