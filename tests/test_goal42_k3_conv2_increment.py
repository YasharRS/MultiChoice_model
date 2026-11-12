"""Check source-respecting shuffles, identical-block parity and focal rival recovery."""

import numpy as np
import pytest

from tools import audit_goal42_k3_conv2_increment as audit


def fixture():
    samples = [
        dict(source_id=f"{label}-{source}", label=label, noise_level=noise)
        for label in range(3) for source in range(6) for noise in audit.probe.LEVELS
    ]
    return samples, np.arange(len(samples))


def test_shuffle_keeps_entire_noise_profile_in_original_class_and_fold():
    samples, ids = fixture()
    labels, noise, cells, inner, shuffled = audit.group_rows(samples, ids)
    np.testing.assert_array_equal(cells[shuffled], np.broadcast_to(cells, shuffled.shape))
    np.testing.assert_array_equal(inner[shuffled], np.broadcast_to(inner, shuffled.shape))
    np.testing.assert_array_equal(noise[shuffled], np.broadcast_to(noise, shuffled.shape))
    donor = np.array([row["source_id"] for row in samples])[shuffled].reshape(-1, len(ids) // 5, 5)
    assert np.all(donor == donor[..., :1])
    assert set(labels) == {0, 1, 2}
    assert np.any(shuffled[1:] != ids)

    samples[0]["noise_level"] = .74
    with pytest.raises(ValueError, match="every original noise"):
        audit.group_rows(samples, ids)


def test_duplicate_layer_reproduces_registered_raw_conv3_predictions():
    samples, ids = fixture()
    label, _, cells, inner, shuffled = audit.group_rows(samples, ids)
    rng = np.random.default_rng(2)
    feature = rng.normal(size=(len(ids), 10))
    y = rng.dirichlet([5., 3., 4.], size=len(ids))[shuffled[:7]]
    actual = audit.predictions(feature, feature, feature, y, label, cells, inner)
    np.testing.assert_array_equal(actual[audit.CANDIDATE], actual["raw_Conv3"])
    old = audit.probe.evaluate_stage(feature, y, label, cells, inner)
    difficulty, alternatives, wrong = audit.probe.losses(actual["raw_Conv3"], y, label)
    np.testing.assert_allclose(old["difficulty"]["probe_loss"], difficulty[0].mean(), atol=1e-15, rtol=0.)
    np.testing.assert_allclose(old["wrong_alternative"]["probe_loss"],
                               alternatives[0].sum() / wrong[0].sum(), atol=1e-15, rtol=0.)


def test_focal_share_and_protections_distinguish_wrong_option_from_difficulty():
    samples, ids = fixture()
    label, noise, cells, inner, _ = audit.group_rows(samples, ids)
    actual = np.empty((21, len(ids), 3))
    wrong = np.empty_like(actual)
    for i, correct in enumerate(label):
        actual[:, i, :] = np.roll([.6, .3, .1], int(correct))
        wrong[:, i, :] = np.roll([.6, .1, .3], int(correct))
    candidate = actual.copy()
    candidate[1:] = wrong[1:]
    options = dict.fromkeys(audit.ARMS, wrong)
    options[audit.CANDIDATE] = candidate
    results, primary, gates = audit.evaluate(options, actual, label, noise, cells, inner)
    assert results[audit.CANDIDATE]["focal"]["human_dog_conditional_share"] == pytest.approx(.75)
    assert results[audit.CANDIDATE]["focal"]["dog_absolute_error"] < 1e-12
    assert results["raw_Conv3"]["focal"]["dog_absolute_error"] == pytest.approx(.5)
    assert primary["paired_shuffle_tail"] == pytest.approx(1. / 21)
    assert all(gates.values())
