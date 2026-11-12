import numpy as np

from tools import audit_goal43_k4_legacy_conv3_potentials as audit


def test_early_summary_matches_duration_and_ignores_future_bins():
    ticks = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)
    overlap = audit.clock.window_overlap(ticks, audit.WINDOW_MS)
    assert overlap[:8].tolist() == [333, 334, 333, 333, 334, 333, 333, 167]
    values = np.zeros((2, 30, 3), dtype=np.uint16)
    values[:, 0] = 100
    values[:, 7] = 250
    expected = np.full((2, 3), (100 * 333 + 250 * 167) / 2500)
    np.testing.assert_allclose(audit.early_mean(values, overlap), expected)
    values[:, 8:] = 10000
    np.testing.assert_allclose(audit.early_mean(values, overlap), expected)


def test_pooled_gain_cannot_hide_failed_focal_or_easy_protections():
    def report(gain, easy):
        return dict(baseline_loss=1., probe_loss=1. - gain, gain=gain, fold_gains=[gain] * 3,
                    permutation_tail_fraction=.01,
                    cells=[dict(noise=noise, gain=easy) for noise in audit.LOW_NOISE for _ in range(4)])

    def arm(wrong, difficulty, easy):
        return dict(wrong_alternative=report(wrong, easy), difficulty=report(difficulty, easy))

    scores = {"potential": arm(.03, .02, .02), "spike": arm(.01, .01, .01), "W0": arm(.02, .02, .02)}
    focal = {key: {direction: dict(probe=loss, class_noise=.15) for direction in ("cup_to_pear", "pear_to_cup")}
             for key, loss in (("potential", .10), ("spike", .11), ("W0", .12))}
    assert audit.gates(scores, focal)["qualifies_separate_spike_compatible_probe"]
    focal["potential"]["pear_to_cup"]["probe"] = .12
    scores["potential"] = arm(.03, .02, .001)
    failures = audit.gates(scores, focal)
    assert failures["acceptance"]["vs_W0"]["pooled_wrong_Brier_positive_vs_both"]
    assert not failures["acceptance"]["both_focal_directions"]
    assert not failures["acceptance"]["easier_difficulty_nonworse_vs_all"]
    assert not failures["qualifies_separate_spike_compatible_probe"]
