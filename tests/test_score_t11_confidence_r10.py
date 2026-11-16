"""Focused checks for the full-repeat extension of the locked t11 observer."""

from copy import deepcopy

import numpy as np
import pytest

from tools import score_t11_confidence_r10 as score


def row(repeat=0, *, choice=0, latency=.05, slot=0):
    return dict(task=score.TASK, setting={"id": "fixed"}, threshold_hz=20.,
                readout_rule="gated_sustained_same_winner", readout_dwell_ms=50.,
                readout_gate_fraction=.25, readout_margin_hz=0., split="test_noisy",
                source_id="cow/test", noise_level=.68, label=0, index=0,
                repeat=repeat, choice=choice, tie=False, timeout=choice == -1,
                L_s=latency, gap_hz=4., physical_native_path=dict(
                    ref="owner/exact", version=1, batch=repeat, slot=slot, seed=10 + repeat))


def test_requires_real_distinct_paths_and_exact_repeat_zero():
    original, repeated = row(), row(1)
    assert list(score.verify_coverage([original, repeated], [original], repeats=2)[0]) == [0, 1]
    repeated["physical_native_path"]["seed"] = 10
    with pytest.raises(ValueError, match="stream reuse"):
        score.verify_coverage([original, repeated], [original], repeats=2)
    repeated["physical_native_path"]["seed"] = 11
    edited = dict(original, gap_hz=9.)
    with pytest.raises(ValueError, match="original archived"):
        score.verify_coverage([edited, repeated], [original], repeats=2)
    with pytest.raises(ValueError, match="Incomplete"):
        score.verify_coverage([original], [original], repeats=2)
    foreign = deepcopy(repeated)
    foreign["setting"]["id"] = "foreign"
    with pytest.raises(ValueError, match="foreign exact t11"):
        score.verify_coverage([original, foreign], [original], repeats=2)


def test_strict_past_strength_and_no_confidence_on_omissions():
    at_first_bin_edge, later = [(score.INPUT_TICKS[i] - 500) * .0001 for i in (1, 2)]
    rows = [row(latency=at_first_bin_edge), row(1, latency=later), row(2, choice=-1)]
    rates = np.full((1, 30), 300.)
    rates[0, :2] = (1., 5.)
    features = score.past_features(rows, rates)
    n_a, n_b = np.diff(score.INPUT_TICKS)[:2]
    np.testing.assert_allclose(features.values, [np.log1p(1.), np.log1p((n_a + 5 * n_b) / (n_a + n_b)), np.nan])
    assert score.values_by_image(rows, [5, 45, np.nan]) == {0: 25.}
    with pytest.raises(ValueError, match="unique decisions"):
        score.values_by_image(rows, [5, 45, 60])
