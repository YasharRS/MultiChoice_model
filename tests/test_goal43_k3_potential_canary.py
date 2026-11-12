import numpy as np
import pytest
import torch

from tools import build_goal43_k3_potential_canary as builder


def test_variation_gate_separates_focal_and_anchor_stimuli():
    values = np.zeros((7, 2, 400), dtype=np.float64)
    values[1, 0, 0] = .5
    values[6, 1, 10] = .5
    values[6, 0, 20] = builder.SPREAD_FLOOR
    result = builder.feature_spread(values, builder.SPREAD_FLOOR, np)
    assert result["anchor_channels_above_floor"] == 1
    assert result["focal_channels_above_floor"] == 0
    assert result["focal_nonflat"] is False
    values[6, 0, 20] += builder.SPREAD_FLOOR / 2.
    result = builder.feature_spread(values, builder.SPREAD_FLOOR, np)
    assert result["focal_channels_above_floor"] == 1 and result["focal_nonflat"]
    values[5, 0, 20] = np.nan
    with pytest.raises(ValueError, match="Invalid seven-row"):
        builder.feature_spread(values, builder.SPREAD_FLOOR, np)


def test_summary_excludes_future_bins_fired_positions_and_negative_values():
    torch.set_num_threads(1)
    raw = torch.zeros((30, 400, 15, 15), dtype=torch.float32)
    thresholds = torch.full((400,), 10., dtype=torch.float32)
    raw[0, 0, 0, 0] = 5.
    raw[1, 0, 0, 0] = 11.
    raw[2:8, 0, 0, 0] = 5.
    raw[7, 1, 2, 3] = 7.
    raw[7, 1, 2, 4] = -3.
    wave = (raw > thresholds[None, :, None, None]).to(torch.uint8)
    latch = wave.cummax(dim=0).values
    first = latch.clone()
    first[1:] = latch[1:] - latch[:-1]
    overlap = builder.cues.early_overlap()
    assert overlap.tolist() == [333, 334, 333, 333, 334, 333, 333, 167]
    value = builder.cues.early_potential_summary(raw, latch, first, thresholds, overlap, torch, np)
    np.testing.assert_allclose(value[0, :2], [.5 * 333 / 2500 / 225, .7 * 167 / 2500 / 225])
    np.testing.assert_allclose(value[1, :2], [334 / 2500 / 225, 0.])
    assert np.count_nonzero(value) == 3
    raw[8:] = 10000.
    np.testing.assert_array_equal(value, builder.cues.early_potential_summary(
        raw, latch, first, thresholds, overlap, torch, np))


def test_notebook_worker_has_one_frozen_forward_and_blocks_focal_before_parity():
    code = builder.worker_source()
    compile(code, "<frozen-K3-canary-test>", "exec")
    assert code.count("model.intermediate(spikes)") == 1
    assert 'require(report["canary_passed"],' in code
    assert 'and [x["index"] for x in FIXTURE["rows"][5:]] == FIXTURE["focal_indices"]' in code
    assert '"early_cues.npz"' in code
    assert "pooled2" not in code
    assert "conv2_epoch_regional" not in code
