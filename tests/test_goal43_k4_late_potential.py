import numpy as np
import pytest
import torch

from tools import build_goal43_k4_late_potential as builder
from tools import review_goal43_k4_late_potential as review


def test_late_voltage_exact_bins_threshold_and_past_latch_only():
    torch.set_num_threads(1)
    raw = torch.zeros((30, 400, 15, 15), dtype=torch.float32)
    threshold = torch.full((400,), 2.)
    raw[4, 1, 0, 0] = 3.
    raw[8, 1, 0, 0] = 1.
    raw[8, 1, 0, 1] = 2.
    raw[9, 1, 0, 1] = 1.
    raw[9, 2, 0, 0] = -1.
    raw[9, 3, 0, 1] = 3.
    latch = (raw > threshold[None, :, None, None]).to(torch.uint8).cummax(0).values
    output = builder.late_voltage(raw, latch, threshold, torch, np)
    assert output.shape == (2, 400)
    assert np.count_nonzero(output) == 2
    np.testing.assert_allclose(output[:, 1], [1. / 225., .5 / 225.])
    raw[10:] = 10.
    np.testing.assert_array_equal(builder.late_voltage(raw, latch, threshold, torch, np), output)


def test_worker_requires_both_original_early_cues_and_spike_parity():
    _, _, _, _, _, _, _, previous = builder.PREVIOUS.canary()
    source = builder.late_worker(previous)
    compile(source, "<goal43-k4-late-cue-test>", "exec")
    assert 'exact = exact_spike and exact_early' in source
    assert 'late_first_counts"] = array_identity(pooled3["global_sum"][8:10])' in source
    assert 'ticks[8:11].tolist() == FIXTURE["late_bin_edges_ticks"]' in source
    assert 'early_cues=np.stack' not in source


def test_collector_rejects_early_replay_or_spike_digest_mismatch():
    values = np.zeros((2, 400), dtype=np.float64)
    counts = np.zeros((2, 400), dtype=np.uint16)
    previous = dict(index=1, noise_level=.92, jpeg_sha256="sample",
                    expected_conv3={"global_sum": "g", "regional_sum": "r"}, expected_early_cues="prior")
    row = dict(index=1, noise_level=.92, jpeg_sha256="sample", exact_conv3=True, exact_early_cues=True,
               archived_conv3=previous["expected_conv3"], observed_conv3=previous["expected_conv3"],
               observed_early_cues="prior", late_voltage=review.array_identity(values),
               late_first_counts=review.array_identity(counts))
    review.verify_row(row, previous, values, counts)
    with pytest.raises(ValueError, match="early replay"):
        review.verify_row(dict(row, observed_early_cues="different"), previous, values, counts)
    counts[0, 0] = 1
    with pytest.raises(ValueError, match="digest"):
        review.verify_row(row, previous, values, counts)
