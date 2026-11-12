import numpy as np
import torch

from tools import build_goal43_k4_potential_feasibility as feasibility


def test_threshold_relative_cue_is_causal_and_excludes_latched_positions():
    torch.set_num_threads(1)
    raw = torch.zeros((30, 400, 15, 15), dtype=torch.float32)
    threshold = torch.full((400,), 2., dtype=torch.float32)
    threshold[1] = 4.
    raw[0, 0, 0, 0] = 1.
    raw[1, 0, 0, 0] = 3.
    raw[2:8, 0, 0, 0] = 1.
    raw[7, 1, 2, 3] = 4.
    raw[7, 1, 2, 4] = -3.
    wave = (raw > threshold[None, :, None, None]).to(torch.uint8)
    latch = wave.cummax(dim=0).values
    events = latch.clone()
    events[1:] = latch[1:] - latch[:-1]
    overlap = feasibility.early_overlap()
    assert overlap.tolist() == [333, 334, 333, 333, 334, 333, 333, 167]
    actual = feasibility.early_potential_summary(raw, latch, events, threshold, overlap, torch, np)
    np.testing.assert_allclose(actual[0, :2], [.5 * 333 / 2500 / 225, 167 / 2500 / 225])
    np.testing.assert_allclose(actual[1, :2], [334 / 2500 / 225, 0.])
    assert np.count_nonzero(actual) == 3
    raw[8:] = 10000.
    np.testing.assert_array_equal(feasibility.early_potential_summary(
        raw, latch, events, threshold, overlap, torch, np), actual)


def test_embedded_worker_keeps_proven_forward_and_drops_conv2_artifacts():
    _, previous, _, _, original, _, _, worker = feasibility.previous.canary()
    fixture, _, _ = feasibility.portable_fixture("canary", original, previous)
    assert len(fixture["rows"]) == 5
    assert all(row["expected_conv3"] for row in fixture["rows"])
    code = feasibility.potential_worker(worker)
    compile(code, "<frozen-goal43-potential-test>", "exec")
    assert code.count("model.intermediate(spikes)") == 1
    assert 'report["exact_canaries"]' in code
    assert "early_cues=np.stack(batch_arrays)" in code
    assert "pooled2" not in code
