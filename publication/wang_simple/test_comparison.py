"""Small CPU tests independent of the GPU archives and participant records."""

import numpy as np
import pytest

from .accumulator import interpret, pass_times
from .files import paths_digest, prepare_output
from .run import add_rows
from .score import metrics
from .verify import slow


def test_first_passage_matches_scalar_search():
    start = 667
    example = np.zeros((4, 800, 3), np.int32)
    example[1, 12, 1] = 8
    example[2, 1, 0:2] = 5
    example[2, 211, 0] = 2
    example[2, 502, 2] = 15
    example[3, 799, 2] = 2
    gates = [667, 700, 1180]
    bounds = np.array([2, 3, 8, 50])
    example = example.cumsum(1)
    got = pass_times(example, gates, bounds, start)
    expected = np.array([[slow(z, start, g, b) for g in gates for b in bounds] for z in example])
    np.testing.assert_array_equal(got, expected)


def test_gate_is_inclusive_and_confidence_uses_only_recent_spikes():
    increments = np.zeros((2, 510, 3), dtype=np.int32)
    increments[0, 0, 0] = 9
    increments[0, 500, 1] = 3
    increments[1, 500, :2] = 6
    counts = increments.cumsum(axis=1)
    got = pass_times(counts, [1168], np.array([6]), 667)
    # The cumulative winner lost its recent lead. The tied trial timed out.
    np.testing.assert_array_equal(got[:, 0], [[0, 1168, -3], [-1, -1, 0]])


def test_confidence_requires_a_positive_gap_and_eligible_image():
    t = {"n": 4, "N": 360, "confidence_C1_mask": np.array([True, False, True, True])}
    paths = np.array([[[0, 1334, 18], [1, 1400, 18], [2, 1500, 0], [-1, -1, 0]]])
    _, lat, gap, mask = interpret(t, paths)
    np.testing.assert_array_equal(mask, [[True, False, False, False]])
    assert gap[0, 0] == 1 and np.isnan(lat[0, -1])
    assert lat[0, 0] == pytest.approx(83.4)


def test_scoring_preserves_distinct_endpoint_weights():
    t = {"cell": np.array([0, 0]), "labels": np.array([0, 1])}
    result = (
        np.array([[0, 1], [0, -1]]),
        np.array([[100.0, 200.0], [300.0, np.nan]]),
        np.array([[20.0, 40.0], [90.0, np.nan]]),
    )
    pooled, _ = metrics(t, result)
    balanced, _ = metrics(t, result, human=True)
    # Timeouts count against accuracy. Confidence gives each participant equal weight.
    np.testing.assert_allclose(pooled[:, 0], [75.0, 200.0, 50.0])
    np.testing.assert_allclose(balanced[:, 0], [75.0, 200.0, 60.0])


def test_public_human_summary_leaves_individual_fields_empty():
    tables = {"comparison": [], "by_condition": [], "noise_values": []}
    t = {
        "k": 3,
        "classes": ["A", "B", "C"],
        "cell": np.arange(15),
        "target": np.repeat([[50.0], [650.0], [60.0]], 15, axis=1),
    }
    row = add_rows(t, "Human", None, None, tables)
    assert row["AUROC2"] is None and row["accuracy_pct"] == 50
    assert len(tables["noise_values"]) == 5
    assert all(r["accuracy_percent_SEM"] == "" for r in tables["noise_values"])


def test_path_identity_is_order_sensitive_and_portable():
    a = np.array([[[1, 1334, 3], [-1, -1, 0]]], dtype=">i4")
    assert paths_digest(a) == paths_digest(a.astype("<i4"))
    assert paths_digest(a) != paths_digest(a[:, ::-1])


def test_refuse_writes_under_inputs_or_checkout(tmp_path):
    from .files import PUB

    for base in [tmp_path / "inputs", tmp_path / "participants", PUB]:
        with pytest.raises(ValueError):
            prepare_output(base / "example", tmp_path / "inputs", tmp_path / "participants")
    with pytest.raises(FileExistsError):
        prepare_output(tmp_path, tmp_path / "assets", None)
