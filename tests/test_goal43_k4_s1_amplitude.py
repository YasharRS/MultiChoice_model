import numpy as np
import pytest

from tools import score_goal43_k4_s1_amplitude as scorer


@pytest.fixture
def input_arrays():
    ids = np.arange(560, dtype=np.int32)
    labels = np.repeat([0, 1, 2, 3], [252, 252, 28, 28])
    noise = np.full(560, .92)
    cues = np.zeros((560, 2, 54), dtype=np.float64)
    cues[:, 1, 0] = ids % 3 + 1
    cues[:, 0, 0] = .25 * cues[:, 1, 0]
    return ids, labels, noise, cues


def bank_manifest(tmp_path, ids, cues):
    locked = tmp_path / "preregistered_features.json"
    locked.write_text("{}", encoding="utf-8")
    arrays = tmp_path / "cues.npz"
    np.savez(arrays, ids=ids, cues=cues)
    return dict(schema=scorer.BANK_SCHEMA, status="verified_target_free_S1_feature_bank",
                epochs=scorer.EPOCHS, cue_axis=["amplitude", "count"], ownTRAIN_targets_opened=False,
                held_outcomes_opened=False, registration=scorer.p.bind(locked),
                tasks={"4class": {"images": 560, "data": scorer.p.bind(arrays)}})


def test_preserves_paired_cue_order_and_shared_support(tmp_path, input_arrays):
    ids, labels, noise, cues = input_arrays
    banks = scorer.verified_cues(bank_manifest(tmp_path, ids, cues), ids, labels, noise)
    np.testing.assert_array_equal(banks["potential"], cues[:, 0])
    np.testing.assert_array_equal(banks["spike"], cues[:, 1])


def test_rejects_reordered_ids_and_outcome_access(tmp_path, input_arrays):
    ids, labels, noise, cues = input_arrays
    bank = bank_manifest(tmp_path, ids[::-1], cues)
    with pytest.raises(ValueError, match="source_0 ownTRAIN"):
        scorer.verified_cues(bank, ids, labels, noise)
    bank["ownTRAIN_targets_opened"] = True
    with pytest.raises(ValueError, match="Target-free"):
        scorer.verified_cues(bank, ids, labels, noise)


def test_rejects_unmatched_amplitude_event_support(tmp_path, input_arrays):
    ids, labels, noise, cues = input_arrays
    cues[0, 0, 1] = .1
    with pytest.raises(AssertionError, match="identical event support"):
        scorer.verified_cues(bank_manifest(tmp_path, ids, cues), ids, labels, noise)
