"""Regression test for the regional timing worker's downstream diagnostics."""

import numpy as np
import torch

from tools.collect_goal47_regional_s1 import verify_counts
from tools.goal46_conv3_spatial_worker import array_identity
from tools.goal47_regional_s1_worker import measure_conv3_pair
from vision.regional_latency import regional_first_spikes


def test_registered_invariants_allow_frozen_conv3_latched_history_to_differ():
    torch.set_num_threads(1)
    reference = torch.zeros((30, 2, 9, 9), dtype=torch.uint8)
    rank = torch.arange(30)
    reference[:, 0, :6, :5] = (rank[:, None, None] >= rank.reshape(1, 6, 5)).to(torch.uint8)
    regional = regional_first_spikes(reference)
    assert not torch.equal(reference, regional)
    assert torch.equal(reference[-1], regional[-1])
    assert torch.equal(reference.flatten(1).sum(1), regional.flatten(1).sum(1))

    class Model:
        def intermediate(self, wave):
            # An early flag can fall below threshold by the final bin. Only
            # the native latching rule determines the complete event support.
            raw = torch.zeros((30, 400, 15, 15), dtype=torch.float32)
            if torch.equal(wave, reference):
                raw[4:8, 0, 0, 0] = 1
            raw[29, 0, 6, 0] = 1
            return {3: (raw, raw.to(torch.uint8), raw)}

    baseline, changed, diagnostic = measure_conv3_pair(Model(), reference, regional)
    assert diagnostic == dict(final_raw_changes=0, final_raw_max_abs=0.0, final_threshold_changes=0,
                              full_first_event_removed=1, full_first_event_added=0)
    assert baseline["global_sum"].sum() == 2 and changed["global_sum"].sum() == 1
    for item in (baseline, changed):
        counts = item["regional_sum"].reshape(30, 400, 9)
        verify_counts(counts, {key: array_identity(item[key]) for key in ("global_sum", "regional_sum")})
        np.testing.assert_array_equal(counts.sum(axis=-1), item["global_sum"])
