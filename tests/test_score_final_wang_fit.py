from copy import deepcopy

import numpy as np
import pytest

from behavioral.research import pooled_observation
from tools import score_final_wang_fit as scoring


def test_normalized_objective_uses_equal_blocks_and_requires_all_endpoints():
    margins = dict(choice_jsd=.5, accuracy=.2, DT=.4, RT=.8, C=10)
    errors = dict(choice_jsd=.5, accuracy_mae=.4, DT_mean_mae_s=.4, RT_mean_mae_s=.8, C_mean_mae=20)
    result = scoring.loss(errors, margins)
    assert (result["choice"], result["time"], result["confidence"]) == (1.5, 1., 2.)
    assert result["J"] == 1.5
    errors["C_mean_mae"] = None
    assert scoring.loss(errors, margins) is None


def native_row():
    return dict(task="3class", split="test_noisy", source_id="cow/1", noise_level=.68, label=0, index=0, repeat=0,
                setting=dict(mapping_sha256="frozen", evidence_case="same", gain=16., contrast=.25, window_ms=1000.),
                threshold_hz=20., readout_rule="test", readout_dwell_ms=50., readout_gate_fraction=.25,
                readout_margin_hz=0., choice=0, tie=False, timeout=False, native_seed=17, batch=0, slot=1,
                gap_hz=7., L_s=.52, input_mean_hz=[7., 8., 9.],
                physical_native_path=dict(ref="owner/reference", version=1, batch=0, slot=1, seed=17))


def test_native_requires_fixed_input_matching_slot_and_no_synthetic_responses():
    source = native_row()
    identity = {0: ("cow/1", .68, 0)}
    condition = scoring.frozen_conditions(source)
    base = scoring.validate_native([source], "3class", identity, condition, 1)
    candidate = deepcopy(source)
    candidate["physical_native_path"]["ref"] = "owner/candidate"
    candidate["choice"], candidate["tie"], candidate["L_s"], candidate["gap_hz"] = -1, True, None, None
    result = scoring.validate_native([candidate], "3class", identity, condition, 1)
    scoring.pair(result, base)
    candidate["slot"] = candidate["physical_native_path"]["slot"] = 2
    with pytest.raises(ValueError, match="same seed and physical slot"):
        scoring.pair(result, base)
    candidate["setting"]["gain"] *= 2
    with pytest.raises(ValueError, match="mismatched native"):
        scoring.validate_native([candidate], "3class", identity, condition, 1)


def test_no_image_uses_noise_only_and_per_condition_observations():
    human = [dict(trial_id=str(label), subject_id="01", source_id=f"class/{label}",
                  noise_level=.68, true_label_vision=label, choice_vision=label,
                  decision_time_s=label+1., reaction_time_s=label+2., confidence_0_100=50.+label*10)
             for label in range(3)]
    margins = dict(choice_jsd=.5, accuracy=.2, DT=.4, RT=.8, C=10)
    target = pooled_observation.make_target(human, 3, norms=margins)
    no_image = scoring.no_image(target, margins)
    for condition in no_image["conditions"]:
        np.testing.assert_allclose(condition["model_response"], [1/3, 1/3, 1/3, 0, 0])
        assert condition["model"]["C"] == 60.
        assert condition["human_valid_observations"]["C"] == 1
