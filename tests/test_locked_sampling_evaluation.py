from copy import deepcopy
import pytest
from tools.evaluate_locked_wang_sampling import validate_component


def test_fresh_native_predictions_cannot_silently_substitute_a_policy_or_confidence_fit():
    policy = dict(rule='sustained_same_winner', threshold_hz=30., margin_hz=0., dwell_ms=50., gate_fraction=0.)
    part = dict(view=dict(setting={'id': 'physical'}, **policy), confidence='parametric', calibration={'status': 'converged'})
    lock = dict(task='4class', calibrations={'selected': part}, source_ids=['source'])
    entry = dict(task='4class', locked_candidate={'id': 'physical'},
                 decision_readout=policy, allowed_confidence=['parametric'], subset_repeated_coverage={'source_ids': ['source']})
    assert validate_component(lock, entry, 'selected', 'hash', 'hash') is part
    with pytest.raises(ValueError, match='differs from the locked'):
        validate_component(lock, entry, 'selected', 'hash', 'another-lock')
    for replacement in [dict(decision_readout={**policy, 'dwell_ms': 0.}),
                        dict(allowed_confidence=['histogram']), dict(locked_candidate={'id': 'other'}),
                        dict(subset_repeated_coverage={'source_ids': ['different']})]:
        changed = {**entry, **replacement}
        with pytest.raises(ValueError, match='differs from the locked'):
            validate_component(lock, changed, 'selected', 'hash', 'hash')
