from types import SimpleNamespace
import numpy as np
import pytest
import torch
from SpykeTorch import snn
from vision.reward import RewardLearning
from vision.plasticity_competition import normalize_filter_sums_, CompetitionRewardLearning
from vision.plasticity_training import competition_contract, PARENT_SOURCE_SHA256


def toy_model(zero=False):
    layer = snn.Convolution(1, 400, 5, .5, 0.)
    physical = torch.zeros(3, 400, 1, 1)
    if not zero:
        physical[:, 0] = 20
        physical[:, 1] = 19
    return SimpleNamespace(conv3=layer, conv3_t=10.,
        _layers=lambda *a, **kw: {2: (None, torch.ones(3, 1, 2, 2), None),
                                 3: (None, physical.sign(), physical)})


def test_bounded_projection_preserves_zero_synapses_shared_storage_and_other_filters():
    weight = torch.tensor([[0., .1, .9], [0., .7, .8]])
    alias = weight
    untouched = weight[1].clone()
    result = normalize_filter_sums_(weight, 1.7, [0])
    assert torch.equal(alias, weight) and torch.equal(weight[1], untouched)
    assert weight[0, 0] == 0 and weight[0, 2] == 1
    assert torch.all((weight >= 0) & (weight <= 1))
    assert abs(float(weight[0].sum())-1.7) < 1e-6
    assert result['max_absolute_error'] < 1e-6
    with pytest.raises(ValueError, match='capacity'):
        normalize_filter_sums_(weight, 2.1)
    with pytest.raises(ValueError):
        normalize_filter_sums_(weight, 1., [0, 0])


def test_initial_normalization_is_label_free_and_maintained_after_real_stdp_update():
    model = toy_model()
    with torch.no_grad():
        model.conv3.weight[0] *= 1.1
    policy = CompetitionRewardLearning(model, np.arange(400) % 3, variant='synaptic_normalization')
    target = policy.normalization_target
    assert torch.allclose(model.conv3.weight.flatten(1).sum(1), torch.full((400,), target), atol=1e-5)
    before = model.conv3.weight.detach().clone()
    inputs = torch.ones(3, 1, 5, 5)
    potential = torch.zeros(3, 400, 1, 1)
    potential[:, 0] = 20
    policy.update_context(inputs, potential, potential.sign(), [(0, 0, 0)], 1)
    assert torch.equal(before[1:], model.conv3.weight[1:])
    assert abs(float(model.conv3.weight[0].sum()) - target) < 1e-5
    assert model.conv3_t == 10 and policy.metadata()['inference_thresholds_unchanged']


def test_history_starts_equivalent_then_allows_another_physically_active_channel_to_learn():
    model = toy_model()
    mapping = np.arange(400) % 3
    original = RewardLearning(model, mapping)
    policy = CompetitionRewardLearning(model, mapping, variant='winner_history')
    first = policy.context(None)
    baseline = original.context(None)
    assert torch.equal(first[1], baseline[1]) and first[3] == baseline[3]
    assert first[3][0][0] == 0
    policy.update_context(*first, 0)
    second = policy.context(None)
    assert second[3][0][0] == 1
    physical = model._layers(None)[3][2]
    assert not (second[2] > physical.sign()).any()
    assert model.conv3_t == 10
    policy.update_context(*second, 1)
    meta = policy.metadata()
    assert meta['competition']['active_channels'] == 2
    assert not meta['label_used_for_competition'] and not meta['inference_uses_history']


def test_silent_inputs_decay_history_without_inventing_spikes_or_changing_weights():
    model = toy_model(zero=True)
    policy = CompetitionRewardLearning(model, np.arange(400) % 3, variant='winner_history')
    policy.history[0] = 10
    before = model.conv3.weight.detach().clone()
    context = policy.context(None)
    assert not context[2].any() and not context[3] and policy.history[0] < 10
    assert policy.update_context(*context, 2) == -1
    assert torch.equal(before, model.conv3.weight)
    with pytest.raises(ValueError, match='genuine'):
        policy.update_context(*context[:3], [(0, 0, 0)], 0)


def test_registered_controls_cannot_change_activation_noise_or_learning_rate():
    job = dict(tasks=['3class'], family='rstdp', preprocessing='gray_background', seed=0,
        training_initial_model_settings=dict(conv1_t=5., conv2_t=5., conv3_t=10.),
        learning_rate=.0004, wall_seconds=3600, plasticity_variant='winner_history',
        history_tau_presentations=400., parent_training_source_sha256=PARENT_SOURCE_SHA256)
    assert competition_contract(job)['conv3_t'] == 10.
    job['family'] = 'stdp'
    with pytest.raises(ValueError):
        competition_contract(job)
