from types import SimpleNamespace
import numpy as np
import pytest
import torch
from SpykeTorch import snn
from vision.balanced_retraining import training_contract, unique_cpu_state, diagnostic_key
from vision.reward import RewardLearning


def job(task='3class', family='stdp'):
    return dict(tasks=[task], family=family, preprocessing='gray_background', seed=0,
        training_initial_model_settings=dict(conv1_t=5., conv2_t=5., conv3_t=10. if task=='3class' else 2.),
        learning_rate=.0004, wall_seconds=3600)


@pytest.mark.parametrize('task', ['3class', '4class'])
def test_both_learning_rules_share_the_same_active_activation_and_learning_budget(task):
    assert training_contract(job(task, 'stdp')) == training_contract(job(task, 'rstdp'))
    bad = job(task)
    bad['training_initial_model_settings']['conv2_t'] = 60
    with pytest.raises(ValueError):
        training_contract(bad)
    bad = job(task)
    bad['learning_rate'] = .004
    with pytest.raises(ValueError):
        training_contract(bad)


def test_real_stdp_updates_potentiate_while_wrong_reward_response_is_depressed():
    changes = []
    for family in ('stdp', 'rstdp'):
        layer = snn.Convolution(1, 400, 1, .5, 0.)
        model = SimpleNamespace(conv3=layer)
        policy = RewardLearning(model, np.zeros(400, dtype=np.int64), family=family, ap=.0004, an=-.0003)
        inputs = torch.ones((2, 1, 1, 1))
        potential = torch.zeros((2, 400, 1, 1))
        potential[:, 0] = 1.
        before = layer.weight.detach().clone()
        # This genuine active winner belongs to class0; the presented target is1.
        assert policy.update_context(inputs, potential, potential.sign(), [(0, 0, 0)], 1) == 0
        delta = layer.weight.detach() - before
        changes.append(float(delta[0, 0, 0, 0]))
        assert not delta[1:].any()
        assert policy.totals['updates_class_1'] == 1
        assert torch.all((layer.weight >= 0) & (layer.weight <= 1))
        snapshot = layer.weight.detach().clone()
        assert policy.update_context(inputs, potential, potential.sign(), [], 1) == -1
        assert torch.equal(snapshot, layer.weight)
        assert policy.totals['silence_class_1'] == 1
    assert changes[0] > 0 and changes[1] < 0


def test_checkpoint_preserves_shared_convolution_alias_and_exact_weights(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv3 = snn.Convolution(1, 400, 1, .5, 0.)
            self.stdp3 = snn.STDP(self.conv3, (.0004, -.0003))
    model = Model()
    state = unique_cpu_state(model)
    assert state['conv3.weight'].data_ptr() == state['stdp3.conv_layer.weight'].data_ptr()
    p = tmp_path/'weights.net'
    torch.save(state, p)
    other = Model()
    other.load_state_dict(torch.load(p, weights_only=True))
    assert all(torch.equal(v, other.state_dict()[key]) for key, v in model.state_dict().items())


def test_clean_probe_quality_does_not_replace_noisy_visual_nomination():
    d = dict(records=[dict(noise=0., balanced_accuracy=1., recall=[1., 1., 1.]),
        dict(noise=.68, balanced_accuracy=.5, recall=[.1, .6, .8]),
        dict(noise=.92, balanced_accuracy=.3, recall=[.1, .2, .6])])
    assert diagnostic_key(d) == (.4, .1)
