import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from SpykeTorch import snn
from vision.homeostatic_controls import cap_filter_sums_, IncomingMassVisionModel, SynapticBudgetLearning
from vision.model import VisionModel


def test_budget_never_amplifies_inherited_subnormal_weights_or_weak_filters():
    tiny=torch.nextafter(torch.tensor(0.),torch.tensor(1.))
    weight=torch.tensor([[1.,1.,tiny,0.],[.1,.2,tiny,0.]])
    before=weight.clone()
    result=cap_filter_sums_(weight,.8)
    assert not (weight>before).any()
    assert torch.equal(weight[1],before[1])
    assert (weight[:,3]==0).all() and abs(float(weight[0].sum())-.8)<1e-6
    assert result['filters_shrunk']==1 and not result['amplification_allowed']


def test_budget_preserves_other_filters_and_saved_cap_during_reward_updates():
    layer=snn.Convolution(1,400,1,.5,0.)
    with torch.no_grad():layer.weight[0]=.9
    policy=SynapticBudgetLearning(SimpleNamespace(conv3=layer),np.arange(400)%4)
    before=layer.weight.detach().clone()
    inputs=torch.ones(2,1,1,1);potential=torch.zeros(2,400,1,1);potential[:,0]=1
    policy.update_context(inputs,potential,potential.sign(),[(0,0,0)],0)
    assert torch.equal(before[1:],layer.weight[1:])
    assert float(layer.weight[0].sum())<=policy.cap+1e-6
    assert policy.metadata()['cap_calls']==2


def test_physical_thresholds_preserve_checkpoint_keys_and_restore_saved_values():
    torch.set_num_threads(1)
    model=IncomingMassVisionModel();model.conv3_t=10
    with torch.no_grad():
        model.conv3.weight[0].zero_();model.conv3.weight[0,0,0,:2]=1
    original_keys=set(model.state_dict())
    meta=model.configure_channel_thresholds(fraction=.5)
    assert model.conv3_channel_thresholds[0]==1 and model.conv3_channel_thresholds[1]==10
    assert set(model.state_dict())==original_keys
    with torch.no_grad():model.conv3.weight[0]*=.5
    other=IncomingMassVisionModel();other.conv3_t=10
    other.load_state_dict(model.state_dict(),strict=True)
    assert other.configure_channel_thresholds(saved=meta['values'])==meta
    assert other.conv3_channel_thresholds[0]==1  # not .5 from the now-learned mass
    with pytest.raises(ValueError):other.configure_channel_thresholds(saved=[0.]*400)


def test_full_forward_at_reference_thresholds_is_exact_and_zero_stays_zero():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    reference=VisionModel().eval();model=IncomingMassVisionModel().eval()
    model.load_state_dict(reference.state_dict())
    model.configure_channel_thresholds(saved=[float(model.conv3_t)]*400)
    # Full convolution/padding path, 30 ordered bins, both input polarities.
    x=torch.zeros(30,2,262,262,dtype=torch.uint8)
    old=reference.extract_conv3(x);new=model.extract_conv3(x)
    assert new.events.shape==(30,400,15,15) and not new.events.any()
    assert torch.equal(old.potentials,new.potentials) and torch.equal(old.events,new.events)
    x[:,0,100:105,100:105]=1
    old=reference.extract_conv3(x);new=model.extract_conv3(x)
    assert torch.equal(old.potentials,new.potentials) and torch.equal(old.events,new.events)


def test_two_private_targeted_jobs_bind_the_causal_hypotheses(tmp_path):
    from tools.build_homeostatic_snn_jobs import build
    root=Path(__file__).resolve().parents[1];(tmp_path/'vision').mkdir()
    for name in ('__init__.py','balanced_retraining.py','homeostatic_training.py','homeostatic_controls.py'):
        (tmp_path/'vision'/name).write_bytes((root/'vision'/name).read_bytes())
    import json,nbformat
    manifest=json.loads(Path(build('20261031t200000z',root=tmp_path)['jobs']).read_text())
    assert {j['tasks'][0]:j['plasticity_variant'] for j in manifest['jobs']}=={
        '3class':'incoming_mass_threshold','4class':'synaptic_budget'}
    for j in manifest['jobs']:
        assert j['model_entrypoint']=='vision.homeostatic_training.run'
        code=nbformat.read(Path(j['directory'])/'research.ipynb',as_version=4).cells[1].source
        assert 'from vision.homeostatic_training import run as run' in code
        assert j['wall_seconds']==3600 and not j['human_data_uploaded']
