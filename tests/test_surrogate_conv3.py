"""Synthetic prospective checks; no images, checkpoints or training jobs run."""
import copy
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('SpykeTorch')
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.surrogate_conv3 import (surrogate_first_events,regional_first_events,
    lower_layer_inputs,Conv3SurrogateLearner)
from vision.balanced_retraining import layer_hash


@pytest.fixture(autouse=True)
def one_cpu_thread():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def physical_parent():
    model=IncomingMassVisionModel().eval()
    model.conv1_t=5.;model.conv2_t=5.;model.conv3_t=10.
    with torch.no_grad():
        model.conv1.weight.fill_(.2);model.conv2.weight.fill_(.02);model.conv3.weight.fill_(.001)
    model.configure_channel_thresholds(fraction=.5)
    return model


def test_hard_first_events_latch_once_with_strict_threshold_and_falling_flags():
    raw=torch.tensor([.5,1.,1.1,.9,1.2],dtype=torch.float64).reshape(5,1,1,1).requires_grad_()
    result=surrogate_first_events(raw,torch.tensor([1.],dtype=torch.float64))
    torch.testing.assert_close(result.flatten(),torch.tensor([0.,0.,1.,0.,0.],dtype=torch.float64),rtol=0,atol=0)
    result.sum().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0
    zeros=surrogate_first_events(torch.zeros_like(raw),torch.tensor([1.],dtype=torch.float64))
    assert not zeros.any()


def test_hard_events_are_causal_and_regions_preserve_every_count():
    raw=torch.zeros(30,400,15,15);raw[4:,0,1,2]=2.;raw[20:,1,13,13]=2.
    thresholds=torch.ones(400);events=surrogate_first_events(raw,thresholds)
    altered=raw.clone();altered[15:]=3.
    torch.testing.assert_close(surrogate_first_events(altered,thresholds)[:15],events[:15],rtol=0,atol=0)
    regional=regional_first_events(events)
    assert regional.shape==(30,400,3,3)
    torch.testing.assert_close(regional.sum((-2,-1)),events.sum((-2,-1)),rtol=0,atol=0)
    assert regional[4,0,0,0]==1 and regional[20,1,2,2]==1 and regional.sum()==2


def test_full_physical_forward_and_zero_control_match_existing_model_exactly():
    model=physical_parent();rng=torch.get_rng_state().clone();learner=Conv3SurrogateLearner(model)
    assert torch.equal(rng,torch.get_rng_state())
    spikes=torch.zeros(30,2,262,262,dtype=torch.uint8);spikes[5:]=1
    inputs=lower_layer_inputs(model,spikes);actual=learner.forward_inputs(inputs)
    expected=model.extract_conv3(spikes)
    torch.testing.assert_close(actual.potentials,expected.potentials,rtol=0,atol=0)
    torch.testing.assert_close(actual.events,expected.events.float(),rtol=0,atol=0)
    assert actual.events.shape==(30,400,15,15) and actual.events.sum()>0
    assert torch.all(actual.events.sum(0)<=1) and torch.all((actual.events==0)|(actual.events==1))
    zero=learner.forward_inputs(lower_layer_inputs(model,torch.zeros_like(spikes)))
    assert not zero.events.any() and not zero.regional.any() and not zero.logits.any()
    assert learner.head.bias is None and learner.metadata()['preprocessing']=='gray_background'


def test_supervised_gradient_updates_conv3_only_and_blank_skips_adam_momentum():
    model=physical_parent();learner=Conv3SurrogateLearner(model)
    frozen=[layer_hash(model,i) for i in (1,2)];threshold=model.conv3_channel_thresholds.clone()
    spikes=torch.zeros(30,2,262,262,dtype=torch.uint8);spikes[5:]=1
    inputs=lower_layer_inputs(model,spikes);before=model.conv3.weight.detach().clone()
    metrics=learner.step_inputs(inputs,1)
    assert metrics['updated'] and metrics['conv3_gradient_norm_before_clip']>0
    assert not torch.equal(before,model.conv3.weight)
    assert [layer_hash(model,i) for i in (1,2)]==frozen
    assert torch.equal(threshold,model.conv3_channel_thresholds)
    assert model.conv3.weight.min()>=0 and model.conv3.weight.max()<=1
    assert model.conv1.weight.grad is None and model.conv2.weight.grad is None
    saved=model.conv3.weight.detach().clone();head=learner.head.weight.detach().clone()
    skipped=learner.step_inputs(torch.zeros_like(inputs),0)
    assert not skipped['updated'] and skipped['zero_input']
    assert torch.equal(saved,model.conv3.weight) and torch.equal(head,learner.head.weight)
    learner.assert_frozen()


def test_resume_is_exact_and_snapshot_does_not_alias_live_weights():
    original=physical_parent();clone=physical_parent()
    learner=Conv3SurrogateLearner(original);other=Conv3SurrogateLearner(clone)
    inputs=torch.zeros(30,400,19,19);inputs[5:,:,2:-2,2:-2]=1
    learner.step_inputs(inputs,0);state=learner.training_state();copy_weight=state['model_state']['conv3.weight'].clone()
    other.load_training_state(state)
    first=learner.step_inputs(inputs,2);second=other.step_inputs(inputs,2)
    assert first==second
    torch.testing.assert_close(original.conv3.weight,clone.conv3.weight,rtol=0,atol=0)
    torch.testing.assert_close(learner.head.weight,other.head.weight,rtol=0,atol=0)
    assert torch.equal(copy_weight,state['model_state']['conv3.weight'])
    bad=copy.deepcopy(state);bad['optimizer_state']['param_groups'][0]['lr']=.1
    before=clone.conv3.weight.detach().clone()
    with pytest.raises(ValueError,match='hyperparameters'):other.load_training_state(bad)
    assert torch.equal(before,clone.conv3.weight)


def test_explicit_parent_and_profile_contract_reject_hidden_changes():
    with pytest.raises(ValueError,match='physical parent'):Conv3SurrogateLearner(physical_parent(),preprocessing='v31_reference')
    model=physical_parent();learner=Conv3SurrogateLearner(model)
    learner.optimizer.param_groups[0]['weight_decay']=.1
    with pytest.raises(RuntimeError,match='hyperparameters'):learner.assert_frozen()
