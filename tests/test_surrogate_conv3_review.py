"""Independent synthetic SG checks; no image-data training or model nomination."""
import copy,math
import pytest
import torch
from vision.model import first_crossing_events
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.training_settings import configure_training_thresholds
from vision.balanced_retraining import layer_hash
from vision.surrogate_conv3 import surrogate_first_events,regional_first_events,Conv3SurrogateLearner


@pytest.fixture(scope='module',autouse=True)
def deterministic_cpu_threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def assert_state_equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:assert_state_equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for left,right in zip(a,b):assert_state_equal(left,right)
    else:assert a==b


@pytest.fixture(scope='module')
def learner_fixture():
    # This is a synthetic optimizer unit fixture,not learned scientific data.
    with torch.random.fork_rng():
        torch.manual_seed(17);parent=IncomingMassVisionModel().eval()
    # The constructor's unbounded random normal is not a trained checkpoint.
    # Give this synthetic fixture the physical saved-weight interval explicitly.
    with torch.no_grad():
        for layer in (1,2,3):getattr(parent,f'conv{layer}').weight.clamp_(0.,1.)
    configure_training_thresholds(parent,dict(conv1_t=5.,conv2_t=5.,conv3_t=10.))
    parent.configure_channel_thresholds(fraction=.5)
    model=copy.deepcopy(parent);learner=Conv3SurrogateLearner(model)
    inputs=torch.zeros((30,400,19,19));inputs[5:,0]=1
    with torch.no_grad():
        raw=parent.conv3(inputs);expected=first_crossing_events((raw>parent.conv3_channel_thresholds[None,:,None,None]).byte())
        actual=learner.forward_inputs(inputs)
        assert torch.equal(actual.potentials,raw)
        assert torch.equal(actual.events,expected.to(actual.events.dtype))
        assert actual.events.shape==(30,400,15,15)
        assert torch.equal(actual.regional.sum((-2,-1)),actual.events.sum((-2,-1)))
    frozen={str(i):layer_hash(model,i) for i in (1,2)}
    before=model.conv3.weight.detach().clone();threshold=model.conv3_channel_thresholds.clone()
    metrics=learner.step_inputs(inputs,0)
    assert metrics['updated'] and metrics['conv3_gradient_norm_before_clip']>0
    assert metrics['head_gradient_norm_before_clip']>0
    assert not torch.equal(before,model.conv3.weight)
    assert torch.equal(threshold,model.conv3_channel_thresholds)
    assert {str(i):layer_hash(model,i) for i in (1,2)}==frozen
    assert torch.equal(before,parent.conv3.weight)
    learner.assert_frozen()
    return learner,inputs,metrics


def test_strict_equality_and_drop_recross_latch_exactly_once():
    thresholds=torch.tensor([1.,2.],dtype=torch.float64)
    raw=torch.tensor([[.5,2.],[1.,1.],[1.1,2.1],[.9,1.],[1.3,2.3]],dtype=torch.float64)[:,:,None,None]
    events=surrogate_first_events(raw,thresholds)
    expected=torch.zeros_like(raw);expected[2,:,0,0]=1
    assert torch.equal(events,expected)
    assert torch.equal(events,first_crossing_events((raw>thresholds[None,:,None,None]).byte()).double())
    assert torch.equal(events.sum(0),torch.ones_like(events[0]))


def test_forward_does_not_create_soft_spikes_for_zero_or_subthreshold_input():
    thresholds=torch.tensor([1.,2.]);raw=torch.zeros((30,2,2,2),requires_grad=True)
    events=surrogate_first_events(raw,thresholds)
    assert not bool(events.any()) and torch.equal(events,events.round())
    events.sum().backward()
    assert bool(torch.isfinite(raw.grad).all()) and bool((raw.grad!=0).any())
    # A nonzero backward surrogate is not a fabricated forward event.
    assert not bool(events.detach().any())


def test_backward_matches_explicit_arctan_survival_derivative_and_fixed_thresholds():
    raw=torch.tensor([.7,1.1,.9,1.4,.8],dtype=torch.float64).reshape(5,1,1,1).requires_grad_()
    thresholds=torch.ones(1,dtype=torch.float64,requires_grad=True);cotangent=torch.tensor([1.,-.2,.4,1.3,-.5],dtype=torch.float64).reshape_as(raw)
    actual=surrogate_first_events(raw,thresholds,slope=7.);(actual*cotangent).sum().backward()
    separate=raw.detach().clone().requires_grad_();p=.5+torch.atan(7.*(separate-1.))/math.pi
    expected=p*torch.cat((torch.ones_like(p[:1]),torch.cumprod(1-p,0)[:-1]),0)
    (expected*cotangent).sum().backward()
    assert torch.allclose(raw.grad,separate.grad,rtol=1e-13,atol=1e-13)
    assert thresholds.grad is None


def test_future_bins_cannot_change_earlier_hard_events_or_prefix_gradients():
    raw=torch.linspace(.4,1.4,30,dtype=torch.float64).reshape(30,1,1,1).requires_grad_()
    thresholds=torch.ones(1,dtype=torch.float64)
    initial=surrogate_first_events(raw,thresholds)
    changed=raw.detach().clone();changed[10:]=100.
    assert torch.equal(initial[:10],surrogate_first_events(changed,thresholds)[:10])
    initial[:10].sum().backward()
    assert bool((raw.grad[:10]!=0).any()) and torch.equal(raw.grad[10:],torch.zeros_like(raw.grad[10:]))


def test_nonoverlapping_regions_preserve_time_channel_and_global_counts():
    events=torch.zeros((30,400,15,15));events[0,0,0,0]=1;events[5,0,4,4]=1;events[29,399,14,14]=1
    regions=regional_first_events(events)
    assert regions.shape==(30,400,3,3) and regions[0,0,0,0]==1 and regions[5,0,0,0]==1 and regions[29,399,2,2]==1
    assert torch.equal(regions.sum((-2,-1)),events.sum((-2,-1)))
    assert not bool(regions[1:5].any())


def test_actual_full400_channel_conv3_forward_and_weight_gradient_are_physical(learner_fixture):
    learner,inputs,metrics=learner_fixture
    assert learner.model.conv3.weight.shape==(400,400,5,5)
    assert learner.model.conv1.weight.requires_grad is learner.model.conv2.weight.requires_grad is False
    assert metrics['conv3_gradient_norm_before_clip']>0 and learner.step_count==1
    metadata=learner.metadata()
    assert metadata['teacher']['used_for_Wang'] is False and metadata['teacher']['bias'] is False
    assert metadata['preprocessing']=='gray_background' and metadata['SNN_weight_update_layers']==[3]
    assert metadata['TEST_used'] is metadata['human_data_used'] is metadata['human_fit_accepted'] is False


def test_blank_after_nonzero_adam_momentum_cannot_change_any_weight_or_optimizer(learner_fixture):
    learner,inputs,_=learner_fixture;before=learner.training_state()
    metrics=learner.step_inputs(torch.zeros_like(inputs),1)
    after=learner.training_state();assert metrics['zero_input'] and not metrics['updated']
    assert metrics['events']==0 and metrics['choice'] is None
    assert_state_equal(before['model_state'],after['model_state'])
    assert_state_equal(before['head_state'],after['head_state'])
    assert_state_equal(before['optimizer_state'],after['optimizer_state'])
    assert after['metadata']['step_count']==before['metadata']['step_count']
    assert after['metadata']['zero_input_skips']==before['metadata']['zero_input_skips']+1


@pytest.mark.parametrize('mutation',('lr','weight_decay','betas','frozen_layer','alias','head_nan','threshold_metadata','moment_nan','variance_negative','step_bool','step_vector'))
def test_bad_resume_is_rejected_without_mutating_live_learner(learner_fixture,mutation):
    learner,_,_=learner_fixture;before=learner.training_state();bad=copy.deepcopy(before)
    groups=bad['optimizer_state']['param_groups']
    first=groups[0]['params'][0];entry=bad['optimizer_state']['state'][first]
    if mutation=='lr':groups[0]['lr']*=2
    elif mutation=='weight_decay':groups[0]['weight_decay']=.1
    elif mutation=='betas':groups[0]['betas']=(.1,.2)
    elif mutation=='frozen_layer':
        for key,value in bad['model_state'].items():
            if value.shape==learner.model.conv1.weight.shape:value.add_(.001)
    elif mutation=='alias':bad['model_state']['conv3.weight'].flatten()[0]+=.001
    elif mutation=='head_nan':bad['head_state']['weight'].flatten()[0]=float('nan')
    elif mutation=='threshold_metadata':bad['metadata']['channel_thresholds']['values'][0]*=.9
    elif mutation=='moment_nan':entry['exp_avg'].flatten()[0]=float('nan')
    elif mutation=='variance_negative':entry['exp_avg_sq'].flatten()[0]=-1.
    elif mutation=='step_bool':entry['step']=torch.tensor(True)
    else:entry['step']=entry['step'].reshape(1)
    with pytest.raises((ValueError,RuntimeError)):learner.load_training_state(bad)
    assert_state_equal(before,learner.training_state())


def test_snapshot_is_not_aliased_to_live_model_or_teacher(learner_fixture):
    learner,_,_=learner_fixture;state=learner.training_state();model=learner.model.conv3.weight.detach().clone();head=learner.head.weight.detach().clone()
    state['model_state']['conv3.weight'].zero_();state['head_state']['weight'].zero_()
    assert torch.equal(model,learner.model.conv3.weight) and torch.equal(head,learner.head.weight)
