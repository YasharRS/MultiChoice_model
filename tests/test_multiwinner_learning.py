from types import SimpleNamespace
import numpy as np
import pytest
import torch
from SpykeTorch import snn
from vision.multiwinner_learning import MultiWinnerLearning


def model():return SimpleNamespace(conv3=snn.Convolution(1,400,1,.5,0.),k3=8,r3=1)


def context():
    inputs=torch.ones(2,1,1,1);potential=torch.zeros(2,400,1,1);potential[:,:3]=1
    return inputs,potential,potential.sign(),[(0,0,0),(1,0,0),(2,0,0)]


def test_each_real_winner_receives_its_own_teaching_sign_and_images_are_counted_once():
    m=model();policy=MultiWinnerLearning(m,np.arange(400)%3)
    before=m.conv3.weight.detach().clone();c=context()
    policy.update_context(*c,1)
    delta=m.conv3.weight-before
    assert delta[1]>0 and delta[0]<0 and delta[2]<0 and not delta[3:].any()
    assert policy.totals['images_class_1']==1 and policy.totals['winner_updates']==3
    assert policy.totals['correct']==1 and policy.totals['wrong']==2
    assert policy.winners.sum()==3 and policy.metadata()['teaching_signal'].startswith('class-specific')
    policy.adapt(dict(correct=1,wrong=2,silence=100))
    assert policy.reward_factor==pytest.approx(.05+2/3)
    assert policy.punish_factor==pytest.approx(.05+1/3)


def test_additive_control_can_depress_the_near_one_synapse_frozen_by_fp32_stabilizer():
    changes=[]
    for stabilize in (True,False):
        m=model()
        with torch.no_grad():m.conv3.weight[0]=.9999998211860657
        policy=MultiWinnerLearning(m,np.arange(400)%3,use_stabilizer=stabilize)
        c=context();before=float(m.conv3.weight[0])
        policy.update_context(*c[:3],[(0,0,0)],1)
        changes.append(float(m.conv3.weight[0])-before)
        assert torch.all((m.conv3.weight>=0)&(m.conv3.weight<=1))
    assert changes[0]==0 and changes[1]<-.0003


def test_silence_does_not_create_a_winner_and_duplicate_maps_cannot_be_updated_twice():
    m=model();policy=MultiWinnerLearning(m,np.arange(400)%3);before=m.conv3.weight.detach().clone()
    x,p,w,_=context();p.zero_();w.zero_()
    assert policy.update_context(x,p,w,[],2)==-1 and torch.equal(before,m.conv3.weight)
    with pytest.raises(ValueError,match='real spike'):policy.update_context(x,p,w,[(0,0,0)],2)
    with pytest.raises(ValueError,match='distinct'):policy.update_context(x,p,w,[(0,0,0),(0,0,0)],2)
