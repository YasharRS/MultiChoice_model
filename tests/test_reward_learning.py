from types import SimpleNamespace
import numpy as np
import torch
from SpykeTorch import snn
from vision.reward import assign_channels,RewardLearning

def test_assignment_balances_400_channels_for_three_and_four_classes():
    for k in (3,4):
        x=np.zeros((k,400));x[np.arange(400)%k,np.arange(400)]=3
        mapping=assign_channels(x)
        counts=np.bincount(mapping,minlength=k)
        assert counts.sum()==400 and counts.max()-counts.min()<=1
        assert np.mean(mapping==np.arange(400)%k)>.99
        np.testing.assert_array_equal(mapping,assign_channels(x))

def context():
    layer=snn.Convolution(1,2,1,.5,0)
    model=SimpleNamespace(conv3=layer)
    policy=RewardLearning(model,[0,1])
    inputs=torch.ones(2,1,1,1);wave=torch.zeros(2,2,1,1);wave[1,0]=1
    return model,policy,inputs,wave.clone(),wave,[(0,0,0)]

def test_correct_reward_and_incorrect_anti_stdp_change_only_the_winner():
    m,p,inputs,potential,wave,winners=context();before=m.conv3.weight.clone()
    assert p.update_context(inputs,potential,wave,winners,0)==0
    assert m.conv3.weight[0].item()>before[0].item()
    assert m.conv3.weight[1].item()==before[1].item() and p.totals['reward']==1
    m,p,inputs,potential,wave,winners=context();before=m.conv3.weight.clone()
    assert p.update_context(inputs,potential,wave,winners,1)==0
    assert m.conv3.weight[0].item()<before[0].item() and p.totals['punish']==1
    assert torch.all((m.conv3.weight>=0)&(m.conv3.weight<=1))

def test_silence_never_creates_a_reward_update_or_fake_response():
    m,p,inputs,potential,wave,winners=context();before=m.conv3.weight.clone()
    assert p.update_context(inputs,potential,wave,[],0)==-1
    assert torch.equal(before,m.conv3.weight) and p.totals['silence']==1
    p.adapt(dict(silence=20));assert p.reward_factor>0 and p.punish_factor>0
