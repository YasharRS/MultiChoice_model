from copy import deepcopy
import pytest
import torch
from tools.collect_matched_snn import compare_layers


def state():
    result={f'conv{i}.weight':torch.full((3,2,1,1),.5) for i in (1,2,3)}
    for i in (1,2,3):result[f'stdp{i}.conv_layer.weight']=result[f'conv{i}.weight']
    return result


def test_weight_review_requires_real_changes_and_keeps_lower_layers_exact():
    reference=state();trained=deepcopy(reference)
    assert compare_layers(trained,reference)['3']['changed_values']==0
    trained['conv3.weight'][0,0,0,0]+=.01
    result=compare_layers(trained,reference)
    assert result['3']['changed_values']==1 and result['1']['changed_values']==0 and result['2']['changed_values']==0
    trained['conv1.weight'][0,0,0,0]+=.01
    with pytest.raises(ValueError,match='frozen lower'):compare_layers(trained,reference)


def test_conflicting_alias_or_out_of_range_weights_cannot_pass_review():
    reference=state();trained=deepcopy(reference)
    trained['stdp3.conv_layer.weight']=trained['conv3.weight'].clone()+.01
    with pytest.raises(ValueError,match='aliases'):compare_layers(trained,reference)
    trained=deepcopy(reference);trained['conv3.weight'][0,0,0,0]=1.01
    with pytest.raises(ValueError,match='unbounded'):compare_layers(trained,reference)
