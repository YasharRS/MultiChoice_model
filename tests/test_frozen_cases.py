import copy
import json
import numpy as np
import pytest
import torch

from vision.balanced_retraining import layer_hash
from vision.checkpoints import file_sha256, state_sha256
from vision.config import get_task
from vision.frozen_cases import restore_learned_case, event_summaries, SharedFrozenExtractor
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.model import Conv3Activity, VisionModel


def test_spatial_regions_cover_every_neuron_and_do_not_mix_time_or_duplicate_events():
    events=torch.zeros((30,400,15,15),dtype=torch.uint8)
    events[2,7,4,4]=1
    events[5,7,5,5]=1
    events[29,399,14,14]=1
    value=event_summaries(Conv3Activity(None,None,events))
    assert value['regional_sum'][2,7,0,0]==1
    assert value['regional_sum'][5,7,1,1]==1
    assert value['regional_sum'][29,399,2,2]==1
    np.testing.assert_array_equal(value['global_sum'],value['regional_sum'].sum(axis=(-2,-1)))
    np.testing.assert_array_equal(value['global_presence'],value['global_sum']>0)
    assert value['global_sum'].sum()==3
    events[3,7,4,4]=1
    with pytest.raises(ValueError):event_summaries(Conv3Activity(None,None,events))


def test_blank_activity_remains_blank_for_every_spatial_representation():
    value=event_summaries(Conv3Activity(None,None,torch.zeros((30,400,15,15),dtype=torch.uint8)))
    assert all(not v.any() for v in value.values())
    with pytest.raises(ValueError):
        event_summaries(Conv3Activity(None,None,torch.zeros((30,400,14,14),dtype=torch.uint8)))


def test_saved_initial_mass_thresholds_are_restored_without_recomputing_from_learned_weights(tmp_path):
    torch.set_num_threads(1)
    model=IncomingMassVisionModel()
    model.conv1_t=model.conv2_t=5.
    model.conv3_t=10.
    with torch.no_grad():model.conv3.weight[0].fill_(.0001)
    thresholds=model.configure_channel_thresholds(fraction=.5)
    with torch.no_grad():model.conv3.weight[0].mul_(.5)
    path=tmp_path/'trained.net';torch.save(model.state_dict(),path)
    meta=dict(task='3class',classes=list(get_task('3class').classes),geometry=[30,400,15,15],
        preprocessing='gray_background',weight_sha256=file_sha256(path),parameter_sha256=state_sha256(model),
        model_settings=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.),model_class='IncomingMassVisionModel',
        plasticity_variant='incoming_mass_threshold',
        channel_thresholds=thresholds,frozen_layers={str(i):layer_hash(model,i) for i in (1,2)})
    metadata=tmp_path/'trained.json';metadata.write_text(json.dumps(meta))
    expected=file_sha256(metadata)
    restored,identity=restore_learned_case(path,metadata,'3class',expected_metadata_sha256=expected)
    assert not restored.training
    assert restored.channel_threshold_metadata()==thresholds
    assert float(restored.conv3_channel_thresholds[0])!=float(restored.conv3.weight[0].double().sum()*.5)
    assert identity['channel_threshold_sha256']==thresholds['sha256']
    bad=copy.deepcopy(meta);bad['channel_thresholds']['sha256']='f'*64
    metadata.write_text(json.dumps(bad))
    with pytest.raises(ValueError):restore_learned_case(path,metadata,'3class',expected_metadata_sha256=expected)
    with pytest.raises(ValueError):restore_learned_case(path,metadata,'3class',expected_metadata_sha256=file_sha256(metadata))
    bad=copy.deepcopy(meta);bad['model_class']='VisionModel';bad['channel_thresholds']=None
    metadata.write_text(json.dumps(bad))
    with pytest.raises(ValueError):restore_learned_case(path,metadata,'3class',expected_metadata_sha256=file_sha256(metadata))


def test_shared_prefix_rejects_different_lower_weights_and_detects_extraction_mutation():
    torch.set_num_threads(1)
    first=VisionModel().eval();second=copy.deepcopy(first)
    extractor=SharedFrozenExtractor(dict(first=first,second=second))
    assert extractor.verify_weights_unchanged()
    with torch.no_grad():second.conv1.weight[0,0,0,0]+=1.
    with pytest.raises(ValueError):extractor.verify_weights_unchanged()
    with pytest.raises(ValueError):SharedFrozenExtractor(dict(first=first,second=second))


def test_physical_threshold_changes_cannot_hide_behind_an_unchanged_weight_hash():
    torch.set_num_threads(1)
    model=IncomingMassVisionModel().eval();model.configure_channel_thresholds(fraction=.5)
    extractor=SharedFrozenExtractor(dict(physical=model))
    before=state_sha256(model)
    model.conv3_channel_thresholds[0]*=.5
    assert state_sha256(model)==before
    with pytest.raises(ValueError,match='activation'):extractor.verify_weights_unchanged()
