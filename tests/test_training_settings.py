"""Corrected activation can enter future learning without reinitializing weights."""
from types import SimpleNamespace
import pytest
from vision.training_settings import normalize_initial_settings,configure_training_thresholds


def test_unconfigured_old_learning_keeps_its_recorded_original_thresholds():
    model=SimpleNamespace(conv1_t=10,conv2_t=60,conv3_t=2)
    assert configure_training_thresholds(model,None)==dict(conv1_t=10.,conv2_t=60.,conv3_t=2.)
    assert model.conv2_t==60


@pytest.mark.parametrize('settings',[{'conv1_t':5,'conv2_t':5}, {'conv1_t':5,'conv2_t':5,'conv3_t':0},
    {'conv1_t':5,'conv2_t':float('nan'),'conv3_t':10}, {'conv1_t':True,'conv2_t':5,'conv3_t':10},
    {'conv1_t':'5','conv2_t':5,'conv3_t':10}, {'conv1_t':5,'conv2_t':5,'conv3_t':float('inf')}])
def test_invalid_or_incomplete_activation_cannot_partly_mutate_a_model(settings):
    model=SimpleNamespace(conv1_t=10,conv2_t=60,conv3_t=2)
    with pytest.raises(ValueError):configure_training_thresholds(model,settings)
    assert vars(model)==dict(conv1_t=10,conv2_t=60,conv3_t=2)


def test_changing_activation_preserves_every_real_saved_weight_and_learning_buffer():
    from vision.model import VisionModel
    from vision.checkpoints import state_sha256
    model=VisionModel();before=state_sha256(model)
    settings=dict(conv1_t=5,conv2_t=5,conv3_t=10)
    assert configure_training_thresholds(model,settings)==settings
    assert state_sha256(model)==before
    assert model.conv1_t==5 and model.conv2_t==5 and model.conv3_t==10


def test_smoke_or_source_audit_cannot_silently_change_into_an_activation_training_branch():
    from tools.build_research_vision_jobs import build
    for operation in ('smoke','audit'):
        with pytest.raises(ValueError,match='new training branch'):
            build('unused',operation=operation,initial_model_settings=dict(conv1_t=5,conv2_t=5,conv3_t=10))
