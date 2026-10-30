"""Old caches retain their exact settings; new activation variants need own proof."""
import pytest
from vision.noisy_train_cache import extraction_settings


def test_historical_reference_defaults_cannot_silently_change_activation_or_padding():
    job=dict(thresholds=[.5,2.]);profile,activation,levels,kind=extraction_settings(job,'3class')
    assert profile=='v31_reference' and activation==dict(conv1_t=10,conv2_t=60) and levels==[.5,2.] and kind=='original_clean_reference'
    with pytest.raises(ValueError,match='cannot claim original'):extraction_settings(dict(job,preprocessing='gray_background'),'3class')
    with pytest.raises(ValueError,match='cannot claim original'):extraction_settings(dict(job,activation_settings={'3class':dict(conv1_t=5,conv2_t=5)}),'3class')


def test_new_fixed_weight_activation_settings_require_separate_train_reference():
    job=dict(thresholds=[10.],preprocessing='gray_background',reference_kind='selected_train_activation_audit',
        activation_settings={'3class':dict(conv1_t=5,conv2_t=5)},reference_source_ids={'3class':['a']})
    assert extraction_settings(job,'3class')[2:]==([10.],'selected_train_activation_audit')
    with pytest.raises(ValueError,match='own selected-TRAIN proof'):extraction_settings(dict(job,reference_source_ids={}), '3class')
    with pytest.raises(ValueError,match='Positive early-layer'):extraction_settings(dict(job,activation_settings={'3class':dict(conv1_t=0,conv2_t=5)}),'3class')
