import copy
import importlib.util
from pathlib import Path
import pytest

SOURCE = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart/tools/fit_shared_K3_cowhorse_native_residual.py')
spec = importlib.util.spec_from_file_location('_CowHorse_residual_test', SOURCE)
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


def inputs():
    samples = [dict(source_id='A', noise_level=.68, label=0), dict(source_id='B', noise_level=.68, label=2)]
    target = dict(images=2, observations=4, image_metadata={'0': ['A', .68, 0], '1': ['B', .68, 2]})
    native = [dict(index=0, repeat=0, source_id='A', noise_level=.68, label=0, choice=0, tie=False, timeout=False),
              dict(index=1, repeat=0, source_id='B', noise_level=.68, label=2, choice=-1, tie=True, timeout=False)]
    human = [dict(task='3class', source_id=sample['source_id'], noise_level=str(sample['noise_level']),
                  subject_id=str(person), choice_vision=str(choice), true_label_vision=str(sample['label']),
                  valid_choice='True', valid_DT='True', vision_sample_index=str(i))
             for i, sample in enumerate(samples) for person, choice in enumerate(([2, 2], [0, 2])[i])]
    return samples, target, native, human


def test_image_matched_contrast_and_undefined_response():
    y, coverage = subject.build_residual(*inputs())
    assert y.tolist() == [2., 0.]
    assert coverage['native_paths'] == 2
    assert coverage['ties_and_timeouts_kept_as_zero_signed_contrast']
    assert coverage['C1_mask_applied_to_choice'] is False


def test_duplicate_human_image_person_is_rejected():
    samples, target, native, human = inputs()
    with pytest.raises(ValueError, match='Duplicate person/image'):
        subject.build_residual(samples, target, native, human + [copy.deepcopy(human[0])])


def test_missing_native_image_is_rejected():
    samples, target, native, human = inputs()
    with pytest.raises(ValueError, match='Missing native images'):
        subject.build_residual(samples, target, native[:1], human)


def test_simultaneous_tie_timeout_is_rejected():
    samples, target, native, human = inputs()
    native[1]['timeout'] = True
    with pytest.raises(ValueError, match='Invalid native decision state'):
        subject.build_residual(samples, target, native, human)


def test_wrong_original_index_is_rejected():
    samples, target, native, human = inputs()
    human[0]['vision_sample_index'] = '1'
    with pytest.raises(ValueError, match='Human original index mismatch'):
        subject.build_residual(samples, target, native, human)


def test_invalid_DT3_row_is_not_silently_retained():
    samples, target, native, human = inputs()
    human[0]['valid_DT'] = 'False'
    with pytest.raises(ValueError, match='Invalid DT3 choice row'):
        subject.build_residual(samples, target, native, human)
