import numpy as np
import pytest
from vision.gray_noise import GrayNoise,corrupt,encode_jpeg

def fixture():
    image=np.full((12,12,3),220,dtype=np.uint8);mask=np.zeros((12,12),np.uint8);mask[2:10,2:10]=255
    return image,mask

def test_cumulative_noise_is_nested_and_counts_selected_not_just_changed_pixels():
    image,mask=fixture();a,ma,ra=corrupt(image,mask,'cow/cow1',GrayNoise(.5));b,mb,rb=corrupt(image,mask,'cow/cow1',GrayNoise(.75))
    assert np.all(ma<=mb) and ma.sum()==32 and mb.sum()==48
    assert np.all(a[mask==0]==127) and ra['selected_pixels']==32
    assert np.array_equal(image,np.full_like(image,220)) and encode_jpeg(a).startswith(b'\xff\xd8')

def test_independent_noise_is_reproducible_without_call_order_or_machine_path():
    image,mask=fixture();spec=GrayNoise(.5,'independent')
    a,ma,ra=corrupt(image,mask,'cow/cow1',spec)
    corrupt(image,mask,'dog/dog2',GrayNoise(.9,'independent'))
    b,mb,rb=corrupt(image,mask,'cow/cow1',spec)
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(ma,mb);assert ra==rb
    with pytest.raises(ValueError):corrupt(image,mask,'C:\\data\\cow1',spec)

def test_zero_and_complete_corruption_preserve_meaning_and_require_a_valid_mask():
    image,mask=fixture();gray,selected,_=corrupt(image,mask,'cow/cow1',GrayNoise(0))
    assert not selected.any() and np.all(gray[mask>0]==220)
    gray,selected,_=corrupt(image,mask,'cow/cow1',GrayNoise(1));assert np.all(gray==127) and selected.sum()==64
    with pytest.raises(ValueError):corrupt(image,mask[:4],'cow/cow1',GrayNoise(.5))
    with pytest.raises(ValueError):corrupt(image,np.zeros_like(mask),'cow/cow1',GrayNoise(.5))
