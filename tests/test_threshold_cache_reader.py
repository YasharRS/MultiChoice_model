"""Threshold evidence never loses source order or crosses cached settings."""
import numpy as np
import pytest
from behavioral.pilot.common import write,sha
from bridge.threshold_data import load_threshold_cache


def fixture(tmp_path):
    samples=tmp_path/'samples.json';write(samples,[dict(source_id='a'),dict(source_id='b')])
    chunks=[]
    for i in range(2):
        region=np.zeros((1,30,400,3,3),dtype=np.uint8);region[0,3,i,0,0]=1
        total=region.sum(axis=(-2,-1)).astype(np.uint16);zero=np.zeros_like(region)
        p=tmp_path/f'chunk{i}.npz'
        np.savez_compressed(p,t0p5_regional_sum=region,t0p5_global_sum=total,t2_regional_sum=zero,t2_global_sum=np.zeros_like(total))
        chunks.append(dict(local_path=str(p),sha256=sha(p),start=i,stop=i+1))
    proof=tmp_path/'proof.json';write(proof,dict(schema='verified_frozen_thresholds_v1',status='verified',thresholds=[.5,2.],
        tasks={'3class':dict(checkpoint_sha256='original',parameter_sha256='frozen',splits={'test_noisy':dict(n=2,samples_path=str(samples),samples_sha256=sha(samples),chunks=chunks)})}))
    return proof,chunks


def test_reader_keeps_threshold_and_image_time_channel_alignment(tmp_path):
    proof,_=fixture(tmp_path);low=load_threshold_cache(proof,'3class',.5,'test_noisy');ref=load_threshold_cache(proof,'3class',2.,'test_noisy')
    assert low['arrays']['global_sum'][1,3,1]==1 and not ref['arrays']['global_sum'].any()
    assert low['samples'][0]['source_id']=='a' and low['samples'][1]['source_id']=='b'
    with pytest.raises(ValueError):load_threshold_cache(proof,'3class',1.,'test_noisy')


def test_reader_rejects_changed_compressed_feature_files(tmp_path):
    proof,chunks=fixture(tmp_path)
    with open(chunks[0]['local_path'],'ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='chunk changed'):load_threshold_cache(proof,'3class',.5,'test_noisy')
