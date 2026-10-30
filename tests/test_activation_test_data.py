"""Evaluation feature loading preserves rows/bins and rejects changed archives."""
import numpy as np
import pytest
from behavioral.pilot.common import read,write,sha
from bridge.activation_data import load_activation_test


def test_activation_test_loading_is_bound_to_spatial_temporal_and_row_hashes(tmp_path):
    rows=tmp_path/'samples.json';write(rows,[dict(source_id='cow/1',label=0,noise_level=.68),dict(source_id='dog/1',label=1,noise_level=.68)])
    p=tmp_path/'features.npz';g=np.zeros((2,30,400),dtype=np.uint16);r=np.zeros((2,30,400,3,3),dtype=np.uint8);g[0,20,4]=1;r[0,20,4,1,1]=1
    np.savez_compressed(p,global_sum=g,regional_sum=r);proof=tmp_path/'proof.json'
    entry=dict(status='verified',classes=['cow','dog','horse'],checkpoint_sha256='fixed',parameter_sha256='fixed',profile='gray_background',activation_settings=dict(conv1_t=5,conv2_t=5),threshold=10.,splits=dict(test_noisy=dict(n=2,samples_path=str(rows),samples_sha256=sha(rows),chunks=[dict(local_path=str(p),sha256=sha(p),start=0,stop=2)])))
    write(proof,dict(schema='verified_activation_test_features_v1',status='verified',test_used_for_selection=False,tasks={'3class':entry}))
    data=load_activation_test(proof,'3class','test_noisy');np.testing.assert_array_equal(data['arrays']['global_sum'],g)
    assert data['provenance']['threshold']==10. and data['samples'][0]['source_id']=='cow/1'
    with p.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='chunk changed'):load_activation_test(proof,'3class','test_noisy')
