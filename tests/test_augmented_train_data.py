"""Sparse augmented TRAIN storage keeps image/time/group alignment and hashes."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix,save_npz
from behavioral.pilot.common import write,sha
from bridge.augmented_data import load_augmented


def test_sparse_train_rows_keep_their_thirty_bins_and_detect_changes(tmp_path):
    x=np.zeros((2,30,4),dtype=np.uint16);x[0,5,1]=2;x[1,12,3]=1
    times=tmp_path/'times.npz';totals=tmp_path/'totals.npz';save_npz(times,csr_matrix(x.reshape(60,4)));save_npz(totals,csr_matrix(x.sum(axis=1)))
    rows=tmp_path/'rows.json';write(rows,[dict(source_id='a',label=0,noise_level=0.),dict(source_id='a',label=0,noise_level=.68)])
    designs={'times':dict(path=str(times),sha256=sha(times),shape=[60,4],nnz=2),'totals':dict(path=str(totals),sha256=sha(totals),shape=[2,4],nnz=2)}
    proof=tmp_path/'proof.json';write(proof,dict(schema='verified_augmented_train_csr_v1',tasks={'3class':dict(status='verified',classes=['a','b','c'],
        samples_path=str(rows),samples_sha256=sha(rows),designs={'0.5':designs},representation='global_sum',checkpoint_sha256='frozen',parameter_sha256='original',source_origin='TRAIN')}))
    data=load_augmented(proof,'3class',.5)
    np.testing.assert_array_equal(data['matrices']['times'].toarray().reshape(2,30,4),x)
    assert data['rows'][0]['source_id']==data['rows'][1]['source_id']
    with times.open('ab') as f:f.write(b'corrupted')
    with pytest.raises(ValueError,match='matrix changed'):load_augmented(proof,'3class',.5)
