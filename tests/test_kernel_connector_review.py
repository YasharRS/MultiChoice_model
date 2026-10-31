import copy
import json
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from behavioral.pilot.common import read,write,sha
from tools.fit_kernel_connectors import fit_context
from tools.review_kernel_connectors import select,metrics,replay_context


def test_screen_prefers_weakest_class_within_one_point_and_then_simpler_model():
    a=dict(id='a',representation='global_sum',lambda_value=.001,bandwidth_factor=1.,
        noisy_balanced_accuracy=.6,noisy_recall=[.3,.6,.9])
    b=dict(a,id='b',representation='regional_sum',noisy_balanced_accuracy=.594,noisy_recall=[.55,.594,.638])
    c=dict(a,id='c',noisy_balanced_accuracy=.589,noisy_recall=[.589]*3)
    assert select([a,b,c])['id']=='b'
    strong=dict(a,id='strong',lambda_value=.01)
    assert select([a,strong])['id']=='strong'


def test_ties_are_errors_and_do_not_become_uniform_fake_choices():
    rows=[dict(label=c,noise_level=noise) for noise in (0.,.68,.74,.8,.86,.92) for c in range(3)]
    scores=np.zeros((len(rows),6,3))
    for i,row in enumerate(rows):
        if row['label'] in (1,2):scores[i,:,1]=1
    r=metrics(scores,rows,3)
    assert r['noisy_recall']==[0.,1.,0.]
    assert r['by_noise']['0.68']['30']['confusion_matrix']==[[0,0,0,1],[0,1,0,0],[0,1,0,0]]


def test_replay_checks_actual_normal_equations_even_after_an_array_is_rehashed(tmp_path):
    rows=[dict(source_id=f'{c}/{s}',label=c,noise_level=noise,split='train_augmented')
        for c in range(3) for s in range(2) for noise in (0.,.68,.74,.8,.86,.92)]
    times=np.zeros((len(rows)*30,400))
    for i,row in enumerate(rows):
        times[i*30+2,row['label']]=1
        times[i*30+5,10+row['label']]=1-row['noise_level']/2
    data=dict(rows=rows,classes=['cow','dog','horse'],provenance=dict(representation='global_sum'),
        matrices=dict(times=csr_matrix(times),totals=csr_matrix(times.reshape(len(rows),30,400).sum(1))))
    train=np.array([i for i,row in enumerate(rows) if row['source_id'].endswith('/0')])
    valid=np.array([i for i,row in enumerate(rows) if row['source_id'].endswith('/1')])
    folder=tmp_path/'context';protocol='a'*64
    fit_context(data,train,valid,folder,lambda **kw:None,protocol)
    result=replay_context(folder,data,protocol)
    assert result['max_residual']<1e-8 and result['scores'].shape==(9,18,6,3)
    with np.load(folder/'context.npz',allow_pickle=False) as arrays:
        payload={name:arrays[name].copy() for name in arrays.files}
    payload['weights'][0,0,0]+=.1
    np.savez_compressed(folder/'context.npz',**payload)
    meta=read(folder/'context.json');meta['arrays_sha256']=sha(folder/'context.npz');write(folder/'context.json',meta)
    with pytest.raises(ValueError,match='normal equations'):
        replay_context(folder,data,protocol)
