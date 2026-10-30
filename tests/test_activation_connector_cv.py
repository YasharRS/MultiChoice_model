"""Full source-fold confirmation uses only audited TRAIN and mean-loss lambda."""
import numpy as np
from scipy.sparse import csr_matrix,save_npz
from behavioral.pilot.common import write,read,sha
from tools import fit_activation_connectors as module


def test_activation_cv_groups_all_noise_derivatives_and_refits_same_regularization(tmp_path,monkeypatch):
    rows=[];arrays=[]
    for c in range(3):
        for source in range(5):
            for level in (0.,.68,.74,.8,.86,.92):
                x=np.zeros((30,400),dtype=np.uint16);x[5+c,2+c]=max(1,int(20*(1-level)))
                arrays.append(x);rows.append(dict(source_id=f'{c}/{source}',label=c,noise_level=level,split='train_augmented'))
    x=np.stack(arrays);samples=tmp_path/'samples.json';write(samples,rows);designs={}
    for name,value in (('times',x.reshape(-1,400)),('totals',x.sum(axis=1))):
        path=tmp_path/(name+'.npz');matrix=csr_matrix(value);save_npz(path,matrix);designs[name]=dict(path=str(path),sha256=sha(path),shape=list(matrix.shape),nnz=matrix.nnz)
    proof=tmp_path/'proof.json';write(proof,dict(schema='verified_augmented_train_csr_v1',status='verified',tasks={'3class':dict(status='verified',classes=['a','b','c'],
        samples_path=str(samples),samples_sha256=sha(samples),designs={'10.0':designs},representation='global_sum',checkpoint_sha256='fixed',parameter_sha256='fixed',source_origin='TRAIN',
        profile='gray_background',activation_settings=dict(conv1_t=5,conv2_t=5),selected_reference_exact=True)}))
    monkeypatch.setattr(module,'MEAN_LOSS_LAMBDAS',(.1,1.));output=tmp_path/'out';result=module.run(proof,'3class',output,60)
    assert result['status']=='complete' and result['selected']['eligible_visual_train_gate']
    assert result['selected']['noisy_balanced_accuracy']==1. and result['selected']['effective_sum_loss_alpha']==len(rows)
    assert len(read(output/'source_folds.json')['source_assignment'])==15
    meta=read(output/'models/instant.json');assert meta['fit_manifest']['regularization']['lambda_value']==1.
    assert meta['fit_manifest']['provenance']['activation_settings']==dict(conv1_t=5,conv2_t=5)
    # A resume consumes the saved models/fold records, keeping the same hashes.
    again=module.run(proof,'3class',output,60)
    assert again['selected']['model_sha256']==result['selected']['model_sha256']
