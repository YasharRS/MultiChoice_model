"""Threshold Ridge tuning uses clean TRAIN only and safely resumes saved fits."""
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.pilot.common import write
from tools import fit_threshold_connectors as fitter


def fixture(tmp_path,monkeypatch,noisy=False):
    proof=tmp_path/'proof.json';write(proof,dict(thresholds=[.5,2.],tasks={'3class':dict(classes=['cow','dog','horse'])}))
    template=SimpleNamespace(family='linear',representation='global_sum',temporal=False)
    monkeypatch.setattr(fitter,'frozen_inputs',lambda *a:(None,template,dict(model_source=dict(sha256='frozen'))))
    rows=[dict(source_id=f's{i}',label=i%3,split='train_clean',noise_level=.68 if noisy and i==0 else 0.) for i in range(60)]
    x=np.zeros((60,30,400),dtype=np.uint16)
    for i in range(60):x[i,10+i%3,i%3]=1+i%5
    calls=[]
    def load(p,task,threshold,split):
        calls.append(split);assert split=='train_clean'
        return dict(samples=rows,arrays={'global_sum':x},provenance=dict(threshold=threshold,checkpoint_sha256='original'))
    monkeypatch.setattr(fitter,'load_threshold_cache',load)
    return proof,calls


def test_cv_and_full_refit_never_read_test_and_resume_does_not_retrain(tmp_path,monkeypatch):
    proof,calls=fixture(tmp_path,monkeypatch);output=tmp_path/'out'
    r=fitter.run(proof,'3class',output,seconds=60)
    assert r['status']=='complete' and len(r['candidates'])==2 and set(calls)=={'train_clean'}
    assert all(c['eligible_clean_train_gate'] and len(c['best']['folds'])==5 for c in r['candidates'])
    monkeypatch.setattr(fitter,'fit_evidence',lambda *a,**k:pytest.fail('Completed immutable models/folds must be reused'))
    assert fitter.run(proof,'3class',output,seconds=60)['status']=='complete'


def test_noisy_training_metadata_cannot_enter_clean_train_mapping(tmp_path,monkeypatch):
    proof,_=fixture(tmp_path,monkeypatch,noisy=True)
    with pytest.raises(ValueError,match='Only clean visual TRAIN'):fitter.run(proof,'3class',tmp_path/'out',seconds=60)
