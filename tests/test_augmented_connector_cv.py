"""All variants of an image stay together and noisy TRAIN, not TEST, ranks models."""
import numpy as np
import pytest
import json
from scipy.sparse import csr_matrix
import tools.fit_augmented_connectors as runner
from tools.fit_augmented_connectors import source_folds,rank,LEVELS
from bridge.augmented_evidence import RobustEvidenceModel
from tools.run_augmented_connector_fits import cpu_window
from tools.prepare_augmented_evidence import selected_mappings


def rows():
    return [dict(source_id=f'{c}-{i}',label=c,noise_level=n,split='train_augmented')
        for c in range(3) for i in range(10) for n in LEVELS]


def test_augmented_source_folds_are_grouped_balanced_and_order_independent():
    r=rows();fold,assignment=source_folds(r,3)
    assert all(len({fold[i] for i,x in enumerate(r) if x['source_id']==s})==1 for s in assignment)
    assert source_folds(r[::-1],3)[1]==assignment
    for c in range(3):assert np.bincount([f for s,f in assignment.items() if s.startswith(str(c)+'-')],minlength=5).tolist()==[2]*5
    r[0]['split']='test_noisy'
    with pytest.raises(ValueError):source_folds(r,3)


def test_incomplete_duplicate_or_conflicting_source_rows_fail():
    for variant in (rows()[1:],rows()+[rows()[0]]):
        with pytest.raises(ValueError):source_folds(variant,3)
    r=rows();r[1]['label']=2
    with pytest.raises(ValueError):source_folds(r,3)


def test_selection_uses_noisy_validation_and_favors_original_threshold_on_tie():
    a=dict(noisy_balanced_accuracy=.7,parameters=1200,threshold=.5,mode='instant',alpha=1.,clean_balanced_accuracy=.99)
    b=dict(a,noisy_balanced_accuracy=.8,clean_balanced_accuracy=.5)
    assert min((a,b),key=rank) is b
    c=dict(a,threshold=2.)
    assert min((a,c),key=rank) is c


def test_cpu_workers_wait_until_native_human_fits_cannot_overlap():
    assert not cpu_window(dict(status='running',part='b3',phase='monitoring_native_jobs_and_backups'),'b4')
    assert not cpu_window(dict(status='running',part='b4',phase='verifying_full_native_banks_and_fitting_humans'),'b4')
    assert cpu_window(dict(status='running',part='b4',phase='monitoring_native_jobs_and_backups'),'b4')
    assert cpu_window(dict(status='needs_scientific_review',phase='bounded_search_finished_requires_review'),'b4')
    assert not cpu_window(dict(status='needs_review',phase='stopped_without_retry'),'b4')


def test_complete_cv_refits_on_audited_train_and_resumes_identical_folds(tmp_path,monkeypatch):
    r=[dict(source_id=f'{c}-{i}',label=c,noise_level=n,split='train_augmented')
        for c in range(3) for i in range(5) for n in LEVELS]
    x=np.zeros((len(r),30,400),dtype=np.uint16)
    for i,row in enumerate(r):x[i,10+row['label'],row['label']]=2 if row['noise_level']==0 else 1
    d=dict(rows=r,classes=['a','b','c'],matrices=dict(times=csr_matrix(x.reshape(-1,400)),totals=csr_matrix(x.sum(axis=1))),
        provenance=dict(representation='global_sum',original_weight_hash='fixture'))
    monkeypatch.setattr(runner,'load_augmented',lambda *args:d)
    proof=tmp_path/'proof.json';proof.write_text(json.dumps(dict(tasks={'3class':dict(status='verified')})))
    output=tmp_path/'result';report=runner.run(proof,'3class',output,seconds=60)
    assert report['status']=='complete' and len(report['candidates'])==8
    assert all(c['noisy_balanced_accuracy']==1. for c in report['candidates'])
    assert report['selected_by_family']['linear']['threshold']==2.
    assert report['selected_by_family']['linear']['mode']=='instant'
    assert set(selected_mappings(report))=={'soft','linear'}
    model=RobustEvidenceModel.load(report['selected_by_family']['linear']['model_path'])
    assert model.fit_manifest['source_count']==15 and model.fit_manifest['row_count']==90
    assert not model.transform(np.zeros((1,30,400),dtype=np.uint16)).any()
    before={p.name:p.read_bytes() for p in (output/'folds').glob('*.json')}
    again=runner.run(proof,'3class',output,seconds=60)
    assert again['status']=='complete' and before=={p.name:p.read_bytes() for p in (output/'folds').glob('*.json')}
