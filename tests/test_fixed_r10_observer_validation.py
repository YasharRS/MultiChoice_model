from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from behavioral.pilot.common import read
from tools import fit_frozen_subset_humans as study


def fixture():
    human=[];native=[]
    for label in range(3):
        for image in range(5):
            source=f'{label}/{image}'
            for noise in (.68,.74,.8,.86,.92):
                for subject in range(20):
                    choice=(label+(subject==19))%3
                    dt=.5+.01*subject+.03*image
                    human.append(dict(source_id=source,subject_id=str(subject),noise_level=noise,
                        true_label_vision=label,choice_vision=choice,correct=choice==label,
                        decision_time_s=dt,reaction_time_s=dt+.5,confidence_0_100=70-image-subject))
                for repeat in range(10):
                    native.append(dict(source_id=source,noise_level=noise,label=label,repeat=repeat,
                        choice=label,tie=False,timeout=False,L_s=.5+.01*repeat,gap_hz=repeat+5))
    layout=SimpleNamespace(paired_with=lambda other:False)
    models={name:dict(rows=deepcopy(native),layout=layout) for name in ('reference','candidate')}
    return human,models


def mock_backend(monkeypatch,converged=True):
    def fit(target,native,kind,refine=False,**kwargs):
        return dict(status=('converged' if converged else 'no_converged_fit') if refine else 'moment_coarse_only',
            confidence={'kind':kind},theta=[float(np.mean([r['confidence_0_100'] for r in target.rows])),
                                           *target.norms.values()])
    def score(target,native,calibration):
        value=float(np.mean([r['confidence_0_100'] for r in target.rows]))/100
        if calibration['confidence']['kind']=='histogram':value=1-value
        return dict.fromkeys(study.METRICS,value)
    monkeypatch.setattr(study.fast_observation,'fit',fit)
    monkeypatch.setattr(study.fast_observation,'score',score)
    monkeypatch.setattr(study,'descriptive',lambda *args:({},None))


def files(tmp_path):
    ref=tmp_path/'reference.json';candidate=tmp_path/'candidate.json';root=tmp_path/'human';root.mkdir()
    for path in (ref,candidate,root/'cohort.json',root/'trials.csv'):path.write_text('{}')
    return ref,candidate,root


def test_outer_heldout_responses_cannot_change_training_selection_or_calibration(tmp_path,monkeypatch):
    human,models=fixture();ref,candidate,root=files(tmp_path);mock_backend(monkeypatch)
    monkeypatch.setattr(study,'load',lambda *args:({'task':'3class'},human,models,{}))
    study.run(ref,candidate,root,tmp_path/'before',seconds=120)
    groups=study.folds(human,'source');changed=deepcopy(human)
    for row in changed:
        if groups[row['source_id']]==0:
            row['confidence_0_100']=1
            row['decision_time_s']*=4;row['reaction_time_s']*=4
    monkeypatch.setattr(study,'load',lambda *args:({'task':'3class'},changed,models,{}))
    study.run(ref,candidate,root,tmp_path/'after',seconds=120)
    for name in models:
        before=read(tmp_path/'before/source_0'/name/'result.json')
        after=read(tmp_path/'after/source_0'/name/'result.json')
        assert before['selection_sha256']==after['selection_sha256']
        assert before['calibration']==after['calibration']
        assert before['validation']!=after['validation']


def test_nonconverged_outer_fits_have_no_valid_score_or_pooled_refit(tmp_path,monkeypatch):
    human,models=fixture();ref,candidate,root=files(tmp_path);mock_backend(monkeypatch,False)
    monkeypatch.setattr(study,'load',lambda *args:({'task':'3class'},human,models,{}))
    result=study.run(ref,candidate,root,tmp_path/'failed',seconds=120)
    assert result['status']=='incomplete_or_nonconverged'
    assert 'aggregate' not in result and 'pooled_refits' not in result
    assert all('validation' not in m for fold in result['folds'] for m in fold['models'].values())
