import numpy as np
import pytest
from tools.audit_stable_subject_sensitivity import statistic,source_halves


def test_same_stimulus_difficulty_without_person_effect_does_not_create_consistency():
    a=np.repeat(np.array([0,1,0,1])[:,None],20,axis=1)
    s=statistic(a,np.array([0,1,0,1]))
    assert s['cross_source_half_covariance']==0 and s['split_half_correlation'] is None


def test_consistent_participant_differences_survive_disjoint_source_halves():
    a=np.repeat((np.arange(20)>9)[None,:],60,axis=0)
    s=statistic(a,np.arange(60)%2)
    assert s['split_half_correlation']==pytest.approx(1.) and s['person_accuracy_sd']==pytest.approx(.5)
    perm=np.tile(np.arange(20),(60,1));perm[30:]=np.arange(20)[::-1]
    # Swapping the second half reverses the person effect without changing any
    # image histogram. The test measures consistency, not pooled accuracy.
    b=a.copy();b[np.arange(60)%2==1]=a[np.arange(60)%2==1,::-1]
    t=statistic(b,np.arange(60)%2)
    assert t['split_half_correlation']==pytest.approx(-1.)


def test_source_halves_never_split_noise_versions_or_require_human_outcomes():
    rows=[dict(source_id=f'class{k}-source{s}',label=k,noise_level=n) for k in range(4) for s in range(28) for n in [.68,.74,.8,.86,.92]]
    h=source_halves(rows)
    assert sum(h==0)==sum(h==1)==280
    for i in range(0,len(rows),5):assert len(set(h[i:i+5]))==1
