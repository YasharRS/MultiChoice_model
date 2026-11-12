import numpy as np

from tools import audit_goal43_k3_clip_leader_reliability as assay


def test_physical_prefix_includes_only_exact_partial_bin_and_silent_control():
    widths = np.diff(np.rint(np.linspace(50.,1050.,31)/.1))*1.e-4
    rates = np.zeros((2,30,3))
    rates[0,7,1] = 100.
    rates[0,8,0] = 1000.
    features,leaders,dose,silent,active = assay.early_physical(rates,widths)
    assert active[:9].tolist() == [333,334,333,333,334,333,333,167,0]
    np.testing.assert_allclose(features[0],[np.log1p(100.*167/2500.),1.])
    assert leaders.tolist() == [[False,True,False],[True,True,True]]
    assert dose.tolist() == [1.,1./3]
    assert silent.tolist() == [False,True]


def test_visual_training_margin_removes_all_masks_of_assessed_source(monkeypatch):
    sources = np.repeat(np.arange(9),5)
    inner = np.repeat(np.arange(3),15)
    labels = np.repeat(np.tile(np.arange(3),3),5)
    x = np.arange(len(sources))[:,None]
    calls = []
    def margin(x, labels, train, query):
        calls.append((sources[train],sources[query]))
        return np.full(query.sum(),train.sum(),dtype=float)
    monkeypatch.setattr(assay,"centroid_margin",margin)
    margin_bank = assay.visual_cue(x,labels,sources,inner)
    assert margin_bank.shape == (3,45)
    assert len(calls) == 3*(1+6)
    assert all(not set(train)&set(query) for train,query in calls)
    for f in range(3):
        assert np.all(margin_bank[f,inner==f] == 30)
        assert np.all(margin_bank[f,inner!=f] == 25)


def test_shuffle_projects_full_response_at_destination_leader():
    share = np.array([[.8,.1,.1],[.2,.6,.2],[.2,.3,.5]])
    leader = np.array([[True,False,False],[False,True,False],[True,True,True]])
    shuffle = np.array([[0,1,2],[1,0,2]])
    actual = assay.project_agreement(share,leader,shuffle)
    np.testing.assert_allclose(actual,[[.8,.6,1./3],[.2,.1,1./3]])


def test_assessment_targets_cannot_change_their_own_fold_predictions():
    inner = np.repeat(np.arange(3),3)
    x = np.broadcast_to(np.arange(9,dtype=float)[None,:,None],(3,9,1))
    y = np.array([[.1,.2,.3,.4,.5,.6,.7,.8,.9]])
    original = assay.predict(x,y,inner)[0]
    y[:,inner==0] = .99
    changed = assay.predict(x,y,inner)[0]
    np.testing.assert_array_equal(original[:,inner==0],changed[:,inner==0])
    assert np.any(original[:,inner!=0]!=changed[:,inner!=0])
