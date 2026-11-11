"""Check cluster dependence and fixed-fold replay using synthetic outcomes only."""

import numpy as np
import pytest

from tools import uncertainty_goal38_paired_recurrence_choice as uncertainty


def test_class_stratified_counts_and_positive_paired_stream_weights():
    rng = np.random.default_rng(13)
    w = uncertainty.cluster_counts(rng, [[0,2,4], [1,3]], 6, 25)
    assert np.array_equal(w[:,[0,2,4]].sum(1), np.full(25,3))
    assert np.array_equal(w[:,[1,3]].sum(1), np.full(25,2))
    assert not w[:,5].any()
    clusters = np.array([[1.,2.,3.,4.], [4.,3.,2.,1.]])
    slots = np.array([[[0,1,2]], [[1,0,2]], [[0,2,3]]])
    local = uncertainty.normalize_repeats(clusters, slots)
    np.testing.assert_allclose(local.sum(axis=-1), 1)
    np.testing.assert_array_equal(local[:,0,0,0], local[:,1,0,1])
    np.testing.assert_allclose(local[:,0,0,0]/local[:,0,0,2], local[:,2,0,0]/local[:,2,0,1])


def test_human_frequencies_exclude_missing_within_subject_and_use_whole_subject_weight():
    grid = np.zeros((2,2,1,3), dtype=bool)
    grid[0,0,0,0] = grid[1,0,0,1] = grid[1,1,0,2] = True
    masses_s = np.array([[1.,3.]])
    masses_h = np.array([[1.,2.]])
    got = uncertainty.human_frequencies(grid, masses_s, masses_h)
    np.testing.assert_allclose(got, [[[1/3,1/6,1/2]]])


@pytest.mark.parametrize("k", [3,4])
def test_task_intervals_replay_original_fold_points_and_preserve_shared_seed(monkeypatch,k):
    choice = uncertainty.choice
    monkeypatch.setattr(uncertainty,"DRAWS",11)
    task = f"{k}class"
    subjects = [f"p{n}" for n in range(20)]
    sources = [f"c{label}_{i}" for label in range(k) for i in range(5)]
    labels = {source:i//5 for i,source in enumerate(sources)}
    human = [
        dict(subject_id=person,source_id=source,noise_level=noise,true_label_vision=labels[source],
             choice_vision=(labels[source]+int(person[1:])%3+i%2)%k,valid_choice=True)
        for person in subjects for source in sources for i,noise in enumerate(uncertainty.NOISES)
    ]
    views,pairs = [],[]
    for rep in range(3):
        for j,source in enumerate(sources):
            label = labels[source]
            for n,noise in enumerate(uncertainty.NOISES):
                image = 5*j+n
                slot = (image+rep)%20
                identity = dict(index=image,repeat=rep,noise_level=noise,source_id=source,label=label)
                physical = dict(seed=2026110201,slot=slot,version=1)
                off = dict(choice=-1,tie=slot%3==0,timeout=slot%3!=0) if slot%5==0 else dict(
                    choice=(label+slot%2)%k,tie=False,timeout=False)
                on = dict(choice=label,tie=False,timeout=False)
                views.append(dict(identity,outcomes=dict(ON=on,OFF=off,direct_sensory_dose=on,protected_reference_R3=on)))
                pairs.append(dict(identity,original_ON=physical,OFF_physical=physical))
    protocol = dict(human_rows=len(human),folds={
        "source":[dict(validation_ids=sources[i::5]) for i in range(5)],
        "subject":[dict(validation_ids=subjects[i::5]) for i in range(5)],
    })
    lock = dict(views=views,folds={})
    held = dict(folds={})
    for grouping,specs in protocol["folds"].items():
        for i,spec in enumerate(specs):
            ids = set(spec["validation_ids"])
            fold = f"{grouping}_{i}"
            train = choice.human_choices([r for r in human if r[grouping+"_id"] not in ids],k)
            ht = choice.human_choices([r for r in human if r[grouping+"_id"] in ids],k)
            noise_only = choice.noise_only_model(train)
            lock["folds"][fold] = dict(ownTRAIN_noise_only=noise_only)
            held["folds"][fold] = choice.report(choice.select_native(views,grouping,ids),ht,noise_only,
                                                dict(choice_jsd=.05,accuracy=.05))
    monkeypatch.setattr(uncertainty,"rows",lambda _:pairs)
    monkeypatch.setattr(choice,"human_subset",lambda *_:human)
    got = uncertainty.task_intervals(task,{"pairs":"synthetic"},lock,held,protocol,"synthetic")
    assert got["maximum_point_replay_error"] < 1e-12
    assert got["unique_original_physical_streams"] == 20 and got["unique_original_native_seeds"] == 1
    for grouping in uncertainty.GROUPINGS:
        families = got["groupings"][grouping]["families"]
        for family in families.values():
            assert family["ON_minus_direct_sensory_dose"]["choice_jsd"] == dict(estimate=0.,lower=0.,upper=0.)
        variable = families["neural_physical_stream"]["OFF_minus_ON"]["accuracy_mae"]
        assert variable["lower"] < variable["upper"]
        assert set(families) == set(uncertainty.RESAMPLING)
