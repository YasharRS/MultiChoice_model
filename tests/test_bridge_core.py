import json
import numpy as np
import pytest
from bridge.pooling import PoolingModel,fit_pooling
from bridge.calibration import prepare_split_manifest,calibration_candidates,select_candidate
from bridge.schedule import construct_schedule
from bridge import data


def toy_events():
    events = np.zeros((6,30,400),dtype=np.uint16)
    labels = np.repeat(np.arange(3),2)
    for i,label in enumerate(labels):
        events[i,2+label,label] = 3
        events[i,8+label,label+3] = 2
    # One channel tied between classes; another silent channel.
    events[:,4,20] = 1
    return events,labels


@pytest.mark.parametrize("method",["sum","globalmax"])
def test_train_only_assignment_excludes_ties_and_preserves_temporal_order(method):
    events,labels = toy_events()
    model = fit_pooling(events,labels,["cow","dog","horse"],method,list(map(str,range(6))),{})
    assert model.channel_class[:6] == [0,1,2,0,1,2]
    assert model.channel_class[20] == -1
    assert model.channel_class[399] == -1
    evidence = model.transform(events)
    assert evidence.shape == (6,30,3)
    assert np.flatnonzero(evidence[0,:,0]).tolist() == [2,8]
    assert evidence[0,2,0] == (1.5 if method == "sum" else .5)
    np.testing.assert_array_equal(model.transform(np.zeros_like(events)),0)
    restored = PoolingModel.from_json(model.to_json())
    np.testing.assert_array_equal(restored.transform(events),evidence)


def test_pool_mean_mass_and_independence_from_test_labels():
    events,labels = toy_events()
    arguments = (events,labels,["cow","dog","horse"],"sum",list(map(str,range(6))),{"split":"train_clean"})
    model = fit_pooling(*arguments)
    test = np.ones((2,30,400),dtype=int)
    np.testing.assert_array_equal(model.transform(test),1)
    test_labels = np.array([0,1])
    before = model.to_json()
    test_labels[:] = 2
    model.transform(test)
    assert fit_pooling(*arguments).to_json() == before


def test_empty_class_and_alignment_fail_closed():
    e,y = toy_events()
    with pytest.raises(ValueError,match="Empty class"):
        fit_pooling(e*0,y,["a","b","c"],"sum",list(map(str,range(6))),{})
    with pytest.raises(ValueError,match="alignment"):
        fit_pooling(e,y[:-1],["a","b","c"],"sum",list(map(str,range(6))),{})


def test_source_split_is_stratified_disjoint_and_reproducible():
    rows = [dict(source_id=f"{k}/{i}",label=k,class_name=name,split="train_clean",noise_level=0)
            for k,name in enumerate(("a","b","c")) for i in range(60)]
    split = prepare_split_manifest(rows,["a","b","c"])
    assert len(split["holdout_indices"]) == 36
    assert len(split["calibration_indices"]) == 30
    assert not set(split["fit_source_ids"]) & set(split["holdout_source_ids"])
    assert set(split["calibration_source_ids"]) <= set(split["holdout_source_ids"])
    assert split == prepare_split_manifest(rows,["a","b","c"])
    rows[0]["split"] = "test_clean"
    with pytest.raises(ValueError,match="clean TRAIN"):
        prepare_split_manifest(rows,["a","b","c"])


def test_candidate_order_and_deterministic_accuracy_gain_method_tiebreak():
    candidates = calibration_candidates()
    assert [(r["method"],r["gain_multiplier"]) for r in candidates[:5]] == [("sum",v) for v in (.5,1,2,4,8)]
    results = [dict(r,balanced_accuracy=.5) for r in candidates]
    assert select_candidate(results)["method"] == "sum"
    assert select_candidate(results)["gain_multiplier"] == .5
    results[-1]["balanced_accuracy"] = .6
    assert select_candidate(results) is results[-1]


def test_schedule_rounds_all_bin_boundaries_and_keeps_zero_prehistory_and_tail():
    e = np.zeros((2,30,3))
    e[0,:,0] = np.arange(1,31)
    rates = construct_schedule(e,2.)
    assert rates.shape == (30000,2,3)
    assert not rates[:500].any() and not rates[5500:].any()
    boundaries = np.rint(np.linspace(50,550,31)/.1).astype(int)
    for i,(start,stop) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        assert np.all(rates[start:stop,0,0] == (i+1)*2)
    assert not rates[:,1].any()
    with pytest.raises(ValueError,match="saturates"):
        construct_schedule(e,10000.)


def test_cache_row_alignment_is_bound_to_frozen_manifest(tmp_path,monkeypatch):
    classes = ("cow","dog","horse")
    monkeypatch.setitem(data.TASKS,"3class",(classes,(3,3,3),"3class-both"))
    cache = "condition/cache"
    rows = {}
    for split in data.SPLITS:
        rows[split] = [dict(path=f"/{split}/{k}.png",relative_path=f"{k}.png",label=k,class_name=name,
            source_id=f"{'tr' if split=='train_clean' else 'te'}/{k}",noise_level=1. if split=='test_noisy' else 0.,split=split)
            for k,name in enumerate(classes)]
    identity = dict(task_id="3class",class_names=list(classes),preprocessing={"profile":"v31_reference"},
        run_kind="full",checkpoint={"checkpoint_sha256":"c"*64,"parameter_sha256":"p"*64},manifest=rows)
    condition = dict(task="3class",profile="v31_reference",run_manifest="condition/run_manifest.json",
        cache_marker=cache+"/complete.json",cache_directory=cache,geometry=[30,400,15,15],checkpoint_sha256="c"*64,parameter_sha256="p"*64)
    files = {}
    def save(name,value):
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith(".npy"):
            np.save(path,value)
        else:
            path.write_text(json.dumps(value),encoding="utf-8")
        files[name] = dict(bytes=path.stat().st_size,sha256=data.sha256(path))
    for split in data.SPLITS:
        save(cache+f"/samples_{split}.json",rows[split])
        save(cache+f"/temporal_event_counts_{split}.npy",np.zeros((3,30,400),dtype=np.uint16))
    marker = dict(geometry=[30,400,15,15],schema_version=2,identity=identity,parameter_sha256="p"*64,
        identity_sha256=__import__('hashlib').sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
        file_sha256={name.split('/')[-1]:value['sha256'] for name,value in files.items()})
    save(condition["run_manifest"],dict(identity=identity))
    save(condition["cache_marker"],marker)
    manifest = dict(schema="vision_fast_features_v1",status="features_complete",stage="extract",run_id="20261028t213755z",
        job="3class-both",kernel_slug="test",bundle_sha256="b"*64,conditions=[condition],files=files,
        expected_checkpoint_sha256={"3class":"c"*64})
    (tmp_path/"fast_feature_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    result = data.load_task_cache(tmp_path,"3class")
    assert result["events"]["train_clean"].shape == (3,30,400)
    # Reordering a row and updating the file's outer hash still fails identity alignment.
    changed = list(reversed(rows["test_clean"]))
    save(cache+"/samples_test_clean.json",changed)
    marker["file_sha256"]["samples_test_clean.json"] = files[cache+"/samples_test_clean.json"]["sha256"]
    save(condition["cache_marker"],marker)
    manifest["files"] = files
    (tmp_path/"fast_feature_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    with pytest.raises(ValueError,match="not aligned"):
        data.load_task_cache(tmp_path,"3class")
