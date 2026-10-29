import numpy as np
import pytest
from vision.regional import regional_counts
from bridge.evidence import fit_evidence,EvidenceModel,evidence_metrics,prepare_comparison_split
from bridge.compare_runner import confirmation_batches,technical_gate
from bridge.screen import fit_bounded


def test_regional_counts_preserve_time_channel_and_exact_global_sum():
    x=np.zeros((30,400,15,15),dtype=np.uint8)
    x[0,3,0,0]=1;x[5,8,5,5]=1;x[29,399,14,14]=1
    r=regional_counts(x)
    assert r.shape==(30,400,3,3)
    assert r[0,3,0,0]==r[5,8,1,1]==r[29,399,2,2]==1
    np.testing.assert_array_equal(r.sum(axis=(-2,-1)),x.sum(axis=(-2,-1)))
    assert r.sum()==3


def test_regional_partition_is_disjoint_and_complete():
    x=np.ones((30,400,15,15),dtype=np.uint8)
    assert np.all(regional_counts(x)==25)
    with pytest.raises(ValueError):regional_counts(x[:,:,:14,:])


@pytest.mark.parametrize("family",["soft","linear"])
@pytest.mark.parametrize("temporal",[False,True])
def test_causal_zero_preserving_evidence_and_serialization(family,temporal,tmp_path):
    x=np.zeros((30,30,400),dtype=np.uint8);y=np.repeat(np.arange(3),10)
    for i,c in enumerate(y):x[i,2+c,c]=4
    model=fit_evidence(x,y,["a","b","c"],family=family,representation="global_sum",temporal=temporal,
        source_ids=[str(i) for i in range(len(x))],provenance={"test":"synthetic"},alpha=1 if family=="linear" else None)
    e=model.transform(x)
    assert evidence_metrics(e,y,3)["accuracy"]==1
    assert np.count_nonzero(model.transform(np.zeros_like(x)))==0
    future=x.copy();future[:,20:]=3
    np.testing.assert_array_equal(e[:,:20],model.transform(future)[:,:20])
    p=tmp_path/"model.npz";model.save(p)
    np.testing.assert_array_equal(EvidenceModel.load(p).transform(x),e)
    with pytest.raises(FileExistsError):model.save(p)


def test_soft_weights_do_not_require_exclusive_preferred_channels():
    means=np.array([[8,1,1,1],[6,6,2,2],[1,8,1,1],[1,1,8,8]],dtype=np.uint8)
    assert not np.any(means.argmax(axis=0)==1)
    x=np.zeros((40,30,400),dtype=np.uint8);y=np.repeat(np.arange(4),10)
    for i,c in enumerate(y):x[i,0,:4]=means[c]
    model=fit_evidence(x,y,["car","cow","cup","pear"],family="soft",representation="global_sum",temporal=False,
        source_ids=list(map(str,range(40))),provenance={})
    assert np.any(model.weights[1]>0)
    assert model.transform(x)[y==1,:,1].sum()>0


def test_split_is_balanced_group_disjoint_and_ignores_test_labels():
    rows=[dict(split="train_clean",noise_level=0,label=c,class_name=str(c),source_id=f"{c}-{i}") for c in range(3) for i in range(100)]
    split=prepare_comparison_split(rows,["0","1","2"])
    sets=[set(split["indices"][r]) for r in ("fit","screen","gpu")]
    assert list(map(len,sets))==[240,30,30]
    assert not any(a&b for a,b in ((sets[0],sets[1]),(sets[0],sets[2]),(sets[1],sets[2])))
    assert set(split["gpu_calibration_indices"])==sets[2]
    assert set(sum(split["folds"],[]))==sets[0]
    assert split==prepare_comparison_split(rows,["0","1","2"])


def test_confirmation_has_three_distinct_new_slots_per_image():
    items=[dict(split="train_clean",index=i,repeat=0) for i in range(40)]
    seen={i:[] for i in range(40)}
    for batch in confirmation_batches(items):
        assert len(batch)==20
        for slot,item in enumerate(batch):
            if item is not None:seen[item["index"]].append(slot)
    assert all(len(slots)==len(set(slots))==3 and i%20 not in slots for i,slots in seen.items())


def test_technical_gate_counts_missing_responses_and_every_class():
    assert technical_gate(dict(balanced_accuracy=.6,recall=[.5,.6,.7],n=30,ties=1,no_decisions=5),3)
    assert not technical_gate(dict(balanced_accuracy=.6,recall=[.5,.6,.7],n=30,ties=1,no_decisions=6),3)
    assert not technical_gate(dict(balanced_accuracy=.6,recall=[0,.9,.9],n=30,ties=0,no_decisions=0),3)


def test_fresh_process_fit_and_exact_cache_reuse(tmp_path):
    x=np.zeros((12,30,400),dtype=np.uint8);y=np.repeat(np.arange(3),4)
    for i,c in enumerate(y):x[i,1,c]=4
    path=tmp_path/"global_sum_train_clean.npy";np.save(path,x)
    data=dict(classes=["a","b","c"],samples={"train_clean":[dict(label=int(c),source_id=str(i)) for i,c in enumerate(y)]},
              provenance={"synthetic":True},resolve=lambda name:path)
    spec=dict(family="linear",representation="global_sum",temporal=False,alpha=1.)
    model,p=fit_bounded(data,spec,list(range(12)),tmp_path/"fits",wall_seconds=30)
    again,q=fit_bounded(data,spec,list(range(12)),tmp_path/"fits",wall_seconds=30)
    assert p==q
    np.testing.assert_array_equal(model.transform(x),again.transform(x))


@pytest.mark.parametrize("k",[3,4])
def test_long_schedule_is_not_cut_by_legacy_sensory_gate(k):
    brian=pytest.importorskip("brian2")
    from decision.config import WangConfig
    from decision.model import build_network
    from decision.inputs import RateSchedule
    from bridge.schedule import construct_schedule
    schedule=construct_schedule(np.ones((20,30,k)),40,offset_ms=1050)
    assert np.all(schedule[5500:10500]==40) and not np.any(schedule[10500:])
    cfg=WangConfig(k,batch_size=20,stim_on_ms=50,stim_off_ms=1050)
    net=build_network(cfg,backend="numpy",stimulus_rates_hz=RateSchedule(schedule))
    assert net.objects["stimulus_e_connection"].namespace["stim_off"]/brian.ms==1050
    assert net.stimulus_rates(700*brian.ms,0)/brian.Hz==40
