import copy
import json
from pathlib import Path
import numpy as np
import pytest
from tools import collect_connected_wang_results as collector
from bridge import fit_pooling
from bridge.data import fingerprint,sha256
from bridge.schedule import construct_schedule
from decision.readout import threshold_readout,causal_rates


class Files:
    def __init__(self,root):self.root=root
    def get(self,name):return self.root/name
    def json(self,name):
        value=json.loads(self.get(name).read_text())
        if not isinstance(value,dict):raise ValueError('Expected a JSON object')
        return value
    def bound(self,name,evidence):
        path=self.get(name)
        collector.require(path.stat().st_size==evidence['bytes'] and sha256(path)==evidence['sha256'],"artifact changed")
        return path


@pytest.fixture
def batch(tmp_path):
    classes=['cow','dog','horse'];a=np.zeros((6,30,400),dtype=np.uint16)
    labels=np.repeat(np.arange(3),2)
    for i,label in enumerate(labels):a[i,2+label,label]=3;a[i,8+label,label+3]=2
    samples=[dict(source_id=f'{classes[y]}/{i}',relative_path=f'{classes[y]}/{i}.png',label=int(y),class_name=classes[y],
        noise_level=0.,split='test_clean') for i,y in enumerate(labels)]
    cache=dict(events={'test_clean':a,'train_clean':a},samples={'test_clean':samples,'train_clean':samples},classes=classes,provenance={})
    model=fit_pooling(a,labels,classes,'sum',[str(i) for i in range(6)],{})
    items=[dict(split='test_clean',index=0,repeat=0),dict(split='test_clean',index=2,repeat=0)]
    evidence=np.zeros((20,30,3));evidence[:2]=model.transform(a[[0,2]])
    gain=model.gain_hz(1.)
    schedule=construct_schedule(evidence,gain)
    means=schedule[500:5500].mean(0);peaks=schedule[500:5500].max(0)
    trials=[]
    for slot,item in enumerate(items):
        sample=samples[item['index']]
        trials.append(dict(trial_uid=f"evaluating/selected/test_clean/{item['index']}/r0",stage='evaluating',candidate='selected',
            batch=0,slot=slot,split='test_clean',source_index=item['index'],source_id=sample['source_id'],relative_path=sample['relative_path'],
            label=sample['label'],class_name=sample['class_name'],noise_level=0.,repeat=0,choice=-1,choice_class=None,tie=False,timeout=True,
            crossing_time_ms=None,neural_latency_ms=None,rate_gap_hz=None,input_mean_hz=means[slot].tolist(),input_peak_hz=peaks[slot].tolist(),
            pooling='sum',gain_multiplier=1.,gain_hz=gain))
    path='connected_outputs/batches/batch_0000';folder=tmp_path/path;folder.mkdir(parents=True)
    counts=np.zeros((20,3,30000),dtype=np.uint16);times=np.arange(30000)*.1
    activity=dict(pool_counts=counts,time_ms=times,input_evidence=evidence,gain_hz=np.asarray(gain))
    for prefix in ('raster','raster_i'):
        for field in ('indices','times_ms','trial_ids','pool_ids'):
            activity[prefix+'_'+field]=np.array([],dtype=float if field=='times_ms' else int)
    readout=threshold_readout(causal_rates(counts),times)
    metadata=dict(stage='evaluating',candidate='selected',valid_slots=2,padded_slots=18,input_shape=[30000,20,3],input_window_ms=[50,550],
        bin_boundaries_ms=(np.rint(np.linspace(50,550,31)/.1)*.1).tolist(),model_sha256=fingerprint(model.to_dict()),raster_slot=0,raster_trial_uid=trials[0]['trial_uid'])
    def save():
        np.savez_compressed(folder/'activity.npz',**activity);np.savez_compressed(folder/'readout.npz',**readout)
        (folder/'trials.json').write_text(json.dumps(trials))
        metadata['artifacts']={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in folder.iterdir() if p.name!='batch.json'}
        (folder/'batch.json').write_text(json.dumps(metadata))
    save()
    return dict(inv=Files(tmp_path),path=path,cache=cache,model=model,items=items,activity=activity,readout=readout,trials=trials,metadata=metadata,save=save)


def verify(batch):
    return collector.verify_batch(batch['inv'],batch['path'],batch['cache'],batch['model'],1.,batch['items'],'evaluating','selected',0)


def test_recomputes_all_twenty_slots_but_only_scores_real_images(batch):
    rows=verify(batch)
    assert len(rows)==2
    summary=collector.metrics(rows,batch['cache']['classes'])
    assert summary['n']==2 and summary['no_decisions']==2 and summary['accuracy']==0
    assert summary['confusion_matrix'][0][-1]==summary['confusion_matrix'][1][-1]==1


def test_actual_batch_trial_lists_work_with_strict_object_inventory_reader(batch):
    with pytest.raises(ValueError,match='JSON object'):
        batch['inv'].json(batch['path']+'/trials.json')
    assert isinstance(collector.json_list(batch['inv'],batch['path']+'/trials.json'),list)
    assert len(verify(batch))==2
    with pytest.raises(ValueError,match='JSON list'):
        collector.json_list(batch['inv'],batch['path']+'/batch.json')


@pytest.mark.parametrize('field',['label','slot','source_index','source_id','trial_uid','pooling'])
def test_rejects_tampered_metadata_even_with_updated_file_hash(batch,field):
    row=batch['trials'][0]
    row[field]=row[field]+1 if isinstance(row[field],int) else row[field]+'changed'
    batch['save']()
    with pytest.raises(ValueError,match='Trial metadata'):
        verify(batch)


@pytest.mark.parametrize('kind',['padding','temporal','gain','time','readout'])
def test_rejects_tampered_physical_evidence_or_readout(batch,kind):
    if kind=='padding':batch['activity']['input_evidence'][19,0,0]=1
    elif kind=='temporal':batch['activity']['input_evidence']=batch['activity']['input_evidence'][:,::-1,:].copy()
    elif kind=='gain':batch['activity']['gain_hz']=np.asarray(999.)
    elif kind=='time':batch['activity']['time_ms'][5]=.55
    else:batch['readout']['choice'][0]=0
    batch['save']()
    with pytest.raises(ValueError):verify(batch)


def test_wrong_model_fingerprint_rejected(batch):
    batch['metadata']['model_sha256']='0'*64;batch['save']()
    with pytest.raises(ValueError,match='model/padding'):verify(batch)


def test_raster_is_bound_to_real_replica_zero_population_counts(batch):
    for field,value in dict(indices=[0],times_ms=[10.],trial_ids=[0],pool_ids=[0]).items():
        batch['activity']['raster_'+field]=np.asarray(value)
    batch['save']()
    with pytest.raises(ValueError,match='disagrees'):
        verify(batch)


def test_native_stream_slot_plan_pairs_same_five_slots_between_noise_controls():
    classes=['a','b','c'];samples={'test_clean':[],'test_noisy':[]}
    for label,name in enumerate(classes):
        for i in range(4):
            source=f'{name}/{i}'
            samples['test_clean'].append(dict(label=label,source_id=source,noise_level=0))
            samples['test_noisy'].append(dict(label=label,source_id=source,noise_level=.92))
    items=collector.repeat_items(dict(classes=classes,samples=samples))
    assert len(items)==120
    for start in (0,40,80):
        clean,noisy=items[start:start+20],items[start+20:start+40]
        assert [(r['index'],r['repeat']) for r in clean]==[(r['index'],r['repeat']) for r in noisy]
        assert [r['repeat'] for r in clean[:5]]==[0,1,2,3,4]


def test_cache_identity_requires_exact_checkpoint_and_class_order():
    p=dict(checkpoint_sha256='c',parameter_sha256='p',counts={'test_clean':108},classes=['cow','dog','horse'],feature_manifest_sha256='m',kernel_slug='a/b')
    job=dict(tasks=['3class'],expected_checkpoint_sha256={'3class':'c'},expected_parameter_sha256={'3class':'p'},
        expected_counts={'3class':{'test_clean':108}},classes=['cow','dog','horse'],extraction_source=dict(ref='a/b',feature_manifest_sha256='m'))
    collector.verify_cache_identity({'provenance':p},job)
    bad=copy.deepcopy(job);bad['classes'].reverse()
    with pytest.raises(ValueError,match='classes'):collector.verify_cache_identity({'provenance':p},bad)


def test_missing_choices_remain_in_accuracy_denominator():
    def row(label,choice,tie=False,timeout=False):return dict(label=label,choice=choice,tie=tie,timeout=timeout,neural_latency_ms=100.,rate_gap_hz=5.)
    r=collector.metrics([row(0,0),row(0,-1,timeout=True),row(1,-1,tie=True)],['a','b'])
    assert r['accuracy']==pytest.approx(1/3)
    assert r['balanced_accuracy']==pytest.approx(.25)
    assert r['neural_latency_ms_quantiles']==[100.,100.,100.]


def test_input_strength_and_response_probabilities_include_zero_tie_and_timeout_trials():
    rows=[dict(label=0,choice=0,tie=False,timeout=False,neural_latency_ms=100.,rate_gap_hz=5.,input_mean_hz=[10,0,0],input_peak_hz=[30,0,0]),
          dict(label=1,choice=-1,tie=True,timeout=False,neural_latency_ms=None,rate_gap_hz=None,input_mean_hz=[0,0,0],input_peak_hz=[0,0,0]),
          dict(label=2,choice=-1,tie=False,timeout=True,neural_latency_ms=None,rate_gap_hz=None,input_mean_hz=[0,20,0],input_peak_hz=[0,40,0])]
    r=collector.group_diagnostics(rows,['cow','dog','horse'])
    np.testing.assert_allclose(r['active_window_input_mean_hz_by_pool'],[10/3,20/3,0])
    np.testing.assert_allclose(r['active_window_input_mean_hz_quantiles_by_pool'],[[0,0,8],[0,0,16],[0,0,0]])
    np.testing.assert_allclose(r['active_window_total_input_mean_hz_quantiles'],[2,10,18])
    np.testing.assert_allclose(r['response_probabilities'],[1/3,0,0,1/3,1/3])
    assert sum(r['response_probabilities'])==pytest.approx(1.)
    assert r['zero_input_trial_count']==1 and r['zero_input_trial_fraction']==pytest.approx(1/3)
    assert collector.group_diagnostics([],['cow','dog','horse'])['zero_input_trial_fraction'] is None


def test_old_standalone_wang_pilot_cannot_be_collected_as_connected():
    class Old:
        def json(self,name):return {'schema':'wang_gpu_job_v1'}
    with pytest.raises(ValueError,match='Old/unrelated'):
        collector.source_identity(Old(),{}, {},{})


def test_blocked_four_class_task_has_no_gpu_failure_or_invented_score(monkeypatch):
    classes=['car','cow','cup','pear'];labels=np.repeat(np.arange(4),2)
    events=np.zeros((8,30,400),dtype=np.uint16)
    for i,label in enumerate(labels):
        if label==1:events[i,0,0]=1
        else:events[i,:2,{0:0,2:1,3:2}[int(label)]]=3
    rows=[dict(label=int(label),source_id=str(i)) for i,label in enumerate(labels)]
    split={'fit_indices':list(range(8))}
    monkeypatch.setattr(collector,'prepare_split_manifest',lambda rows,classes:split)
    cases=[]
    for role in ('calibration_fit','all_clean_train'):
        for method in ('sum','globalmax'):
            means=np.zeros((4,400));means[0,0]=means[2,1]=means[3,2]=6 if method=='sum' else 2
            means[1,0]=1
            assignments=[0,2,3]+[-1]*397
            cases.append(dict(role=role,method=method,pool_channel_counts=[1,0,1,1],all_zero_channels=397,
                positive_tied_channels=0,excluded_channels=397,missing_classes=['cow'],eligible=False,
                raw_class_channel_means=means.tolist(),channel_class=assignments))
    cache=dict(events={'train_clean':events},samples={'train_clean':rows},classes=classes)
    audit={'tasks':{'4class':dict(split=split,cases=cases)}}
    job={'tasks':['4class']};state=dict(status='BLOCKED_EMPTY_POPULATION',version_number=None)
    result=collector.blocked_audit(cache,audit,job,state)
    assert result['scientific_status']=='blocked_empty_population'
    assert result['verification_status']=='verified'
    assert result['execution_status']=='not_submitted' and result['score'] is None
    with pytest.raises(ValueError,match='deployment/version'):
        collector.blocked_audit(cache,audit,job,dict(state,version_number=1))
    audit['tasks']['4class']['cases'][0]['pool_channel_counts']=[0,1,1,1]
    with pytest.raises(ValueError,match='blocked'):
        collector.blocked_audit(cache,audit,job,state)
