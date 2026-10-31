"""Two-device scheduling must preserve every native path and its serial meaning."""
from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.parallel_gpu import dispatch,worker_environment,merge_worker_results,validate_counts
from behavioral.research.repeated_plan import make_repeated_plan
from tests.test_repeated_wang_plan import Capsule
from tests.test_repeated_subset_plan import setting


def plan():return make_repeated_plan(Capsule(3),'3class',setting(),shard_count=4)


def workers(p):
    allocation=dispatch(p)
    return [dict(gpu=g,status='complete',assigned_batches=allocation['batches_by_gpu'][str(g)],batches=[
        dict(index=i,n=sum(x is not None for x in p['batches'][i]['items']),
             phase=p['batches'][i]['phase'],candidate=p['batches'][i]['setting']['id'])
        for i in allocation['batches_by_gpu'][str(g)]]) for g in (0,1)]


def test_dispatch_is_disjoint_complete_and_uses_an_actual_image_for_replay():
    p=plan();a=dispatch(p);left,right=map(set,a['batches_by_gpu'].values())
    assert not left&right and left|right==set(range(len(p['batches'])))
    assert a['replay_batch_index']==2 and a['replay_owner']==0
    assert p==plan()
    assert [r['index'] for r in merge_worker_results(p,workers(p),complete=True)]==list(range(len(p['batches'])))


@pytest.mark.parametrize('damage',['owner','duplicate','missing','padding','candidate','phase','status'])
def test_bad_worker_results_cannot_become_complete_or_duplicate_data(damage):
    p=plan();w=workers(p)
    if damage=='owner':w[0]['assigned_batches']=w[1]['assigned_batches']
    elif damage=='duplicate':w[1]['batches'].append(w[0]['batches'][0])
    elif damage=='missing':w[0]['batches'].pop()
    elif damage=='padding':w[0]['batches'][-1]['n']+=1
    elif damage=='candidate':w[0]['batches'][0]['candidate']='other'
    elif damage=='phase':w[0]['batches'][0]['phase']='other'
    else:w[1]['status']='partial'
    with pytest.raises(ValueError):merge_worker_results(p,w,complete=True)


def test_partial_progress_has_only_completed_canonical_batches():
    p=plan();w=workers(p);w[0]['batches']=w[0]['batches'][:2];w[1]['batches']=[]
    assert len(merge_worker_results(p,w))==2


def test_worker_devices_build_folders_and_threads_are_isolated(tmp_path):
    a=worker_environment(0,tmp_path/'a');b=worker_environment(1,tmp_path/'b')
    assert a['CUDA_VISIBLE_DEVICES']=='0' and b['CUDA_VISIBLE_DEVICES']=='1'
    assert a['WANG_BUILD_ROOT']!=b['WANG_BUILD_ROOT']
    assert all(a[k]==b[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    with pytest.raises(ValueError):worker_environment(True,tmp_path)


@pytest.mark.parametrize('damage',['clock','shape','negative','overflow','float'])
def test_silence_is_valid_but_wrong_native_geometry_is_not(damage):
    raw=dict(pool_counts=np.zeros((20,3,30000),dtype=np.int16),time_ms=np.arange(30000)*.1)
    validate_counts(raw,3)
    if damage=='clock':raw['time_ms'][1]+=.1
    elif damage=='shape':raw['pool_counts']=raw['pool_counts'][:19]
    elif damage=='negative':raw['pool_counts'][0,0,0]=-1
    elif damage=='overflow':raw['pool_counts'][0,0,0]=241
    else:raw['pool_counts']=raw['pool_counts'].astype(float)
    with pytest.raises(ValueError):validate_counts(raw,3)


def test_dispatch_rejects_search_or_a_model_changed_between_batches():
    p=plan();p['stage']='intrinsic_search'
    with pytest.raises(ValueError):dispatch(p)


def test_parallel_batch_serializer_has_the_same_inputs_and_readouts_as_serial(tmp_path,monkeypatch):
    from tests.test_repeated_worker_serialization import replay_serializer
    from behavioral.research.parallel_gpu import save_batch
    from behavioral.research.connector_gpu import batch_input
    from behavioral.pilot.common import read
    from decision.config import WangConfig
    folder=tmp_path/'serial';replay_serializer(monkeypatch,folder,3,'robust_full_repeated')
    serial=folder/'batches/batch_0002';metadata=read(serial/'batch.json')
    capsule=Capsule(3);cfg=WangConfig(3,batch_size=20,seed=20261101,stim_off_ms=1050)
    batch={key:metadata[key] for key in ('index','items','setting','phase','global_batch_index')}
    e,gain,valid,parameters,_=batch_input(capsule,batch,cfg)
    raw=dict(pool_counts=np.zeros((20,3,30000),dtype=np.uint16),time_ms=np.arange(30000)*.1)
    job=dict(evidence_capsule=dict(manifest_sha256='actual-capsule-identity'),decision_readout=dict(threshold_hz=25.,gate_fraction=.75))
    target=tmp_path/'parallel';save_batch(target,batch,raw,e,gain,valid,parameters,capsule,cfg,job)
    actual=read(target/'batch.json')
    assert {k:v for k,v in actual.items() if k!='artifacts'}=={k:v for k,v in metadata.items() if k!='artifacts'}
    for name in ('activity.npz','readout.npz','selected_readout.npz'):
        with np.load(serial/name) as a,np.load(target/name) as b:
            assert a.files==b.files
            for key in a.files:np.testing.assert_equal(a[key],b[key])


@pytest.mark.parametrize('damage',[None,'source','unpreserved','fake_device','partial_gate','extra_paths','bad_schema'])
def test_adoption_requires_a_bound_preserved_independent_dual_device_experiment(tmp_path,monkeypatch,damage):
    import json,zipfile
    from behavioral.pilot.common import write,sha
    from behavioral.research import parallel_validation as validation
    repo=tmp_path/'repo';root=tmp_path/'work/kaggle_parallel_vision/probe';bundle=tmp_path/'source.zip'
    hashes={'native.py':'exact'};monkeypatch.setattr(validation,'source_hashes',lambda:hashes)
    with zipfile.ZipFile(bundle,'w') as z:z.writestr('validation_evidence/tunable/report.json',json.dumps(dict(passed=True,source_hashes=hashes)))
    job=dict(job='check',kernel_slug='owner/check',bundle_path=str(bundle),bundle_sha256=sha(bundle))
    jobs=repo/'dist/kaggle_parallel_vision/probe/jobs_manifest.json';write(jobs,dict(jobs=[job]))
    inv=root/'artifact_inventory/check.json';write(inv,dict(backup_complete=damage!='unpreserved'))
    case=dict(status='verified',physical_pci=['first','second'],measured_native_only_speedup=1.9,
        exact_native_replay={'both':{'passed':True}},independent_cpu_cuda_checks={str(g):{str(i):dict(passed=True) for i in range(5)} for g in (0,1)})
    proof=dict(schema='full_wang_dual_gpu_verified_v1',status='verified',version=1,parallel_native_execution_faster=True,
        new_independent_image_repetitions=0,full_neurons_per_replica=2000,replicas_per_physical_gpu=20,
        jobs_manifest_sha256=sha(jobs),ref='owner/check',inventory_sha256=sha(inv),cases={'3':case,'4':deepcopy(case)})
    if damage=='source':monkeypatch.setattr(validation,'source_hashes',lambda:{'native.py':'changed'})
    elif damage=='fake_device':proof['cases']['3']['physical_pci']=['same','same']
    elif damage=='partial_gate':proof['cases']['4']['independent_cpu_cuda_checks']['1'].pop('0')
    elif damage=='extra_paths':proof['new_independent_image_repetitions']=1
    elif damage=='bad_schema':proof['schema']='unverified'
    path=root/'verified/comparison.json';write(path,proof)
    if damage is None:assert validation.adoption_receipt(path,repo)['actual_image_replay_required']
    else:
        with pytest.raises(ValueError):validation.adoption_receipt(path,repo)
    p=plan();p['batches'][3]['setting']=dict(p['batches'][3]['setting'],gain=4)
    with pytest.raises(ValueError):dispatch(p)
