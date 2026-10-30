"""A second physical GPU cannot be credited through metadata or fake timing."""
from copy import deepcopy
import io,zipfile,json
from pathlib import Path
import numpy as np
import pytest
from behavioral.research.dual_gpu import native_equal,validate_native_geometry
from tools.collect_dual_wang_probe import measured_timing


def native(k=3):
    counts=np.zeros((20,k,30000),dtype=np.uint16);counts[:,0,10]=1;counts[0,0,10]=2
    result=dict(pool_counts=counts,time_ms=np.arange(30000)*.1)
    for prefix,indices in (('raster',[0,1]),('raster_i',[0])):
        result.update({prefix+'_indices':np.array(indices),prefix+'_times_ms':np.ones(len(indices)),
            prefix+'_trial_ids':np.zeros(len(indices),int),prefix+'_pool_ids':np.full(len(indices),0 if prefix=='raster' else -1)})
    return result


def test_exact_native_replay_tolerates_only_within_bin_raster_order():
    left=native();right=deepcopy(left)
    for name in ('indices','times_ms','trial_ids','pool_ids'):right['raster_'+name]=right['raster_'+name][::-1]
    assert native_equal(left,right)['passed']
    right['pool_counts'][1,0,10]+=1
    assert not native_equal(left,right)['passed']


@pytest.mark.parametrize('damage',['missing_replica','negative','overflow','wrong_clock','broadcast_clock'])
def test_native_probe_cannot_accept_partial_fake_or_wrong_clock_counts(damage):
    raw=native();validate_native_geometry(raw,3)
    if damage=='missing_replica':raw['pool_counts'][19]=0
    elif damage=='negative':raw['pool_counts']=raw['pool_counts'].astype(np.int16);raw['pool_counts'][0,0,0]=-1
    elif damage=='overflow':raw['pool_counts'][0,0,0]=241
    elif damage=='wrong_clock':raw['time_ms'][1]+=.1
    else:raw['time_ms']=raw['time_ms'][None]
    with pytest.raises(ValueError,match='native coverage'):validate_native_geometry(raw,3)


def workers():
    def timing(start,end):return dict(start=start,end=end,native_seconds=end-start)
    return [dict(physical_pci='0000:00:01.0',timings=dict(sequential=timing(0,2),parallel=timing(6,8))),
        dict(physical_pci='0000:00:02.0',timings=dict(sequential=timing(2,5),parallel=timing(6.5,9.5)))]


def test_measured_speedup_uses_the_overlap_span_of_two_actual_devices():
    result=measured_timing(workers())
    assert result['sequential_native_seconds']==5 and result['parallel_native_seconds']==3.5
    assert result['measured_native_only_speedup']==pytest.approx(5/3.5)
    assert result['compilation_excluded_from_speedup']


@pytest.mark.parametrize('damage',['same_device','overlapping_baseline','no_concurrency','nonfinite','fake_duration'])
def test_assignment_or_running_status_cannot_replace_real_concurrent_measurements(damage):
    data=workers()
    if damage=='same_device':data[1]['physical_pci']=data[0]['physical_pci']
    elif damage=='overlapping_baseline':data[1]['timings']['sequential']=dict(start=1,end=5,native_seconds=4)
    elif damage=='no_concurrency':data[1]['timings']['parallel']=dict(start=9,end=12,native_seconds=3)
    elif damage=='nonfinite':data[0]['timings']['parallel']['end']=float('nan')
    else:data[0]['timings']['parallel']['native_seconds']=.1
    with pytest.raises(ValueError):measured_timing(data)


def test_probe_notebook_uses_the_selected_isolated_profile_and_has_a_real_kernel(tmp_path,monkeypatch):
    from tools import build_dual_wang_probe as builder
    from behavioral.pilot.common import write,read
    real_root=builder.ROOT;root=tmp_path/'repo';gate=tmp_path/'cpu-gate'
    for name in ('behavioral/research/__init__.py','behavioral/research/dual_gpu.py'):
        dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((real_root/name).read_bytes())
    write(gate/'report.json',dict(passed=True,source_hashes=builder.source_hashes(),cases={'3':dict(files={}), '4':dict(files={})}))
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w') as z:z.writestr('source_manifest.json',json.dumps(dict(files={})))
    monkeypatch.setattr(builder,'ROOT',root)
    monkeypatch.setattr(builder,'source_bundle',lambda k:(memory.getvalue(),dict(files={})))
    seen=[]
    def costs(round_id,account):seen.append(account);return 12150.,[]
    monkeypatch.setattr(builder,'previous_costs',costs)
    monkeypatch.setattr(builder,'isolated_import_check',lambda *a,**k:None)
    result=builder.build('fixture',gate,'yasharrshahir','personal')
    manifest=read(result['jobs']);job=manifest['jobs'][0];folder=Path(job['directory'])
    notebook=read(folder/'probe.ipynb');metadata=read(folder/'kernel-metadata.json')
    assert notebook['metadata']['kernelspec']['name']=='python3'
    assert job['account']=='yasharrshahir' and job['profile']=='personal' and seen==['yasharrshahir']
    assert job['wall_seconds']==2250 and job['prior_gpu_wall_seconds']==12150
    assert job['bundle_input']['ref'].startswith('yasharrshahir/') and metadata['is_private']
    assert job['tasks']==['3class','4class'] and not job['human_data_uploaded'] and not job['recurrent_fitting']
    with pytest.raises(ValueError,match='isolated account'):builder.build('bad',gate,'yasharrshahir','yshahir')


def arrays(order=(0,1,2)):
    value=dict(pool_counts=np.arange(12).reshape(2,2,3),time_ms=np.arange(3)*.1)
    for prefix in ('raster','raster_i'):
        for key,data in dict(indices=[0,1,2],times_ms=[.1,.1,.2],trial_ids=[0,0,0],pool_ids=[0,0,1]).items():value[prefix+'_'+key]=np.array(data)[list(order)]
    return value


def test_native_replay_ignores_only_spike_order_within_a_time_bin():
    left=arrays();right=arrays((1,0,2));assert native_equal(left,right)['passed']
    right['raster_times_ms'][0]+=.1;assert not native_equal(left,right)['passed']
    right=arrays();right['pool_counts'][0,0,0]+=1;assert not native_equal(left,right)['passed']


def test_physical_clock_accepts_unit_conversion_roundoff_but_not_a_time_step_error():
    raw=dict(pool_counts=np.ones((20,3,30000),dtype=np.uint8),time_ms=np.arange(30000)*.0001*1000)
    validate_native_geometry(raw,3)
    raw['time_ms'][100]+=.01
    with pytest.raises(ValueError,match='physical clock'):validate_native_geometry(raw,3)
