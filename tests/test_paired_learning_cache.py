"""Four frozen identities, preserved pixels, full-route parity and GPU gates."""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
import torch
from vision import paired_learning_cache as cache
from vision.model import VisionModel
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.frozen_cases import SharedFrozenExtractor
from tools import build_paired_learning_cache as builder
from tools import collect_paired_learning_cache as collector


def test_pixel_recipe_sharding_and_row_alignment_are_unchanged_from_validated_parent():
    root=Path(__file__).resolve().parents[1]/'vision'
    def functions(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
    old=functions(root/'frozen_case_cache.py');new=functions(root/'paired_learning_cache.py')
    for name in ('fingerprint','source_shard','bind_input','tasks_rows','training_input'):assert old[name]==new[name]


def test_two_workers_cover_every_variant_without_repeating_or_losing_sources():
    from types import SimpleNamespace
    train=[dict(source_id=f'{c}/{i}',label=c) for c in range(3) for i in range(374)]
    test={name:[SimpleNamespace(source_id=f'{c}/test{i}',label=c,noise_level=level)
          for c in range(3) for i in range(36) for level in levels]
          for name,levels in [('test_clean',[0.]),('test_noisy',[.68,.74,.8,.86,.92])]}
    rows=cache.tasks_rows(train,test);parts=[[r for r in rows if cache.source_shard(r['source_id'],2)==s] for s in range(2)]
    identity=lambda rs:{(r['split'],r['row_index']) for r in rs}
    assert len(rows)==7380 and identity(parts[0]).isdisjoint(identity(parts[1]))
    assert identity(parts[0])|identity(parts[1])==identity(rows)
    assert {r['source_id'] for r in parts[0]}.isdisjoint({r['source_id'] for r in parts[1]})


def test_four_models_share_only_the_frozen_prefix_and_match_complete_inference():
    torch.set_num_threads(1)
    original=VisionModel().eval();original.conv1_t=original.conv2_t=5.;original.conv3_t=10.
    with torch.no_grad():original.conv3.weight[0].fill_(.0001)
    physical=IncomingMassVisionModel().eval();physical.load_state_dict(original.state_dict(),strict=True)
    physical.conv1_t=physical.conv2_t=5.;physical.conv3_t=10.;threshold=physical.configure_channel_thresholds(fraction=.5)
    sg=copy.deepcopy(physical);stdp=copy.deepcopy(physical)
    with torch.no_grad():sg.conv3.weight.mul_(.8);stdp.conv3.weight.mul_(.6)
    models=dict(original=original,physical_initial=physical,sg=sg,class_stdp=stdp);extractor=SharedFrozenExtractor(models)
    for signal in ('blank','driven'):
        x=torch.zeros((30,2,262,262),dtype=torch.uint8)
        if signal=='driven':x[:,0,100:140,100:140]=1
        result=extractor(x,verify_full_paths=True)
        assert set(result)==set(models)
        for v in result.values():
            assert v['global_sum'].shape==(30,400) and v['regional_sum'].shape==(30,400,3,3)
            np.testing.assert_array_equal(v['regional_sum'].sum(axis=(-2,-1)),v['global_sum'])
            if signal=='blank':assert not v['global_sum'].any()
    assert extractor.verify_weights_unchanged()
    assert all(m.channel_threshold_metadata()==threshold for m in (physical,sg,stdp))


def job():return dict(operation='extract',snn_training=False,human_data_uploaded=False,tasks=['3class'],
    cases=builder.CASES,family='paired_learning_cache',preprocessing='gray_background',required_GPU_workers=2,expected_rows=7380,wall_seconds=3600)


def test_no_CPU_or_single_GPU_fallback_is_accepted(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='No CUDA'):cache.run(job(),tmp_path/'none',0)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    with pytest.raises(RuntimeError,match='Two real GPUs'):cache.run(job(),tmp_path/'one',0)
    assert not (tmp_path/'one/manifest.json').exists()


@pytest.mark.parametrize('field,value',[('snn_training',True),('human_data_uploaded',True),('tasks',['4class']),
    ('cases',['original','physical_initial','trained']),('required_GPU_workers',1),('expected_rows',1)])
def test_wrong_training_human_or_cache_scope_stops_before_inference(tmp_path,monkeypatch,field,value):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);j=job();j[field]=value
    with pytest.raises(ValueError):cache.run(j,tmp_path/'out',0)


def test_new_extraction_wrapper_reserves_time_for_atomic_saves_and_never_trains():
    code=builder.execution();ast.parse(code)
    assert 'from vision.paired_learning_cache import run' in code
    assert "JOB['wall_seconds']-30" in code and "JOB['wall_seconds']-295" not in code
    assert 'feature_result=result' in code and 'VISION_CACHE ' in code
    assert 'vision.paired_sg_stdp_training import run' not in code


def test_all_parent_vision_files_stay_byte_identical(tmp_path,monkeypatch):
    root=tmp_path/'repo';(root/'vision').mkdir(parents=True);old=b'original encoder and model'
    (root/'vision/model.py').write_bytes(old);(root/'vision/paired_learning_cache.py').write_text('new driver only')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        z.writestr('vision/model.py',old);z.writestr('source_manifest.json',json.dumps({'files':{'vision/model.py':hashlib.sha256(old).hexdigest()}}))
    parent=tmp_path/'parent.zip';parent.write_bytes(buf.getvalue());j=dict(bundle_path=str(parent),bundle_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    monkeypatch.setattr(builder,'ROOT',root);raw,manifest=builder.source_bundle(j)
    assert set(manifest['files'])=={'vision/model.py','vision/paired_learning_cache.py'}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:assert z.read('vision/model.py')==old
    (root/'vision/model.py').write_bytes(b'changed encoder')
    with pytest.raises(ValueError):builder.source_bundle(j)


def test_four_cached_cases_are_distinct_and_all_obey_first_event_spatial_bounds():
    a={c+'__global_sum':np.zeros((2,30,400),np.uint16) for c in collector.CASES}
    a.update({c+'__regional_sum':np.zeros((2,30,400,3,3),np.uint8) for c in collector.CASES})
    a['sg__regional_sum'][0,4,2,1,1]=1;a['sg__global_sum'][0,4,2]=1
    activity=collector.validate_events(a,2)
    assert activity['sg']==[1,0] and activity['class_stdp']==[0,0]
    a['class_stdp__global_sum'][0,0,0]=1
    with pytest.raises(ValueError):collector.validate_events(a,2)


@pytest.mark.parametrize('fault',['wrong_ref','bool_version','one_device','zero_util','negative_util'])
def test_assignment_alone_does_not_prove_measured_two_GPU_work(fault):
    sample=dict(ref='owner/cache',version_number=1,source='notebook_nvidia_smi',measured_at='2026-11-01T00:00:00Z',
        gpus=[dict(index=0,utilization_percent=50),dict(index=1,utilization_percent=40)])
    result=collector.check_two_GPU_samples([sample],'owner/cache')
    assert result['samples_with_both_GPUs_active']==1 and not result['live_utilization']
    if fault=='wrong_ref':sample['ref']='owner/other'
    elif fault=='bool_version':sample['version_number']=True
    elif fault=='one_device':sample['gpus'].pop()
    elif fault=='zero_util':sample['gpus'][1]['utilization_percent']=0
    else:sample['gpus'][1]['utilization_percent']=-1
    with pytest.raises(ValueError):collector.check_two_GPU_samples([sample],'owner/cache')


def test_dashboard_names_extraction_and_never_promotes_complete_to_validation(tmp_path):
    from datetime import datetime,timezone
    from tools.watch_research import enrich
    from tools.research_dashboard import progress,phase
    spec=dict(job(),stage='research_paired_learning_cache',kernel_slug='owner/new',job='cache')
    entry=dict(job=spec,state_path=tmp_path/'deployment.json')
    row=enrich(dict(status='RUNNING',version=1,lines=['VISION_CACHE {"phase":"frozen_case_extraction","done":40,"total":7380,"workers":2}']),entry,datetime.now(timezone.utc))
    row['job_spec']=spec
    assert 'four frozen' in row['role'] and 'no training or Wang' in row['role']
    assert progress(row)['done']==40 and progress(row)['unit']=='image rows'
    row['status']='COMPLETE'
    assert 'verify all four' in phase(row) and progress(row)['source']=='four_case_cache_worker_log'
    row['version']=2;assert progress(row) is None
