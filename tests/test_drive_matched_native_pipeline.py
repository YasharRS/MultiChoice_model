"""Stage adaptation must preserve physics, source proofs and isolated owners."""
import ast
from copy import deepcopy
import json
import hashlib
import zipfile
from pathlib import Path
import pytest
from behavioral.pilot.common import sha
from tools.drive_matched_native_inventory import selected_cases,ADDITIONS,source_patch_job
from tools import build_drive_matched_native_jobs as builder

ROOT=Path(__file__).resolve().parents[1]


def test_selected_families_use_only_original_numeric_qualifications(tmp_path):
    records=[]
    for task in ('3class','4class'):
        for family in ('full','drive_time'):
            for group in ('source','subject'):
                for fold in range(5):
                    records.append(dict(task=task,family=family,context=f'{group}_{fold}',
                                        native_probe_eligible=not(task=='3class' and group=='subject' and fold==3)))
    path=tmp_path/'TRAIN_review.json'
    path.write_text(json.dumps(dict(status='verified',all80_last_iterates_checked=True,records=records)))
    reg=dict(connector_TRAIN_review=dict(path=str(path),sha256=sha(path)),
             objective_family_by_task={'3class':'drive_time','4class':'full'},expected_contexts={'3class':9,'4class':10})
    result=selected_cases(reg)
    assert len(result['3class'])==9 and len(result['4class'])==10
    assert all(n.endswith('__drive_time') for n in result['3class'])
    assert 'subject_3__drive_time' not in result['3class']
    bad=deepcopy(reg);bad['expected_contexts']['3class']=10
    with pytest.raises(ValueError,match='coverage'):
        selected_cases(bad)
    path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError,match='changed'):
        selected_cases(reg)


def functions(path):
    return {f.name:ast.dump(f,include_attributes=False) for f in ast.parse(path.read_text()).body if isinstance(f,ast.FunctionDef)}


def test_every_original_neural_validator_function_is_retained():
    old=functions(ROOT/'behavioral/research/drive_time_native_validation.py')
    new=functions(ROOT/'behavioral/research/drive_matched_native_validation.py')
    assert old==new


def test_collector_retains_every_numeric_spike_input_clock_and_readout_check():
    old=(ROOT/'tools/collect_drive_time_native.py').read_text()
    new=(ROOT/'tools/collect_drive_matched_native.py').read_text()
    for a,b in [('behavioral.research.drive_matched_native_validation','behavioral.research.drive_time_native_validation'),
                ('behavioral/research/drive_matched_native_gpu.py','behavioral/research/drive_time_native_gpu.py'),
                ('behavioral/research/drive_matched_native_plan.py','behavioral/research/drive_time_native_plan.py'),
                ('drive_matched_TRAIN_pilot_coverage','drive_time_TRAIN_pilot_coverage')]:
        new=new.replace(a,b)
    def body(text):
        return ast.dump(next(f for f in ast.parse(text).body if isinstance(f,ast.FunctionDef) and f.name=='verify'),include_attributes=False)
    assert body(old)==body(new)


def test_source_additions_do_not_replace_neuronal_equations_or_frozen_reader():
    assert len(ADDITIONS)==len(set(ADDITIONS))
    assert 'behavioral/research/drive_matched_native_plan.py' in ADDITIONS
    assert 'behavioral/research/drive_matched_native_gpu.py' in ADDITIONS
    assert not any(n.startswith(('decision/','validation_evidence/')) for n in ADDITIONS)
    assert 'bridge/frozen_case_capsule.py' not in ADDITIONS


def test_account_owned_base_and_profile_never_fall_back_to_another_account(tmp_path,monkeypatch):
    monkeypatch.setattr(builder,'ROOT',tmp_path)
    path=tmp_path/'dist/kaggle_parallel_vision'/builder.COMPLETED_RUN/'jobs_manifest.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(jobs=[dict(account='barekati77',profile='barekati77',tasks=['4class'],
                    bundle_input=dict(ref='barekati77/owned-base',sha256='frozen'))])))
    spec=dict(account='barekati77',profile='barekati77',task='4class')
    assert builder.previous_same_account(spec)['bundle_input']['ref']=='barekati77/owned-base'
    spec['profile']='default'
    with pytest.raises(ValueError,match='profile'):
        builder.previous_same_account(spec)


def test_monitor_does_not_submit_cancel_or_fit_and_binds_reused_proof_code():
    text=(ROOT/'tools/monitor_drive_matched_native.py').read_text()
    assert "'--action','status'" in text
    assert "'--action','submit'" not in text and "'--action','cancel'" not in text
    assert 'fit_human' not in text
    assert "'tools/drive_time_native_inventory.py'" in text
    assert "'behavioral/research/drive_matched_native_plan.py'" in text


def test_patch_validation_does_not_fake_or_mutate_the_full_notebook_source(tmp_path):
    from tools.upload_private_wang_bundles import validate
    data=b'opaque frozen head fixture'
    manifest=dict(schema='qualified_private_code_head_patch_v1',package_role='qualified_code_and_human_heads_overlay_v1',
                  contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
                  files={'head.npy':hashlib.sha256(data).hexdigest()})
    path=tmp_path/'patch.bin'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('head.npy',data);z.writestr('source_manifest.json',json.dumps(manifest))
    patch=dict(ref='owner/private-patch',is_private=True,version=1,sha256=sha(path),file_name='wang_patch.bin')
    job=dict(job='notebook',account='owner',profile='isolated-owner',private_patch_input=patch,private_patch_path=str(path),
             bundle_input=dict(ref='other/already-accessible-base',sha256='base'),bundle_path='final.zip',bundle_sha256='final')
    before=deepcopy(job);descriptor=source_patch_job(job)
    assert validate(descriptor)[0]==path
    assert job==before and descriptor['artifact_role']=='private_code_and_frozen_human_head_patch'
    assert descriptor['bundle_sha256']==patch['sha256'] and job['bundle_sha256']=='final'
    bad=deepcopy(job);bad['private_patch_input']['ref']='different-owner/patch'
    with pytest.raises(ValueError,match='own-account'):
        source_patch_job(bad)
