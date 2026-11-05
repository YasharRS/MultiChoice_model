"""Future-only adapters preserve the executed byte transport/child guards."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import pytest
from tools import upload_incumbent_repeat_sources as upload
from tools import monitor_incumbent_repeat as monitor

ROOT=Path(__file__).resolve().parents[1]


def tree(name):return ast.parse((ROOT/name).read_text())
def function(value,name):return next(n for n in ast.walk(value) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
def dump(value):return ast.dump(value,include_attributes=False)


def test_small_archive_adapter_only_changes_registered_cap_and_docstring():
    old=(ROOT/'tools/backup_vision_outputs_zip.py').read_bytes()
    expected=old.replace(b'MAX_ARCHIVE=1024**3',b'MAX_ARCHIVE=128*1024**2').replace(
        b'Opt-in exact-terminal-version bulk transport for the original inventory.',
        b'Opt-in 128MiB-capped exact-terminal-version bulk transport for the original inventory.',1)
    assert (ROOT/'tools/backup_vision_outputs_zip_128m.py').read_bytes()==expected
    # Streaming limits, exact-v1 requests, fallback, SHA and inventory lock code
    # are all untouched; the new 128MiB constant binds the default at definition.
    before=tree('tools/backup_vision_outputs_zip.py');after=tree('tools/backup_vision_outputs_zip_128m.py')
    for node in before.body:
        if isinstance(node,ast.FunctionDef):assert dump(node)==dump(function(after,node.name))


def jobs():
    return [dict(incumbent_repeat_v34=True,tasks=['4class'],snn_training=False,human_data_uploaded=False,
        connector_weights_changed=False,coupling_fitting=False,recurrent_fitting=False,
        incumbent_repeat_design=dict(repeat=r),account=a,profile=p) for r,a,p in
        [(1,'yasharrshahir','personal'),(2,'yshahir','yshahir')]]


def test_only_two_original_accounts_profiles_and_missing_repeats_upload():
    upload.validate_repeat_owners(jobs())
    for key,value in [('profile','default'),('account','other'),('human_data_uploaded',True),('coupling_fitting',True)]:
        altered=jobs();altered[0][key]=value
        with pytest.raises(ValueError):upload.validate_repeat_owners(altered)
    altered=jobs();altered[0]['incumbent_repeat_design']['repeat']=0
    with pytest.raises(ValueError):upload.validate_repeat_owners(altered)
    altered=jobs();altered[0]['incumbent_repeat_design']['repeat']=True
    with pytest.raises(ValueError):upload.validate_repeat_owners(altered)
    with pytest.raises(ValueError):upload.validate_repeat_owners(jobs()+jobs())


def test_critical_private_upload_and_finite_child_operations_are_retained():
    before=tree('tools/upload_nmda_charge_image_sources_api01.py')
    after=tree('tools/upload_incumbent_repeat_sources.py')
    assert dump(function(before,'one'))==dump(function(after,'one'))
    # Fresh GET/create ambiguity/publish rules remain the exact imported helper.
    imports=[n for n in after.body if isinstance(n,ast.ImportFrom) and n.module=='tools.upload_private_wang_bundles']
    assert len(imports)==1 and {n.name for n in imports[0].names}=={'upload','validate'}
    old=tree('tools/monitor_incumbent_precision.py');new=tree('tools/monitor_incumbent_repeat.py')
    for name in ('read','bind','bound','readiness','guard','save','invoke'):
        assert dump(function(old,name))==dump(function(new,name))
    source=(ROOT/'tools/monitor_incumbent_repeat.py').read_text()
    assert "'tools/backup_vision_outputs_zip_128m.py'" in source
    assert "'tools/collect_incumbent_repeat.py'" in source
    assert "len(bank.get('jobs', [])) != 2" in source
    assert "'incumbent_repeat_native_controller.json'" in source


def test_both_two_job_terminal_inventories_required(tmp_path):
    folder=tmp_path/'artifact_inventory';folder.mkdir()
    items=[dict(job='r1',kernel_slug='yasharrshahir/r1'),dict(job='r2',kernel_slug='yshahir/r2')]
    state=dict(jobs={j['job']:dict(ref=j['kernel_slug'],version_number=1,status='COMPLETE') for j in items})
    for job in items:
        inv=dict(schema='vision_artifact_inventory_v1',ref=job['kernel_slug'],version_number=1,
            session_status='COMPLETE',backup_complete=True,listing_stale=False,files=[{'name':'report.json'}],
            input_weights=dict(backup_complete=True))
        (folder/(job['job']+'.json')).write_text(json.dumps(inv))
    assert all(monitor.readiness(items,state,tmp_path)[1].values())
    (folder/'r2.json').unlink()
    assert monitor.readiness(items,state,tmp_path)[1]=={'r1':True,'r2':False}
    state['jobs']['r2']['status']='RUNNING'
    assert not monitor.readiness(items,state,tmp_path)[1]['r2']
