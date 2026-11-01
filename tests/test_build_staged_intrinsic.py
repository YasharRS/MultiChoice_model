import hashlib,io,json,zipfile
import nbformat
import pytest
from behavioral.pilot.common import write,sha
from tools.build_staged_intrinsic_jobs import parent_overlay,timing_forecast,assembly_header,isolated_assembly_check
from tools.wang_source_overlay import assemble


def test_parent_overlay_is_a_literal_bound_to_the_actual_notebook(tmp_path):
    overlay={'source_manifest':{'files':{}},'replacements_base64':{}}
    path=tmp_path/'locked_full_pilot.ipynb'
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('OVERLAY='+repr(overlay))]),path)
    job=dict(directory=str(tmp_path),notebook_sha256=sha(path),bundle_assembly={
        'overlay_sha256':hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest()})
    assert parent_overlay(job)==overlay
    job['notebook_sha256']='changed'
    with pytest.raises(ValueError):parent_overlay(job)


def test_forecast_uses_verified_actual_timing_and_retains_prior_costs(tmp_path):
    result=tmp_path/'result.json';write(result,{'batches':[{'wall_seconds':30.},{'wall_seconds':31.}]})
    inventory=tmp_path/'artifact_inventory/job.json';write(inventory,{'files':[{
        'name':'human_outputs/result.json','local_path':str(result),'sha256':sha(result)}]})
    entry={'inventory_sha256':sha(inventory)}
    budget,forecast,proof=timing_forecast(tmp_path,{'job':'job'},entry,60,14693.)
    assert budget==3247 and forecast==3240
    assert proof['conservative_batch_seconds']==39 and proof['extra_account_wrapper_reserve_seconds']==60
    write(result,{'batches':[{'wall_seconds':1.}]})
    with pytest.raises(ValueError):timing_forecast(tmp_path,{'job':'job'},entry,60,14693.)


def test_actual_notebook_header_assembles_in_a_fresh_interpreter(tmp_path):
    data=b'protected input';manifest={'files':{'evidence_inputs/frozen.bin':hashlib.sha256(data).hexdigest()}}
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        z.writestr('evidence_inputs/frozen.bin',data)
        z.writestr('source_manifest.json',json.dumps(manifest))
    base=tmp_path/'base.zip';base.write_bytes(stream.getvalue())
    overlay={'replacements_base64':{},'source_manifest':manifest}
    expected=assemble(base.read_bytes(),sha(base),overlay)
    job={'bundle_assembly':{'base_sha256':sha(base)},'bundle_sha256':hashlib.sha256(expected).hexdigest()}
    report=isolated_assembly_check(assembly_header(job,overlay),base,tmp_path)
    assert report['status']=='passed'
    assert job['bundle_sha256'] in (tmp_path/'bootstrap_check.log').read_text()
