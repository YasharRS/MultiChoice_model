import hashlib,io,json,zipfile
import nbformat
import pytest
from behavioral.pilot.common import write,sha
from tools.build_staged_intrinsic_jobs import parent_overlay,timing_forecast,assembly_header,isolated_assembly_check,resource_assignment,time_authorization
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


def test_resource_transfer_requires_retained_costs_and_existing_private_readers(tmp_path):
    design=tmp_path/'design.json';write(design,{'frozen':True})
    readers=tmp_path/'access.json';roles={'3class':dict(account='yshahir',profile='yshahir'),
                                       '4class':dict(account='ibrainbytes',profile='ibrainbytes')}
    write(readers,{'checks':[dict(task=t,**r,reader_access=True,is_private=True,version=1,
                                private_input='yshahir/wang-source-'+t[0]+'c-exact') for t,r in roles.items()]})
    costs=tmp_path/'costs.json';write(costs,{'accounts':{r['account']:dict(used_seconds=12000) for r in roles.values()}})
    plan=tmp_path/'resources.json';value=dict(schema='staged_intrinsic_resource_assignment_v1',
        status='prepared_not_submitted',automatic_retry=False,model_or_data_changes=False,design_sha256=sha(design),
        roles=roles,reader_access=dict(path=str(readers),sha256=sha(readers)),retained_costs=dict(path=str(costs),sha256=sha(costs)))
    write(plan,value);assert resource_assignment(plan,design)['roles']==roles
    value['roles']['4class']['account']='thisisyrs';write(plan,value)
    with pytest.raises(ValueError,match='Account/profile'):resource_assignment(plan,design)


def test_platform_only_deadline_requires_explicit_user_permission_and_retained_costs(tmp_path):
    design=tmp_path/'design.json';write(design,{'frozen':True});p=tmp_path/'permission.json'
    value=dict(schema='user_execution_time_authorization_v1',status='explicitly_authorized',
        design_sha256=sha(design),software_gpu_account_cap_seconds=None,software_notebook_cap_seconds=None,
        platform_notebook_limit_seconds=43200,one_time_corrected_resubmission_authorized=True,all_prior_costs_retained=True)
    write(p,value);assert time_authorization(p,design)['platform_notebook_limit_seconds']==43200
    value['one_time_corrected_resubmission_authorized']=False;write(p,value)
    with pytest.raises(ValueError):time_authorization(p,design)
