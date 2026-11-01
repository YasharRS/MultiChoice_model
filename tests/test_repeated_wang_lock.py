"""Actual converged folds and a native source, not a predicted score, lock a model."""
from pathlib import Path
import pytest
from behavioral.pilot.common import read,write
from tools.build_repeated_wang_job import locked_fit
from tools import build_wang_intrinsic_jobs as budget


def fixture(tmp_path):
    setting=dict(id='actual-gate075',evidence_case='actual',readout_gate_fraction=.75)
    case=dict(setting=setting,threshold_hz=25.,confidence='parametric',status='converged',aggregate=dict(total=.2),
        folds=[dict(grouping=kind,fold=i,status='converged',validation=dict(total=.2)) for kind in ('source','subject') for i in range(5)])
    binding={key:'fixed' for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256','bank_sha256')}
    result=tmp_path/'result.json'
    write(result,dict(status='complete',task='3class',bank_sha256='fixed',coverage=dict(binding=binding),selected={k:case[k] for k in ('setting','threshold_hz','confidence','aggregate')}))
    write(tmp_path/'refined/comparison.json',dict(binding=binding,cases=[case]))
    return result,dict(native_plan=dict(candidates=[dict(evidence_case='actual')]))


def test_confirmation_cannot_lock_incomplete_or_inconsistent_fit(tmp_path):
    path,base=fixture(tmp_path);assert locked_fit(path,'3class',base)[0]['setting']['id']=='actual-gate075'
    cv=path.parent/'refined/comparison.json';v=read(cv);v['cases'][0]['folds'][0]['status']='nonconverged';write(cv,v)
    with pytest.raises(ValueError,match='converged validation'):locked_fit(path,'3class',base)
    path,base=fixture(tmp_path);v=read(cv);v['cases'][0]['folds'][0]['validation']['total']=.1;write(cv,v)
    with pytest.raises(ValueError,match='differs from actual folds'):locked_fit(path,'3class',base)


def test_failed_before_bootstrap_still_consumes_its_full_account_budget(tmp_path,monkeypatch):
    repo=tmp_path/'repo';monkeypatch.setattr(budget,'ROOT',repo)
    job=dict(job='failed',account='yshahir',kernel_slug='yshahir/failed',wall_seconds=3600)
    write(repo/'dist/kaggle_parallel_vision/round-probe/jobs_manifest.json',dict(run_id='round-probe',jobs=[job]))
    root=tmp_path/'work/kaggle_parallel_vision/round-probe'
    write(root/'deployment.json',dict(jobs=dict(failed=dict(ref=job['kernel_slug'],version_number=1,status='ERROR'))))
    write(root/'artifact_inventory/failed.json',dict(backup_complete=True,ref=job['kernel_slug'],version_number=1,files=[]))
    used,attempts=budget.previous_costs('round','yshahir')
    assert used==3600 and attempts[0]['conservative_full_budget']


def test_failed_source_assembly_with_empty_terminal_listing_retains_full_cost(tmp_path,monkeypatch):
    from behavioral.pilot.common import sha
    repo=tmp_path/'repo';monkeypatch.setattr(budget,'ROOT',repo)
    job=dict(job='failed',account='yshahir',kernel_slug='yshahir/failed',wall_seconds=3141)
    write(repo/'dist/kaggle_parallel_vision/round-probe/jobs_manifest.json',dict(run_id='round-probe',jobs=[job]))
    root=tmp_path/'work/kaggle_parallel_vision/round-probe';root.mkdir(parents=True)
    log=root/'published.log';log.write_text("NameError: name 'zipfile' is not defined",encoding='utf-8')
    write(root/'deployment.json',dict(jobs=dict(failed=dict(ref=job['kernel_slug'],version_number=1,status='ERROR'))))
    inv=dict(backup_complete=False,ref=job['kernel_slug'],version_number=1,session_status='ERROR',
        status='no_outputs',files=[],errors=[],listing_stale=False,currently_published_files=0,
        available_files=0,downloaded_files=0,log_backup=dict(source='published_log',local_path=str(log),sha256=sha(log)))
    path=root/'artifact_inventory/failed.json';write(path,inv)
    used,attempts=budget.previous_costs('round','yshahir')
    assert used==3141 and attempts[0]['conservative_full_budget']
    assert attempts[0]['empty_terminal_publication'] and not attempts[0]['empty_bootstrap_failure']
    inv['files']=[dict(name='unbacked-checkpoint')];write(path,inv)
    with pytest.raises(ValueError,match='not completely preserved'):budget.previous_costs('round','yshahir')


@pytest.mark.parametrize('damage',[None,'log','stale','running','missing_log','unbacked_file'])
def test_only_exact_logged_empty_pre_cell_failure_can_clear_preservation_guard(tmp_path,monkeypatch,damage):
    from behavioral.pilot.common import sha
    repo=tmp_path/'repo';monkeypatch.setattr(budget,'ROOT',repo)
    job=dict(job='failed',account='yshahir',kernel_slug='yshahir/failed',wall_seconds=3600)
    write(repo/'dist/kaggle_parallel_vision/round-probe/jobs_manifest.json',dict(run_id='round-probe',jobs=[job]))
    root=tmp_path/'work/kaggle_parallel_vision/round-probe';root.mkdir(parents=True)
    log=root/'published.log';log.write_text('No kernel name found in notebook and no override provided.',encoding='utf-8')
    saved=dict(ref=job['kernel_slug'],version_number=1,status='ERROR')
    inventory=dict(backup_complete=False,ref=job['kernel_slug'],version_number=1,session_status='ERROR',
        status='no_outputs',files=[],errors=[],listing_stale=False,currently_published_files=0,
        available_files=0,downloaded_files=0,log_backup=dict(source='published_log',local_path=str(log),sha256=sha(log)))
    if damage=='log':log.write_text('changed',encoding='utf-8')
    elif damage=='stale':inventory['listing_stale']=True
    elif damage=='running':saved['status']='RUNNING'
    elif damage=='missing_log':inventory.pop('log_backup')
    elif damage=='unbacked_file':inventory['files']=[dict(name='unbacked-model')]
    write(root/'deployment.json',dict(jobs=dict(failed=saved)))
    write(root/'artifact_inventory/failed.json',inventory)
    if damage is None:
        used,attempts=budget.previous_costs('round','yshahir')
        assert used==3600 and attempts[0]['empty_bootstrap_failure']
        assert attempts[0]['publication_limitation'] and not inventory['backup_complete']
    else:
        with pytest.raises(ValueError):budget.previous_costs('round','yshahir')


def test_repeated_reference_must_exist_as_an_actual_converged_native_case(tmp_path):
    from decision.extended import ExtendedCircuit
    path,base=fixture(tmp_path)
    with pytest.raises(ValueError,match='unavailable'):locked_fit(path,'3class',base,'original')
    value=read(path);value['selected']['setting']['circuit']=ExtendedCircuit().to_dict()
    value['original']=dict(value['selected']);write(path,value)
    cv=path.parent/'refined/comparison.json';report=read(cv);report['cases'][0]['setting']=value['selected']['setting'];write(cv,report)
    assert locked_fit(path,'3class',base,'original')[0]==value['selected']
    cv=path.parent/'refined/comparison.json';value=read(cv);value['cases'][0]['status']='nonconverged';write(cv,value)
    with pytest.raises(ValueError,match='converged observation'):locked_fit(path,'3class',base,'original')


def test_a_new_readout_family_cannot_silently_become_a_threshold_gate(tmp_path):
    path,base=fixture(tmp_path);value=read(path);value['selected']['setting']['readout_rule']='dominance_gap';write(path,value)
    cv=path.parent/'refined/comparison.json';report=read(cv);report['cases'][0]['setting']=value['selected']['setting'];write(cv,report)
    with pytest.raises(ValueError,match='never substitute'):locked_fit(path,'3class',base)
