"""Create a K3 notebook only after prior same-account work ends and is preserved.

This command never submits a notebook. If the account has an active job, it
returns a waiting record without creating a deployment or reserving a budget.
"""
from pathlib import Path
import argparse,copy,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from tools.prepare_targeted_wang_stage import replace_job
from tools.build_wang_intrinsic_jobs import previous_costs


def active_account_jobs(round_id,account,root=ROOT):
    active=[]
    for path in (Path(root)/'dist/kaggle_parallel_vision').glob(round_id+'-*/jobs_manifest.json'):
        manifest=read(path);state_path=Path(root).parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        if not state_path.exists():continue
        state=read(state_path)
        for job in manifest['jobs']:
            if job['account']!=account:continue
            saved=state.get('jobs',{}).get(job['job'],{})
            if saved.get('version_number') is None:continue
            if saved.get('ref')!=job['kernel_slug']:raise ValueError('Prior account job identity differs')
            if saved.get('status') in ('RUNNING','QUEUED'):
                active.append(dict(ref=saved['ref'],version=saved['version_number'],status=saved['status']))
            elif saved.get('status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'):
                raise ValueError('Prior account job state needs exact-version reconciliation')
    return active


def activate(source,journal,part):
    source,journal=Path(source).resolve(),Path(journal).resolve();p=read(source/'preparation.json')
    old=read(p['source_jobs'])['jobs'][0];account=old['account'];round_id=old['round_id']
    pending=active_account_jobs(round_id,account)
    if pending:return dict(status='waiting_for_prior_terminal_and_budget',active=pending,notebook_created=False,notebook_submitted=False,gpu_seconds_reserved=0)
    used,attempts=previous_costs(round_id,account);budget=min(3600,int(14400-used))
    if budget<p['forecast_seconds']:raise ValueError('Current existing phase cap cannot cover the complete matched pair and saving')
    if (p['status']!='prepared_source_only_not_submitted' or p['source_code_changed'] or p['dependency_payloads_changed']
            or sha(p['new_bundle'])!=p['new_bundle_sha256'] or sha(p['native_plan'])!=p['native_plan_sha256']
            or sha(p['evidence_manifest'])!=p['evidence_manifest_sha256']):raise ValueError('Prepared source/input identity changed')
    publication=read(journal)
    if (publication.get('status')!='ready_private_v1' or publication.get('ref')!=p['new_private_input']['ref']
            or publication.get('bundle_sha256')!=p['new_bundle_sha256'] or publication.get('is_private') is not True
            or publication.get('version')!=1):raise ValueError('Exact private input is not published and verified')
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Safe stage name required')
    run_id=round_id+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if prepared.exists() or work.exists():raise FileExistsError('Inspect an existing activation; never recreate it')
    name='wang-3c-'+part;folder=prepared/name;folder.mkdir(parents=True);work.mkdir(parents=True)
    job=copy.deepcopy(old);job.pop('notebook_sha256',None)
    job.update(job=name,run_id=run_id,directory=str(folder.resolve()),kernel_slug=account+'/'+name+'-'+round_id,
        native_plan=read(p['native_plan']),bundle_path=p['new_bundle'],bundle_sha256=p['new_bundle_sha256'],bundle_input=p['new_private_input'],
        evidence_origin_manifest=p['evidence_manifest'],evidence_origin_manifest_sha256=p['evidence_manifest_sha256'],
        evidence_capsule=dict(relative_directory='evidence_inputs',manifest_sha256=p['portable_manifest_sha256']),
        expected_input_versions={p['new_private_input']['ref'].split('/')[1]:dict(owner=account,version=1)},
        requested_machine_shape='NvidiaTeslaT4',wall_seconds=budget,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        controlled_coupling=True,controlled_coupling_design='causal_train_v1',recurrent_fitting=False,new_unique_intrinsic_parameter_points=0,
        family='Reference anchor versus TRAIN-only balanced temporal memory; original full Wang fixed',
        new_round_reason='New TRAIN-locked balanced memory, with same-run reference for verified historical path reuse; same account phase cap retained',
        historical_reuse_gate=p['historical_reuse_gate'],historical_anchor=dict(jobs=p['source_jobs'],proof=p['source_native_proof'],ref=p['source_notebook_ref'],version=1),
        no_automatic_retry=True,no_automatic_next_stage=True,snn_training=False,human_data_uploaded=False)
    notebook=nbformat.read(Path(old['directory'])/'wang_robust.ipynb',as_version=4);codes=[c for c in notebook.cells if c.cell_type=='code']
    codes[0].source=replace_job(codes[0].source,job)
    for cell in codes:cell.outputs=[];cell.execution_count=None
    notebook.cells[0].source='# K3 balanced causal memory / full original Wang\nSame-run global reference anchor and one newly TRAIN-locked balanced regional-temporal memory. Gain8, contrast1,1000ms fixed.20 full2000-neuron circuits per batch. No SNN training, no human data upload. Historical competitor paths may only be reused after exact anchor input/spike verification; they are not new repetitions.'
    path=folder/'wang_robust.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    metadata=read(Path(old['directory'])/'kernel-metadata.json');metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],machine_shape='NvidiaTeslaT4',dataset_sources=[job['bundle_input']['ref']])
    write(folder/'kernel-metadata.json',metadata);write(folder/'job-spec.json',job)
    with zipfile.ZipFile(p['new_bundle']) as archive:source_manifest=json.loads(archive.read('source_manifest.json'))
    manifest=read(p['source_jobs']);manifest.update(run_id=run_id,jobs=[job],source_manifests={'3':source_manifest});write(prepared/'jobs_manifest.json',manifest)
    write(work/'source_uploads'/(name+'.json'),dict(publication,reused_from=str(journal),new_upload=False))
    result=dict(status='activated_not_submitted',jobs=str(prepared/'jobs_manifest.json'),state=str(work/'deployment.json'),used_phase_seconds=used,
        wall_cap_seconds=budget,phase_cap_seconds=14400,forecast_seconds=p['forecast_seconds'],source_preparation_sha256=sha(source/'preparation.json'),
        submission_performed=False,new_snn_training=False,goal_complete=False)
    write(work/'activation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','journal'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--part',required=True);a=p.parse_args();print(json.dumps(activate(a.source,a.journal,a.part)))
