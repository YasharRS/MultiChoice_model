"""Separate kernel R10 adapter; original builder SHA256 79d69d00de33f29f1caa6c21a9179fb692e9f671abeaf16fb92851ed5f44fab5.
Shares a verified private base; all related learning-round costs remain charged.
"""
"""Prepare an exact-policy R10 subset shard on a qualified isolated account.

No upload or notebook submission. Reuse the account's unchanged private base
capsule and assemble a small explicit source overlay before GPU initialization.
The SNN/evidence and all Wang equation bytes remain unchanged.
"""
from pathlib import Path
import argparse
import ast
import base64
import copy
import hashlib
import inspect
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.locked_readout import validate_policy
from behavioral.research.repeated_subset_plan import make_subset_plan
from behavioral.research.repeated_scope import reconstruct_repeated_plan
from bridge.kernel_capsule import KernelEvidenceCapsule as EvidenceCapsule
from tools.build_kernel_wang_jobs import scoped_costs
from tools.prepare_causal_coupling import offline_execute
from tools.build_human_pilot import notebook_code,isolated_import_check
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble


def qualified_account(account,phase,native_proof=None):
    from tools.kaggle_parallel_vision import registered_profiles
    profiles=registered_profiles()
    if native_proof is not None:
        from tools.wang_account_qualification import native_qualification
        profile='personal' if account=='yasharrshahir' else account
        if profile not in profiles:raise ValueError('Registered isolated account required')
        qualification_phase=read(native_proof)['run_id'].split('-',1)[0]
        evidence=native_qualification(ROOT,account,qualification_phase,native_proof)
        return dict(evidence,qualification_phase=qualification_phase,current_phase=phase,
                    requires_fresh_worker_CUDA_gate=True)
    if account not in profiles or profiles[account].get('credential_store')!='os_keychain' or profiles[account].get('role')!='compute':
        raise ValueError('Explicitly authorized isolated compute account required')
    path=ROOT/'dist/kaggle_parallel_vision'/(phase+'-account-gpu-probes')/'jobs_manifest.json'
    manifest=read(path);state_root=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id'];state=read(state_root/'deployment.json')
    jobs=[j for j in manifest['jobs'] if j['account']==account]
    if len(jobs)!=1:raise ValueError('A unique exact-version CUDA qualification is required')
    job=jobs[0];saved=state['jobs'][job['job']]
    if saved.get('status')!='COMPLETE' or saved.get('version_number')!=1:raise ValueError('Actual CUDA qualification has not finished')
    from tools.collect_kaggle_wang_results import Inventory
    inv=Inventory(state_root/'artifact_inventory'/(job['job']+'.json'),job,saved,state_root)
    report=inv.json('gpu_access_report.json')
    if not inv.value['backup_complete'] or report['status']!='passed' or not report['devices'] or not all(d['float64_passed'] for d in report['devices']):
        raise ValueError('Actual nvcc/float64 CUDA qualification failed or is unpreserved')
    return dict(report_sha256=sha(inv.get('gpu_access_report.json')),ref=job['kernel_slug'],version=1)


def build(lock_path,model,account,shard_index,shard_count,part,isolation,native_qualification=None):
    lock_path,isolation=Path(lock_path).resolve(),Path(isolation).resolve();lock=read(lock_path)
    verification=read(lock_path.parent/'lock_verification.json')
    if lock['status']!='locked_for_independent_native_sampling' or verification['status']!='verified_without_refitting' or verification['deployment_lock_sha256']!=sha(lock_path):
        raise ValueError('Reviewed, independently reconstructed deployment lock required')
    if model not in ('reference','selected','alternative'):raise ValueError('Explicit reference, selected or nominated alternative physical model required')
    if model=='alternative' and (not lock.get('nominated_alternative') or lock.get('alternative_is_primary_selected') is not False):
        raise ValueError('An unpromoted TRAIN-only alternative nomination is required')
    parent_path=Path(lock['source_jobs']);parent=read(parent_path)
    if sha(parent_path)!=lock['source_jobs_sha256']:raise ValueError('Actual source experiment changed')
    old=next(j for j in parent['jobs'] if j['tasks']==[lock['task']]);phase=old['round_id']
    qualification=qualified_account(account,phase,native_qualification);used,attempts=scoped_costs(account)
    budget=min(3600,int(14400-used));task=lock['task'];k=int(task[0])
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Safe immutable stage name required')
    component=lock['calibrations'][model];view=component['view'];candidate=view['setting']
    policy={key:view[key] for key in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')};validate_policy(policy)
    origin=Path(old['evidence_origin_manifest'])
    if sha(origin)!=old['evidence_origin_manifest_sha256']:raise ValueError('Frozen visual evidence changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),task,old['expected_checkpoint_sha256'][task])
    plan=make_subset_plan(capsule,task,candidate,lock['source_ids'],repeats=10,shard_index=shard_index,shard_count=shard_count,
        neural_seed=20261101,pairing='packed_subset_v1')
    forecast=450+40*len(plan['batches'])+300
    if forecast>budget:raise ValueError('Complete shard forecast exceeds the retained account/notebook budget')
    name=f'wang-r10-{k}c-{model}-s{shard_index}';run_id=phase+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id
    if target.exists() or isolation.exists():raise FileExistsError('Never replace an existing preparation')
    base=Path(old['bundle_path']).read_bytes()
    if hashlib.sha256(base).hexdigest()!=old['bundle_sha256']:raise ValueError('Private base runtime changed')
    with zipfile.ZipFile(old['bundle_path']) as z:source=json.loads(z.read('source_manifest.json'))
    original_files=copy.deepcopy(source['files'])
    replacements={}
    for file in ('behavioral/research/connector_gpu.py','behavioral/research/intrinsic_gpu.py','behavioral/research/locked_readout.py',
                 'behavioral/research/gated_readout.py','behavioral/research/sustained_readout.py','behavioral/research/dominance_readout.py',
                 'behavioral/research/repeated_plan.py','behavioral/research/repeated_subset_plan.py',
                 'behavioral/research/repeated_scope.py','behavioral/research/repeated_validation.py',
                 'behavioral/research/repeated_subset_validation.py'):
        raw=(ROOT/file).read_bytes();replacements[file]=base64.b64encode(raw).decode();source['files'][file]=hashlib.sha256(raw).hexdigest()
    source.update(readout_extension='exact_locked_sustained_or_legacy_policy_v1',contains_human_data=False,human_outcomes_included=False,
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False)
    protected={name:digest for name,digest in original_files.items()
               if name.startswith('decision/') or name.startswith('validation_evidence/')}
    if not protected or any(source['files'].get(name)!=digest for name,digest in protected.items()):
        raise ValueError('A neuronal equation, integration or CPU validation byte changed')
    source['retained_neuronal_sha256']=protected
    source['retained_runtime_sha256']={name:digest for name,digest in original_files.items() if name not in replacements}
    source['kernel_revision']='locked_R10_readout_helpers_only_neuronal_code_unchanged'
    overlay=dict(source_manifest=source,replacements_base64=replacements)
    raw=assemble(base,old['bundle_sha256'],overlay);target.mkdir(parents=True);bundle=target/f'source_K{k}.zip';bundle.write_bytes(raw)
    isolated_import_check(raw,isolation,extra_modules=('behavioral.research.locked_readout','behavioral.research.connector_gpu','decision.extended_validation'))
    from tools.wang_account_qualification import private_base
    journal=old['bundle_input']
    if journal.get('is_private') is not True or journal.get('version')!=1 or journal.get('sha256')!=old['bundle_sha256']:
        raise ValueError('Exact private shared source required')
    # Reader access for all project accounts was independently verified.
    # Official preflight must verify this particular shared source again.

    work=ROOT.parent/'work/kaggle_parallel_vision'/run_id;folder=target/name;folder.mkdir()
    job=copy.deepcopy(old)
    for key in ('controlled_intrinsic','varied_intrinsic_dimensions','controlled_coupling','controlled_coupling_design',
                'reference_scope','proposal_sha256','parameter_order','search_bounds','notebook_sha256'):
        job.pop(key,None)
    job.update(job=name,account=account,profile='personal' if account=='yasharrshahir' else account,kernel_slug=account+'/'+name+'-'+phase,run_id=run_id,round_id=phase,
        directory=str(folder.resolve()),stage='research_kernel_subset_repeated',operation='frozen_subset_repeated_confirmation',
        family='Fixed exact-policy R10 native subset sampling / '+model,sensory_kind='prepared_evidence_capsule',circuit_variant='extended_runtime_v2',
        native_plan=plan,native_seed=20261101,pilot_stage=plan['stage'],comparison_stage=plan['stage'],recurrent_fitting=False,
        decision_readout=policy,locked_confidence_kind=component['confidence'],evaluation_lock_sha256=sha(lock_path),
        bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=dict(ref=journal['ref'],file_name='wang_source.bin',version=1,sha256=old['bundle_sha256'],is_private=True),
        bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=old['bundle_sha256'],final_sha256=sha(bundle),
            overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
        expected_input_versions={journal['ref'].split('/')[1]:dict(owner=journal['ref'].split('/')[0],version=1)},wall_seconds=budget,
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,round_account_budget_seconds=14400,confirmation_forecast_seconds=forecast,
        stimulus_envelope_ms=50+candidate['window_ms'],requested_machine_shape='NvidiaTeslaT4',
        qualification=qualification,snn_training=False,human_data_uploaded=False,no_automatic_retry=True,no_automatic_next_stage=True,
        new_round_reason='Independent R10 native subset sampling in the existing phase; all account costs retained',
        deployment_lock=str(lock_path),deployment_lock_sha256=sha(lock_path),component=model,
        kernel_repeated_comparison=True,kernel_comparison=False,
        kernel_base_bundle_path=old['bundle_path'],kernel_base_bundle_sha256=old['bundle_sha256'],
        budget_related_rounds=['20261031t185643z','20261031t195413z','20261031t195654z','20261031t201300z'])
    assert reconstruct_repeated_plan(job,capsule)==plan
    header='import base64,hashlib,io,json,zipfile\nfrom pathlib import Path\nJOB='+repr(job)+'\nOVERLAY='+repr(overlay)+'\n'
    header+=inspect.getsource(assemble)+'\n'
    header+="_inputs=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\n"
    header+="if len(_inputs)!=1:raise ValueError('Expected one exact account-owned private base source')\n"
    header+="_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source hash differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
    boot,execute=notebook_code();execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    execute=offline_execute(execute)
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Locked Wang native sampling\nTen fresh neural paths per noisy image across declared shards. Exact sustained or legacy readout; no policy substitution. Full20x2000 neurons,0.1ms Euler,float64. Internal subset only; no human rows or SNN retraining.'),
        nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    path=folder/'wang_sampling.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path)
    write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[journal['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run_id,round_id=phase,stage=job['stage'],jobs=[job],source_manifests={str(k):source}))
    result=dict(status='prepared_not_submitted',jobs=str(manifest),state=str(work/'deployment.json'),forecast_seconds=forecast,existing_phase_seconds_used=used,
        source_dataset_reused=True,shared_private_source=True,new_upload=False,exact_readout=policy,neural_paths_planned=plan['coverage']['shard_native_trials'],goal_complete=False)
    write(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','isolation'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('model','account','part'):p.add_argument('--'+name,required=True)
    for name in ('shard-index','shard-count'):p.add_argument('--'+name,type=int,required=True)
    p.add_argument('--native-qualification',type=Path,help='Preserved independently verified same-phase full Wang CUDA report for an existing account')
    a=p.parse_args();print(json.dumps(build(a.lock,a.model,a.account,a.shard_index,a.shard_count,a.part,a.isolation,a.native_qualification)))
