"""Prepare one private two-GPU cache for four distinct frozen sensory models.

Preparation checks retained costs and source-bound learning nominations. It
does not authenticate, upload, submit, train, fit humans or read their trials.
"""
from pathlib import Path
import argparse,ast,base64,hashlib,io,json,subprocess,sys,zipfile
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS
from tools.build_kernel_wang_jobs import scoped_costs
from tools.build_frozen_case_cache import execution as parent_execution,isolated_imports,PROFILES
from tools.prepare_t4_vision_retry import GPU_IMAGE

CASES=['original','physical_initial','sg','class_stdp']


def checked_inputs(path):
    audit=read(path)
    if (audit.get('schema')!='pinned_paired_learning_cache_inputs_v1' or audit.get('status')!='prepared_no_inference'
            or audit['task']!='3class' or audit['classes']!=['cow','dog','horse'] or audit['cases']!=CASES
            or set(audit['trained_cases'])!={'sg','class_stdp'} or audit['expected_rows']!=7380
            or audit['expected_train_sources']!=1122 or audit['temporal_bins']!=30 or audit['spatial_shape']!=[15,15]
            or audit['human_data_included'] is not False or audit['test_used_to_select_weights'] is not False
            or audit['new_inference_performed'] is not False or audit['snn_training'] is not False
            or audit['code_sha256']!=sha(ROOT/'tools/prepare_paired_learning_inputs.py')):
        raise ValueError('Complete, unchanged four-case input preparation required')
    for field,digest in [('review','review_sha256'),('source_jobs','source_jobs_sha256'),('source_state','source_state_sha256'),
                         ('source_inventory','source_inventory_sha256'),('original_reference_inputs','original_reference_inputs_sha256'),
                         ('original_TEST_proof','original_TEST_proof_sha256')]:
        if sha(audit[field])!=audit[digest]:raise ValueError('Pinned learning/pixel provenance changed: '+field)
    proof=read(audit['review']);job=read(audit['source_jobs'])['jobs'][0];state=read(audit['source_state'])['jobs'][job['job']]
    if (proof['status']!='verified_artifacts_and_physical_inference' or state['status']!='COMPLETE'
            or proof['ref']!=state['ref'] or state['version_number']!=1 or proof['completed_pairs']!=1794
            or proof['human_fit_accepted'] is not False):raise ValueError('Completed exact paired learning source required')
    for case,arm in [('sg','sg'),('class_stdp','stdp')]:
        value=audit['trained_cases'][case];chosen=proof['arms'][arm]
        if (value['ref']!=job['kernel_slug'] or value['version']!=1 or value['learning_arm']!=arm
                or value['weight_sha256']!=chosen['checkpoint_sha256'] or value['parameter_sha256']!=chosen['parameter_sha256']
                or not chosen['trained'] or not chosen['conv3_changed']):
            raise ValueError('A distinct nominated learning arm was substituted')
    return audit,job


def execution():
    text=parent_execution()
    for old,new in [('from vision.frozen_case_cache import run','from vision.paired_learning_cache import run'),
                    ("JOB['wall_seconds']-295","JOB['wall_seconds']-30")]:
        if text.count(old)!=1:raise ValueError('Preserved extraction wrapper changed')
        text=text.replace(old,new)
    ast.parse(text);return text


def source_bundle(parent):
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Learning parent source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        old=json.loads(z.read('source_manifest.json'))
        if set(z.namelist())!=set(old['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried learning parent source')
        for name,digest in old['files'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest or sha(ROOT/name)!=digest:
                raise ValueError('The established vision model/encoder source changed: '+name)
    files={name:(ROOT/name).read_bytes() for name in old['files']}
    files['vision/paired_learning_cache.py']=(ROOT/'vision/paired_learning_cache.py').read_bytes()
    provenance=dict(schema='paired_learning_extraction_source_v1',files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
        learning_parent_bundle_sha256=parent['bundle_sha256'],retained_learning_source_files_sha256=old['files'],
        human_data_included=False,snn_training=False,original_vision_math_preserved=True)
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in files.items():z.writestr(name,raw)
        z.writestr('source_manifest.json',json.dumps(provenance,sort_keys=True))
    return memory.getvalue(),provenance


def build(inputs,account,part,approval,approval_sha256,round_id='20261031t201300z'):
    inputs,approval=Path(inputs).resolve(),Path(approval).resolve();audit,parent=checked_inputs(inputs)
    if account not in PROFILES or not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):
        raise ValueError('Registered isolated account and safe immutable part required')
    authorization=read(approval)
    if (sha(approval)!=approval_sha256 or authorization.get('schema')!='research_phase_budget_authorization_v1'
            or authorization['phase']!=round_id or authorization['user_approved'] is not True
            or authorization['account_cap_seconds']!=18000 or account not in authorization['accounts']
            or authorization['per_notebook_cap_seconds']!=3600 or authorization['reserved_save_seconds']!=300
            or authorization['earlier_attempts_remain_charged'] is not True):
        raise ValueError('Explicit retained five-hour phase authorization required')
    used,attempts=scoped_costs(account)
    if used+3600>18000:raise ValueError('No retained account budget for full one-hour reservation')
    run_id=round_id+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id
    if target.exists():raise FileExistsError('Preserve every prepared feature job')
    vendor,vendor_provenance=vendor_bundle(DEFAULT_VENDOR_ROOT);raw,provenance=source_bundle(parent)
    if hashlib.sha256(vendor).hexdigest()!=parent['vendor_sha256']:raise ValueError('Pinned SpikeTorch implementation changed')
    isolation=ROOT.parent/'work'/('plc_'+hashlib.sha256(run_id.encode()).hexdigest()[:8]);isolated_imports(raw,vendor,isolation)
    code="import pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve();sys.path[:0]=[str(p/'_vendor'),str(p)];import vision.paired_learning_cache as m;assert pathlib.Path(m.__file__).resolve().is_relative_to(p);print('PAIRED_CACHE_IMPORT_PASS')"
    check=subprocess.run([sys.executable,'-I','-c',code,str(isolation)],cwd=isolation,capture_output=True,text=True,timeout=60)
    (isolation/'paired_import.log').write_text(check.stdout+check.stderr,encoding='utf-8')
    if check.returncode or 'PAIRED_CACHE_IMPORT_PASS' not in check.stdout:raise ValueError('Isolated four-case worker import failed')
    target.mkdir(parents=True);bundle=target/'source.zip';bundle.write_bytes(raw);(target/'vendor.zip').write_bytes(vendor)
    name='vision-paired-3c';folder=target/name;folder.mkdir();slug=account+'/'+name+'-'+part
    job=dict(job=name,account=account,profile=PROFILES[account],tasks=['3class'],profiles=['gray_background'],
        run_id=run_id,round_id=round_id,stage='research_paired_learning_cache',operation='extract',family='paired_learning_cache',
        directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions=INPUTS,
        expected_checkpoint_sha256={'3class':audit['expected_checkpoint_sha256']},expected_initial_parameter_sha256=audit['expected_initial_parameter_sha256'],
        trained_cases=audit['trained_cases'],fixed_channel_thresholds=audit['fixed_channel_thresholds'],
        train_sources_digest=audit['train_sources_digest'],expected_train_sources=1122,expected_rows=7380,
        reference_test=audit['reference_test'],preprocessing='gray_background',model_settings=audit['model_settings'],cases=CASES,
        input_audit_sha256=sha(inputs),learning_review_sha256=audit['review_sha256'],original_input_recipe_must_not_change=True,
        snn_training=False,human_data_uploaded=False,human_fit_accepted=False,wang_simulated=False,teacher_head_used_for_inference=False,
        bundle_path=str(bundle),bundle_sha256=sha(bundle),vendor_sha256=sha(target/'vendor.zip'),
        requested_machine_shape='NvidiaTeslaT4',gpu_required=True,required_GPU_workers=2,wall_seconds=3600,save_reserve_seconds=300,
        reserved_save_seconds=300,round_account_budget_seconds=18000,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        phase_budget_authorization=dict(path=str(approval),sha256=sha(approval),record=authorization),budget_revalidation_required_at_submission=True,
        budget_related_rounds=authorization['related_budget_rounds'],whole_notebook_wall_reservation_seconds=3600,
        reservation_is_completion_forecast=False,no_automatic_retry=True,no_automatic_next_stage=True,
        temporal_bins=30,spatial_shape=[15,15],exact_trained_kernel_input=parent['kernel_slug']+'/1')
    body='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'+execution();ast.parse(body)
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Paired learning / frozen features\nFour distinct fixed SNN cases: original, physical-initial, SG and class-modulated STDP. Two source-sharded GPUs share the same Conv1/2 route. All30bins,15x15geometry and original TEST bytes/features are checked. No training, classifier, Wang simulation or human data.'),nbformat.v4.new_code_cell(body)],
        metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=folder/'paired_features.ipynb';nbformat.write(nb,path);nbformat.validate(nb)
    if path.stat().st_size>950000:raise ValueError('Private notebook source exceeds Kaggle limit')
    job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',
        is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaT4',
        dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],kernel_sources=[job['exact_trained_kernel_input']],competition_sources=[],
        docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage=job['stage'],run_id=run_id,round_id=round_id,
        jobs=[job],vendor_provenance=vendor_provenance,source_manifests={'3':provenance},human_data_included=False))
    state=ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json'
    write(state.parent/'preparation.json',dict(status='prepared_not_submitted',inputs=str(inputs),inputs_sha256=sha(inputs),
        learning_review_sha256=audit['review_sha256'],source_bundle_sha256=job['bundle_sha256'],prior_gpu_wall_seconds=used,
        full3600seconds_reserved=True,actual_two_GPU_gate_required=True,independent_feature_review_required=True,snn_training_started=False))
    return dict(jobs=str(manifest),state=str(state))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','approval'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('account','part','approval-sha256'):p.add_argument('--'+name,required=True)
    p.add_argument('--round-id',default='20261031t201300z');a=p.parse_args();print(json.dumps(build(**vars(a))))
