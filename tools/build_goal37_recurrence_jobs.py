"""Prepare immutable exact-input full-Wang recurrence measurements, offline."""
import argparse
import ast
import base64
from copy import deepcopy
from datetime import datetime, timezone
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
for _thread_env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[_thread_env]='1'
import numpy as np
from behavioral.research.recurrence_interaction_domain import anchor, ORDER, key, circuit
from behavioral.research.recurrence_interaction_plan import load_capsule,make_plan,BACKEND,DATA_PHASE
from behavioral.research.recurrence_interaction_input import batch_input
from decision.config import WangConfig
from decision.recurrence_interaction_validation import prepare as prepare_CPU
from tools.column_joint_source import verify_notebook_job
from tools.recurrence_interaction_source import verify as verify_source
from tools.protected_kinetic_api import bind,read,sha
from tools.kaggle_parallel_vision import prepare_job,write_json
from tools.verify_private_gpu_submission import pinned_runtime

WORK=ROOT.parent/'work'
PROTOCOL=WORK/'pooled_human_fit_20261101/protocol_01.json'
PARENTS={
 '3class':ROOT/'dist/kaggle_parallel_vision/goal37-temporal-contrast-20261110t221623z/jobs_manifest.json',
 '4class':ROOT/'dist/kaggle_parallel_vision/column-joint-matched-20261110t171700z/jobs_manifest.json'}
ACCOUNTS={'3class':(('yasharrs','yasharrs'),('yshahir','yshahir'),('aahm18766','aahm18766')),
 '4class':(('yasharrshahir','personal'),('ibrainbytes','ibrainbytes'),('barekati77','barekati77'))}
NEW_FILES=('behavioral/research/recurrence_interaction_domain.py',
 'behavioral/research/recurrence_interaction_plan.py','behavioral/research/recurrence_interaction_input.py',
 'behavioral/research/recurrence_interaction_gpu.py','decision/recurrence_interaction_validation.py')


def require(value,message):
 if not value:raise ValueError(message)


def checked_requests(value):
 require(value['schema']=='goal37_recurrence_native_candidates_v1','New three-coordinate optimizer request required')
 total=0
 for task,group in value['tasks'].items():
  require(task in ACCOUNTS and group['context']=='source_0' and 0<=len(group['candidates'])<=3,'Zero to three prospective points per task')
  seen=set();parameters_seen=set()
  for p in group['candidates']:
   require(p['status']=='pending' and p['objective'] is None and p['parameter_key']==key(task,'source_0',p['unit_point']) and p['parameters']==circuit(task,p['unit_point']).to_dict(),'Pending exact new physical point required')
   require(p['evaluation_key'] not in seen and p['parameter_key'] not in parameters_seen,'Duplicate proposed point');seen.add(p['evaluation_key']);parameters_seen.add(p['parameter_key'])
  total+=len(group['candidates'])
 require(1<=total<=6,'Finite one-to-six distinct account measurements required')
 return total


def checked_registration(path):
 value=read(path)
 require(value['schema']=='goal37_recurrence_interaction_registration_v1' and value['protocol']==bind(PROTOCOL),'Original prospective recurrence registration required')
 for binding in value['source_bindings']:
  require(bind(binding['path'])==binding,'Registered source changed')
 observed={Path(b['path']).resolve() for b in value['source_bindings']}
 require({ROOT/n for n in (*NEW_FILES,'behavioral/research/recurrence_interaction_validation.py','tools/build_goal37_recurrence_jobs.py','tools/collect_goal37_recurrence.py','tools/recurrence_interaction_source.py')}.issubset(observed),'Complete native source registration required')
 return value


def notebook(parent,job):
 metadata,_,_=prepare_job(parent)
 nb=read(Path(parent['directory'])/metadata['code_file'])
 cell,=[c for c in nb['cells'] if c['cell_type']=='code'];source=''.join(cell['source'])
 assignment,=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets)]
 payload=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
 lines=source.splitlines(keepends=True)
 source=''.join(lines[:assignment.lineno-1])+"JOB=json.loads(lzma.decompress(base64.b64decode("+repr(payload)+")))\n"+''.join(lines[assignment.end_lineno:])
 old='import behavioral.research.'+('temporal_contrast_gpu' if parent['tasks']==['3class'] else 'column_joint_gpu')+' as worker'
 require(source.count(old)==1 and 'pinned_cuda_environment.json' in source,'Proven pinned private bootstrap required')
 source=source.replace(old,'import behavioral.research.recurrence_interaction_gpu as worker')
 require(source.count("code/'validation_evidence/protected_kinetics'")==1,'Exact CPU gate directory bootstrap required')
 source=source.replace("code/'validation_evidence/protected_kinetics'","code/"+repr(job['synaptic_CPU_reference']['relative_directory']))
 ast.parse(source)
 return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=[
  dict(cell_type='markdown',metadata={},source='# Goal37 local recurrence interaction\nFixed SNN and class evidence. Full2000-neuron circuits, deterministic technical parity and nominal gates before images. No human outcomes uploaded.'),
  dict(cell_type='code',metadata={},source=source,execution_count=None,outputs=[])])


def parent_job(task):
 manifest=read(PARENTS[task]);job=next(j for j in manifest['jobs'] if j['tasks']==[task])
 bank_path=WORK/'kaggle_parallel_vision'/manifest['run_id']/'verified_01/comparison.json'
 bank=read(bank_path)
 require(bank['status']=='verified' and bank['jobs_manifest']==bind(PARENTS[task]) and sha(job['bundle_path'])==job['bundle_sha256'],'Exact verified pinned parent required')
 require(pinned_runtime(job)['required_nvcc_version']=='12.8.93' and any(p['job']==job['job'] and p['pinned_worker_environment']['observed_nvcc_version']=='12.8.93' for p in bank['jobs']),'Actual proven pinned CUDA parent required')
 return job,bank_path


def extract_source(parent,portable):
 portable.mkdir(parents=True)
 with zipfile.ZipFile(parent['bundle_path']) as source:
  old=json.loads(source.read('source_manifest.json'))
  require(len(source.namelist())==len(set(source.namelist())) and set(source.namelist())==set(old['files'])|{'source_manifest.json'},'Exact source inventory required')
  require(all(old.get(n) is False for n in ('contains_human_data','human_outcomes_included','human_response_targets_included','contains_vision_weights')),'No human outcomes or raw weights uploaded')
  for name,digest in old['files'].items():
   if name.startswith('wheelhouse/'):continue
   target=(portable/name).resolve();require(target.is_relative_to(portable.resolve()),'Archive path escaped source')
   target.parent.mkdir(parents=True,exist_ok=True)
   with source.open(name) as a,target.open('xb') as b:shutil.copyfileobj(a,b,1024*1024)
   require(sha(target)==digest,'Immutable parent member differs')
 for name in NEW_FILES:
  target=portable/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
 return old


def prepare(requests_path,registration_path,run_id):
 requests_path,registration_path=Path(requests_path).resolve(),Path(registration_path).resolve()
 requests=read(requests_path);count=checked_requests(requests);checked_registration(registration_path);proof=verify_source(ROOT)
 require(re.fullmatch(r'goal37-recurrence-[A-Za-z0-9][A-Za-z0-9-]{5,70}',run_id) is not None,'Fresh bounded run identifier required')
 target=ROOT/'dist/kaggle_parallel_vision'/run_id;work=WORK/'kaggle_parallel_vision'/run_id
 if target.exists() or work.exists():raise FileExistsError('Never overwrite immutable native preparation')
 active={task:group for task,group in requests['tasks'].items() if group['candidates']}
 parents={task:parent_job(task) for task in active}
 source_bytes=sum(Path(parent['bundle_path']).stat().st_size for parent,_ in parents.values())
 # Both extracted deterministic fixture arrays and every available native file
 # are preserved. This conservative estimate includes the save reserve.
 # Existing deterministic CPU trees are <1MiB/task;32MiB is a large allowance
 # for both new AB/BA banks and their original default/fixture arrays.
 forecast=source_bytes*4+count*65*2**20+32*2**20+512*2**20
 free=shutil.disk_usage(ROOT.anchor).free
 require(free>=forecast,'Need source staging, full native output forecast and512MiB reserve')
 target.mkdir(parents=True);work.mkdir(parents=True)
 jobs=[];designs={};source_bundles={};checks=[];CPU_costs={}
 stamp=run_id.removeprefix('goal37-recurrence-')[-24:]
 for task,group in active.items():
  parent,bank_path=parents[task];portable=work/('source_'+task)
  extract_source(parent,portable)
  oldspec=parent['temporal_contrast_spec' if task=='3class' else 'column_joint_spec']
  # Bypass the optional column/temporal wrappers: use the original raw head.
  oldcap=read(Path(parent['evidence_origin_manifest']))
  base_relative=oldcap['parent']['directory']
  capsule_path=portable/base_relative/'manifest.json'
  capsule=load_capsule(capsule_path.parent,sha(capsule_path),task,parent['expected_checkpoint_sha256'][task])
  CPU_relative='validation_evidence/recurrence_interaction'
  CPU_path=portable/CPU_relative
  old_CPU=portable/parent['synaptic_CPU_reference']['relative_directory']
  CPU_costs[task]=prepare_CPU(old_CPU,task,[p['parameters'] for p in group['candidates']],CPU_path,anchor(task).to_dict())
  task_jobs=[]
  for ordinal,point in enumerate(group['candidates']):
   account,profile=ACCOUNTS[task][ordinal]
   spec={n:deepcopy(point[n]) for n in ('unit_point','parameter_key','parameters','trial_index','evaluation_key','method')}
   spec.update(task=task,context='source_0',parameter_order=list(ORDER),optimizer_identity_sha256=group['identity_sha256'],
    reference_candidate=deepcopy(oldspec['reference_candidate']),anchor_batches=deepcopy(oldspec['anchor_batches']),parent_anchor_batch=deepcopy(oldspec['parent_anchor_batch']))
   plan=make_plan(capsule,task,spec);cfg=WangConfig(int(task[0]),batch_size=20,seed=plan['neural_seed'],stim_on_ms=50,stim_off_ms=1050)
   maximum=0.;paths=0
   for batch in plan['batches']:
    values=batch_input(capsule,batch,cfg);maximum=max(maximum,float(values[4].max()))
    require(np.isfinite(values[4]).all() and values[4].min()>=0 and maximum<=10000,'Finite nonnegative valid Hz generator domain required')
    if batch['phase']==DATA_PHASE:paths+=len(values[2])
   name='wang-g37ri-'+task[0]+'c-t'+str(point['trial_index'])+'-'+str(ordinal)
   directory=target/account;directory.mkdir()
   # Explicit allowlist: no human calibration, target table, source individual
   # id, objective value or optimizer history is copied to the remote JOB.
   retained=('n_choices','tasks','profiles','expected_checkpoint_sha256','packages','offline_environment','baseline_anchor','parent_anchor','decision_readout','required_docker_image','required_nvcc_version','requested_machine_shape','gpu_required')
   job={n:deepcopy(parent[n]) for n in retained if n in parent}
   job.update(job=name,account=account,profile=profile,kernel_slug=account+'/'+name+'-'+stamp,
    directory=str(directory),run_id=run_id,round_id='20261031t201300z',stage='research_goal37_recurrence_interaction',
    family='Goal37: fixed-input local recurrence interaction',operation='actual_native_three_coordinate_recurrence',
    circuit_variant='three_coordinate_recurrence_interaction_v37',native_execution=BACKEND,native_plan=plan,native_seed=plan['neural_seed'],
    recurrence_interaction_design=spec,current_recurrence_interaction_v37=True,
    evidence_capsule=dict(relative_directory=base_relative,manifest_sha256=sha(capsule_path)),
    evidence_origin_manifest=str(capsule_path.resolve()),evidence_origin_manifest_sha256=sha(capsule_path),
    coupling_fitting=False,recurrent_fitting=True,connector_weights_changed=False,human_supervised_connector=task=='3class',
    human_fitting=False,snn_training=False,human_data_uploaded=False,raw_human_records_included=False,
    varied_sensory_parameters=[],changed_parameters=list(ORDER),required_GPU_workers=2,new_native_image_paths=paths,
    expected_version_number=1,stimulus_envelope_ms=1050,registration_sha256=sha(registration_path),
    synaptic_CPU_reference=dict(relative_directory=CPU_relative,manifest_sha256=sha(CPU_path/'report.json')),
    CPU_portable_index_sha256=sha(CPU_path/'index.json'),no_automatic_next_stage=True,
    software_notebook_cap_seconds=None,software_gpu_account_cap_seconds=None,platform_notebook_limit_seconds=43200)
   task_jobs.append(job);designs[name]=spec
   checks.append(dict(job=name,task=task,parameter_key=point['parameter_key'],new_native_paths=paths,maximum_Hz=maximum,
                      parent_jobs=bind(PARENTS[task]),parent_verified_bank=bind(bank_path),CPU_fixture=CPU_costs[task]))
  files={p.relative_to(portable).as_posix():sha(p) for p in portable.rglob('*') if p.is_file() and p.name!='source_manifest.json'}
  write_json(portable/'source_manifest.json',dict(schema='goal37_recurrence_immutable_source_v1',files=files,
   parent_bundle_sha256=parent['bundle_sha256'],contains_human_data=False,human_outcomes_included=False,human_response_targets_included=False,
   contains_vision_weights=False,contains_frozen_human_TRAIN_head=task=='3class',fixed_SNN_and_connector=True,
   new_native_modules=list(NEW_FILES),registration_sha256=sha(registration_path)))
  bundle=work/('recurrence_source_'+task+'.zip')
  with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as stream:
   for name in [*sorted(files),'source_manifest.json']:stream.write(portable/name,name)
  source_bundles[task]=bind(bundle)
  for job in task_jobs:
   job.update(bundle_path=str(bundle),bundle_sha256=sha(bundle),source_manifest_sha256=sha(portable/'source_manifest.json'),
    bundle_input=dict(ref=job['account']+'/g37ri-src-'+sha(bundle)[:12],file_name='goal37_recurrence_source.bin',sha256=sha(bundle),is_private=True,version=1))
   job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=job['account'],version=1)}
   notebook_path=Path(job['directory'])/'native_images.ipynb';write_json(notebook_path,notebook(parent,job))
   job['notebook_sha256']=sha(notebook_path);verify_notebook_job(notebook_path,job)
   metadata=read(Path(parent['directory'])/'kernel-metadata.json')
   metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=notebook_path.name,dataset_sources=[job['bundle_input']['ref']])
   write_json(Path(job['directory'])/'kernel-metadata.json',metadata);write_json(Path(job['directory'])/'job-spec.json',job);prepare_job(job)
   jobs.append(job)
 design=work/'native_measurement_design.json'
 write_json(design,dict(schema='goal37_recurrence_native_design_v1',run_id=run_id,jobs=designs,bindings=dict(objective_registration=bind(registration_path),requests=bind(requests_path)),
  protocol=bind(PROTOCOL),source_derivation=proof,CPU_fixture_costs=CPU_costs))
 jobs_path=target/'jobs_manifest.json'
 write_json(jobs_path,dict(schema='parallel_vision_jobs_v1',run_id=run_id,round_id='20261031t201300z',stage='research_goal37_recurrence_interaction',native_measurement_design=bind(design),jobs=jobs))
 state=work/'deployment.json'
 write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run_id,jobs_manifest=str(jobs_path),jobs={j['job']:dict(ref=j['kernel_slug'],account=j['account'],profile=j['profile'],version_number=None,status='PREPARED_NOT_SUBMITTED') for j in jobs}))
 result=dict(schema='goal37_recurrence_offline_preparation_v1',status='prepared_not_submitted',recorded_at=datetime.now(timezone.utc).isoformat(),
  jobs_manifest=bind(jobs_path),state=bind(state),requests=bind(requests_path),registration=bind(registration_path),source_bundles=source_bundles,
  collector=bind(ROOT/'tools/collect_goal37_recurrence.py'),checks=checks,CPU_fixture_costs=CPU_costs,new_native_paths=sum(j['new_native_image_paths'] for j in jobs),
  independent_preflight_path=str((work/'secondary_offline_input_review_01.json').resolve()),
  forecast_bytes_including_512MiB_save_reserve=forecast,free_before_bytes=free,free_after_bytes=shutil.disk_usage(ROOT.anchor).free,
  remaining_forecast_bytes_including_512MiB_save_reserve=count*65*2**20+512*2**20+8*2**20,
  remaining_storage_components=dict(future_published_native_outputs=count*65*2**20,private_upload_additional_payload_copies=0,
                                  private_upload_journals_and_logs_allowance=8*2**20,save_reserve=512*2**20),
  source_uploads=0,notebook_submissions=0,held_human_outcomes_read=False)
 write_json(work/'preparation.json',result);return result


if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 for field in ('requests','registration','run-id'):parser.add_argument('--'+field,required=True)
 args=parser.parse_args();print(json.dumps(prepare(args.requests,args.registration,args.run_id)))
