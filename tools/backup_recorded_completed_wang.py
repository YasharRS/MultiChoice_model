"""Preserve one exact completed K3 v1 using pinned historical terminal evidence.

No status request, submission, model change, monitor launch or scientific admission.
The approved artifact inventory owns all download, partial, disk and hash handling.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
EXACT_REF='hmohammadi03/t11-explore-primary-2cafae5533da'
SCHEMA='exact_recorded_complete_K3_backup_v1'
REQUIRED_HELPERS=('deploy_wang_accuracy_dt.py','deploy_sized_wang_hosted_resume.py',
                  'kaggle_parallel_vision.py','backup_vision_outputs.py','vision_artifacts.py')


def require(value,message):
    if not value:raise ValueError(message)


def raw(path):
    path=str(Path(path).resolve())
    return Path('\\\\?\\'+path if sys.platform=='win32' and not path.startswith('\\\\?\\') else path).read_bytes()


def pin(path):return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(raw(path)).hexdigest())


def checked(receipt):
    require(set(receipt)<= {'path','sha256','bytes'} and {'path','sha256'}<=set(receipt),'Exact path/SHA receipt required')
    data=raw(receipt['path']);require(hashlib.sha256(data).hexdigest()==receipt['sha256'],'Pinned input changed: '+str(receipt['path']))
    if 'bytes' in receipt:require(len(data)==receipt['bytes'],'Pinned input size changed')
    return data


def clean(value):
    value=re.sub(r'https?://[^\s\"\'<>]+','[URL omitted]',str(value))
    value=re.sub(r'KGAT_[A-Za-z0-9_-]+','[credential omitted]',value)
    return re.sub(r'(?i)(bearer|token|password|api[_ -]?key)([\s:=]+)[^\s,;]+',r'\1\2[redacted]',value)


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def load_registration(path,sha256):
    receipt=dict(path=str(Path(path).resolve()),sha256=sha256)
    reg=json.loads(checked(receipt).decode('utf-8-sig'))
    require(reg['schema']==SCHEMA and reg['expected_ref']==EXACT_REF and reg['expected_files']==1248,'Only registered exact K3 completed v1 backup is supported')
    base=Path(reg['base_repo']).resolve()
    expected={str(base/'tools'/name).casefold() for name in REQUIRED_HELPERS}
    expected|={str(Path(__file__).resolve()).casefold(),str(ROOT/'tools/native_api_backoff.py').casefold()}
    pinned={str(Path(r['path']).resolve()).casefold() for r in reg['source_pins']}
    require(expected<=pinned,'Registration must pin this adapter, gate and all approved direct helpers')
    for source in reg['source_pins']:checked(source)
    doc=json.loads(checked(reg['deployment']).decode('utf-8-sig'))
    proof=json.loads(checked(reg['terminal_proof']).decode('utf-8-sig'))
    validate_terminal(reg,doc,proof)
    return reg,doc,proof,receipt


def validate_terminal(reg,doc,proof):
    job,submission=doc['job'],doc['submission']
    require(doc['schema']=='wang_accuracy_dt_private_deployment_v1' and doc['status']=='exact_private_v1'
            and doc['task']==job['task']=='3class' and doc['phase']=='all'
            and job['kernel_slug']==submission['ref']==reg['expected_ref']==EXACT_REF
            and job['account']==job['profile']==EXACT_REF.split('/')[0]
            and type(job['expected_version_number']) is int and job['expected_version_number']==1
            and type(submission['version_number']) is int and submission['version_number']==1
            and submission['source_fingerprint']==doc['source_fingerprint'],'Exact sealed K3 private v1 deployment required')
    expected=Path(reg['deployment']['path']).resolve().parent/'artifact_inventory'/(job['job']+'.json')
    require(proof['schema']=='vision_artifact_inventory_v1' and proof['ref']==EXACT_REF
            and proof['account']==job['account'] and proof['job']==job['job']
            and type(proof['version_number']) is int and proof['version_number']==1
            and proof['session_status']=='COMPLETE' and proof.get('terminal_status_checked_at')
            and Path(proof['inventory_path']).resolve()==expected,'Pinned official COMPLETE inventory for this exact v1 required')
    require(Path(reg['terminal_proof']['path']).resolve()!=expected,'Terminal proof must be a frozen copy outside the mutable inventory')
    moment=datetime.fromisoformat(proof['terminal_status_checked_at'])
    require(moment.tzinfo is not None and moment<=datetime.now(timezone.utc),'Original official terminal timestamp required')
    require(proof.get('currently_published_files')==reg['expected_files'] and proof.get('available_files')==reg['expected_files'],'Pinned terminal listing count differs')
    parents=doc.get('parents',[]);attested=submission.get('parent_sources',[])
    require(len(parents)==len(attested) and len({p['ref'] for p in parents})==len(parents),'Pinned parent sources must be complete and distinct')
    for parent in parents:
        match=[p for p in attested if p['ref']==parent['ref'] and p['version']==parent['version']]
        require(len(match)==1 and parent['ref'].split('/')[0]==job['account']
                and type(parent['version']) is int and parent['version']>=1
                and match[0].get('source_fingerprint') and match[0].get('checked_at')
                and match[0].get('resolution')=='current_exact_private_complete','Historical exact completed parent source attestation required')


def processes():
    command="Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],capture_output=True,text=True,check=True,timeout=30)
    values=json.loads(result.stdout)
    return values if isinstance(values,list) else [values]


def guard_processes(deployment,provider=processes):
    target=str(Path(deployment).resolve()).replace('\\','/').casefold()
    slug=EXACT_REF.split('/')[1]
    for row in provider():
        command=(row.get('CommandLine') or '').replace('\\','/').casefold()
        if 'deploy_wang_accuracy_dt' in command and re.search(r'\bobserve\b',command) and (target in command or slug in command):
            raise RuntimeError('A live observer targets this exact deployment; stop the local observer before recovery (PID '+str(row['ProcessId'])+')')


def import_approved(base):
    sys.path.insert(0,str(base))
    modules={name:importlib.import_module('tools.'+Path(name).stem) for name in REQUIRED_HELPERS}
    for name,module in modules.items():require(Path(module.__file__).resolve()==base/'tools'/name,'Helper imported from an unregistered repository')
    return modules


def load_gate(state):
    path=ROOT/'tools/native_api_backoff.py'
    spec=importlib.util.spec_from_file_location('_recorded_complete_API_gate',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    gate=module.Gate(state)
    import kagglesdk.kaggle_http_client as sdk
    previous=getattr(sdk.KaggleHttpClient.call,'_native_gate',None)
    require(previous is None or previous.path==gate.path,'An incompatible SDK gate is already installed')
    module.install(gate)
    return gate


def fresh_source(client,ref,version,fingerprint,kaggle,exact_kernel,request_type):
    query=request_type();query.user_name,query.kernel_slug=ref.split('/')
    latest=client.kernels.kernels_api_client.get_kernel(query)
    kaggle.normalize_kernel_ref(latest.metadata.ref,ref)
    require(latest.metadata.current_version_number==version and latest.metadata.is_private is True,'Latest alias is no longer the pinned private version')
    metadata,actual=exact_kernel(client,ref,version)
    require(metadata.is_private is True and metadata.enable_gpu is True and metadata.enable_tpu is not True
            and metadata.machine_shape=='NvidiaTeslaT4','Exact private T4 GPU source required')
    require(metadata.id==latest.metadata.id and actual==fingerprint==kaggle.notebook_fingerprint(latest.blob.source),'Pinned exact source fingerprint changed')
    return metadata


def verify_remote(client,doc,modules,request_type):
    kaggle=modules['kaggle_parallel_vision.py'];exact=modules['deploy_sized_wang_hosted_resume.py'].exact_kernel
    metadata=fresh_source(client,EXACT_REF,1,doc['source_fingerprint'],kaggle,exact,request_type)
    data=doc['dataset'];require(data['version']==1 and data['is_private'] is True,'Pinned private v1 dataset required')
    datasets=list(metadata.dataset_data_sources or [])
    require(len(datasets)==1 and re.fullmatch(re.escape(data['ref'])+r'(?:/(?:versions/)?1)?',datasets[0])
            and not metadata.competition_data_sources and not metadata.model_data_sources,'Fresh exact input dataset aliases changed')
    attachments=list(metadata.kernel_data_sources or [])
    require(len(attachments)==len(doc['parents']) and len(set(attachments))==len(attachments),'Fresh parent attachment set changed')
    output=[]
    for parent in doc['parents']:
        ref,version=parent['ref'],parent['version']
        matched=[a for a in attachments if a==ref or re.fullmatch(re.escape(ref)+fr'/(?:versions/)?v?{version}',a)]
        require(len(matched)==1,'Parent attachment no longer resolves to the pinned source')
        previous=next(p for p in doc['submission']['parent_sources'] if p['ref']==ref and p['version']==version)
        fresh_source(client,ref,version,previous['source_fingerprint'],kaggle,exact,request_type)
        output.append(dict(ref=ref,version=version,source_fingerprint=previous['source_fingerprint'],server_ref=matched[0],fresh_exact_source_verified=True,historical_terminal_status_retained=True))
    return dict(ref=EXACT_REF,version=1,source_fingerprint=doc['source_fingerprint'],is_private=True,machine_shape=metadata.machine_shape,parents=output,GetKernelSessionStatus_calls=0)


def gated_get(gate,get):
    def wrapped(*args,**kwargs):
        gate.reserve()
        response=get(*args,**kwargs)
        if response.status_code==429:
            value=response.headers.get('Retry-After')
            try:seconds=max(0.,float(value))
            except (ValueError,TypeError):
                from email.utils import parsedate_to_datetime
                try:seconds=max(0.,parsedate_to_datetime(value).timestamp()-gate.clock())
                except (ValueError,TypeError,OverflowError):seconds=60.
            gate.postpone(min(86400.,seconds))
        return response
    return wrapped


def run(reg,doc,proof,output,modules,gate,process_provider=processes):
    kaggle=modules['kaggle_parallel_vision.py'];artifacts=modules['vision_artifacts.py'];backup=modules['backup_vision_outputs.py']
    deployment=Path(reg['deployment']['path']).resolve()
    guard_processes(deployment,process_provider)
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    with kaggle.state_lock(deployment.parent/'observer'):
        guard_processes(deployment,process_provider)
        checked(reg['deployment']);checked(reg['terminal_proof'])
        with kaggle.account_client(doc['job'],timeout=(10,30)) as client:
            remote=verify_remote(client,doc,modules,ApiGetKernelRequest)
            write_new(output/'fresh_source.json',remote)
            saved=dict(doc['submission'],status='COMPLETE',checked_at=proof['terminal_status_checked_at'])
            with backup.download_session() as downloads:
                inventory=artifacts.inventory_job(doc['job'],saved,deployment.parent,client=client,download=True,
                    http_get=gated_get(gate,downloads.get),retain_live=False,recorded_terminal=True,
                    canonical_outputs_only=True,priority_names=modules['deploy_wang_accuracy_dt.py'].OUTPUT_PRIORITY)
    require(inventory.get('terminal_status_checked_at')==proof['terminal_status_checked_at'],'Historical terminal timestamp changed')
    write_new(output/'inventory_result.json',inventory)
    require(not inventory.get('listing_stale') and inventory.get('currently_published_files')==reg['expected_files']
            and inventory.get('available_files')==reg['expected_files'] and inventory.get('downloaded_files')==reg['expected_files']
            and inventory.get('backup_complete') is True and inventory.get('status')=='backed_up','Exact backup remains partial or listing unavailable; preserved without scientific admission')
    return dict(status='exact_completed_backup_preserved',inventory=pin(inventory['inventory_path']),terminal_status_checked_at=proof['terminal_status_checked_at'],fresh_terminal_status_inferred=False,remote_submissions=0,new_native_runs=0,scientific_admission=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True);parser.add_argument('--registration-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    require(not args.output.exists(),'Use a fresh immutable recovery journal directory')
    args.output.mkdir(parents=True)
    try:
        reg,doc,proof,receipt=load_registration(args.registration,args.registration_sha256)
        write_new(args.output/'registration.json',reg)
        write_new(args.output/'start.json',dict(schema=SCHEMA,registration=receipt,adapter=pin(__file__),started_at=datetime.now(timezone.utc).isoformat(),terminal_proof=reg['terminal_proof'],deployment=reg['deployment']))
        modules=import_approved(Path(reg['base_repo']).resolve());gate=load_gate(reg['API_gate'])
        result=run(reg,doc,proof,args.output,modules,gate)
        write_new(args.output/'result.json',result);print(json.dumps(result));return 0
    except Exception as exc:
        result=dict(schema=SCHEMA,status='failure_preserved',error_type=type(exc).__name__,error=clean(exc),remote_submissions=0,scientific_admission=False)
        write_new(args.output/'failure.json',result);print(json.dumps(result));return 1


if __name__=='__main__':raise SystemExit(main())
