"""Replay the actual uploaded stage guard; preserve the failed W0 attempt/costs."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(p):return json.loads(Path(p).read_bytes())


def extract_checker(overlay, model):
    # Execute precisely the uploaded function AST, with precisely its uploaded bounds.
    tree=ast.parse(overlay['tools/staged_wang_native_runner.py'])
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='StagedNativeRunner')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_checked_parameters')
    contract=ast.parse(overlay['behavioral/research/final_wang_native.py'])
    expr=next(n.value for n in contract.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='BOUNDS' for t in n.targets))
    bounds=ast.literal_eval(expr)
    def require(test,message):
        if not test:raise ValueError(message)
    scope=dict(SynapticCircuit=model,BOUNDS=bounds,require=require)
    module=ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(fn)],type_ignores=[]))
    exec(compile(module,'actual_uploaded_staged_parameter_guard.py','exec'),scope)
    return scope['_checked_parameters'],bounds


def run(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    r=Path(reg['repo']);sys.path.insert(0,str(r))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    from tools import adaptive_filtered_wang_gpu as adaptive
    from decision.synaptic_precision import SynapticCircuit
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        _,audit=adaptive.modules(Path(reg['approved_repo']))
        outcomes={}
        for task,receipt in reg['deployments'].items():
            assert pin(receipt['path'])['sha256']==receipt['sha256']
            doc=read(receipt['path'])
            if task=='3class':
                from tools.collect_shared_half_globalgain import previous
                overlay=previous.original.rank_one_uploaded_overlay(audit,doc)
            else:
                overlay=audit.verified_uploaded_overlay(doc)
            preparation=read(Path(receipt['path']).with_name('local_preparation.json'))
            capsule=preparation.get('source_capsule')
            if capsule is None:
                capsule=read(preparation['private_input_readback']['path'])['plan']['source']
            assert pin(capsule['path'])['sha256']==capsule['sha256']
            import zipfile
            with zipfile.ZipFile(capsule['path']) as archive:
                overlay=dict(overlay)
                for source_name in ('decision/synaptic_precision.py','behavioral/research/final_wang_native.py'):
                    if source_name not in overlay:overlay[source_name]=archive.read(source_name)
            assert overlay['decision/synaptic_precision.py']==(r/'decision/synaptic_precision.py').read_bytes()
            checker,bounds=extract_checker(overlay,SynapticCircuit)
            job=json.loads(overlay['base_job.json']);center=job['geometry']['center']
            if task=='3class':pairs=doc['request']['parameters_by_role'].items()
            else:pairs=((x['id'],x['parameters']) for x in doc['request']['trials'])
            tests={}
            for role,parameters in pairs:
                try:
                    actual=checker(SimpleNamespace(center=center),parameters)
                    assert actual==parameters
                    tests[role]=dict(passed=True)
                except ValueError as error:
                    tests[role]=dict(passed=False,error=str(error),
                        changed_outside_registered_bounds=[k for k in center
                            if k not in {*bounds,'w_minus','effective_w_plus','effective_w_minus'} and parameters[k]!=center[k]])
            outcomes[task]=dict(deployment=receipt,guard_source_sha256=hashlib.sha256(overlay['tools/staged_wang_native_runner.py']).hexdigest(),
                uploaded_allowed_bounds=bounds,actual_guard_tests=tests)
        assert all(x['passed'] for x in outcomes['3class']['actual_guard_tests'].values())
        failed=outcomes['4class']['actual_guard_tests']['candidate-sensory-variance-a1p5']
        assert failed['passed'] is False and failed['changed_outside_registered_bounds']==['sensory_event_scale']
        assert outcomes['4class']['actual_guard_tests']['reference-selected-head']['passed']
        inv=read(reg['terminal_inventory']['path']);assert pin(reg['terminal_inventory']['path'])['sha256']==reg['terminal_inventory']['sha256']
        assert inv['ref']=='yasharkhiabanian/w0-sensory-var-c9696d31eb2b' and inv['version_number']==1
        assert inv['session_status']=='ERROR' and inv['backup_complete'] and not inv['errors']
        assert inv['available_files']==inv['downloaded_files']==len(inv['files'])==282
        proofs=[];data=controls=0;seconds=0.;files=[]
        for item in inv['files']:
            p=Path(item['local_path']);raw=p.read_bytes()
            assert len(raw)==item['size_bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
            files.append(dict(name=item['name'],file=pin(p)))
            if item['name'].startswith('wang_fit/native/trials/') and item['name'].endswith('/verified.json'):
                proof=json.loads(raw);start,end=proof['native_start'],proof['native_end']
                assert math.isfinite(start) and math.isfinite(end) and 0<=start<=end
                seconds+=end-start;proofs.append(item['name'])
                data+=('/batch-' in item['name']);controls+=('/control-' in item['name'])
        assert data==36 and controls==2
        published=Path(inv['log_backup']['local_path']);assert pin(published)['sha256']==inv['log_backup']['sha256']
        events=json.loads(published.read_bytes());messages='\n'.join(x.get('data','') for x in events)
        assert '_checked_parameters' in messages and failed['error'] in messages
        stage=next(x for x in files if x['name']=='wang_fit/native_stage_measurements.json')
        measured=read(stage['file']['path'])
        assert len(measured)==1 and 'reference-selected-head' in measured
        prior_study=read(reg['prior_W0_study']['path'])
    result=dict(schema='actual_stage_guard_preflight_and_W0_failure_review_v1',status='passed',
        reviewed_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(regpath),
        outcomes=outcomes,all282published_files_rehashed=True,files=files,
        published_terminal_log=pin(published),terminal_inventory=reg['terminal_inventory'],
        W0_reference_DATA_batches=36,W0_candidate_DATA_batches=0,
        complete_pair_behavioral_cost_available=False,scientific_improvement_or_failure_not_assigned=True,
        technical_cause='Actual uploaded StagedNativeRunner guard keeps sensory_event_scale fixed at1. Candidate1.5 is rejected before any candidate control or DATA dispatch.',
        repair_scope='A fresh immutable executor may admit only the exact preregistered reference/candidate pair, preserve every original bound/derived-value check for other parameters, and keep all physical equations and scientific guards unchanged.',
        native_device_seconds=seconds,device_seconds_scope='36 completed reference DATA batches +2 nominal controls; technical fixtures/compilation and billed wall not included.',
        authoritative_billed_wall_seconds=None,all_prior_cost_ancestry_retained=prior_study['additional_prior_cost_ledger'],
        no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    out=Path(reg['output']);out.mkdir()
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),K3_parameter_guard_passed=True,
        W0_failure_cause_reproduced=True,native_device_seconds=seconds)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
