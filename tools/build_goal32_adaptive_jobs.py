"""Prepare a finite adaptive native batch from real completed Goal32 scores.

Preparation only: no upload, submission, neural simulation or observer fit.
The exact initial private source ZIPs and account-owned v1 refs are reused.
Existing immutable portable files are hardlinked, never refreshed from newer
repository code. Pending proposals are reservations, not fantasy observations.
"""
from __future__ import annotations

import argparse
import ast
import base64
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from behavioral.research import goal32_gp_search as search
from behavioral.research.joint_intrinsic_image_plan import load_capsule, make_plan
from tools.kaggle_parallel_vision import state_lock, write_json

WORK = ROOT.parent/'work'
TASKS = ('3class', '4class')
SAVE_RESERVE = 512*1024**2
# Prospective anti-redundancy policy, approved before the initial real scores.
# It only filters distance within this proposed batch, not measured histories,
# scientific constraints, the registered domain or the frozen GP implementation.
DISPATCH_POLICY = dict(schema='goal32_pending_batch_antiredundancy_v1',
    minimum_within_batch_unit_distance=.05, maximum_seed_trials_per_slot=8,
    acquisition_seed_rule='base_seed + slot*8 + trial',
    initial_history_points_are_not_subject_to_new_dispatch_distance=True,
    pending_points_are_not_fantasy_observations=True,
    unchanged_GP_measured_point_exclusion=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('An immutable input binding changed: '+str(spec['path']))
    return read(spec['path'])


def propose_batch(history, task, count=3, *, seed=0, max_points=24, pool_power=11):
    """Reserve distinct actual-native requests, with no invented J or labels."""
    search.validate_history(history, task, 'source_0')
    if not isinstance(count, int) or not 1 <= count <= 3:
        raise ValueError('A finite batch contains one to three points per task')
    if any(r['status']=='pending' for r in history['records']):
        raise ValueError('Resolve actual pending native requests before proposing more')
    center = [r for r in history['records'] if r['unit_point']==[.5]*6]
    if (len(center)!=1 or center[0]['status']!='valid'
            or any(center[0]['constraints'][n]>1e-12 for n in search.CONSTRAINTS)):
        raise ValueError('A valid verified feasible fresh center is required; do not retry a failed objective blindly')
    current=deepcopy(history); proposals=[]; snapshots=[]; rejected=[]
    for slot in range(count):
        for trial in range(DISPATCH_POLICY['maximum_seed_trials_per_slot']):
            acquisition_seed=seed+slot*8+trial
            proposal=search.propose(current, task, 'source_0', seed=acquisition_seed,
                max_points=max_points, pool_power=pool_power)
            if proposal['status']!='requires_actual_native_measurement':
                return dict(status='needs_review_before_dispatch', reason=proposal['status'],
                    requested_points=count, qualified_points=len(proposals), proposals=proposals,
                    snapshots=snapshots, rejected_proposals=rejected, stop_receipt=proposal,
                    dispatch_policy=deepcopy(DISPATCH_POLICY), new_native_jobs=0,
                    objective_values_created=0, goal_complete=False)
            if proposal['kind'] in ('reference','paired_local_Sobol'):
                raise ValueError('Initial design is not fully resolved; this helper cannot restart it')
            point=np.asarray(proposal['unit_point'])
            distance=min((float(np.linalg.norm(point-p['unit_point'])) for p in proposals), default=None)
            if distance is not None and distance < DISPATCH_POLICY['minimum_within_batch_unit_distance']:
                rejected.append(dict(slot=slot, trial=trial, acquisition_seed=acquisition_seed,
                    unit_point=proposal['unit_point'], parameter_key=proposal['parameter_key'],
                    nearest_new_reservation_unit_distance=distance,
                    reason='within_batch_antiredundancy_distance',
                    surrogate_proposal_not_native_measurement=True))
                continue
            row=dict(id=f'{task}-adaptive-{len(history["records"]):02d}-{slot:02d}',
                unit_point=proposal['unit_point'], parameter_key=proposal['parameter_key'],
                evaluation_key=proposal['evaluation_key'], identity_sha256=current['identity_sha256'],
                status='pending', objective=None, held_outcomes_used=False,
                native_measurement_verified=False)
            current=search.append_record(current,row)
            proposal=dict(proposal,dispatch_acquisition_seed=acquisition_seed,
                          nearest_new_reservation_unit_distance=distance)
            proposals.append(proposal);snapshots.append(deepcopy(current));break
        else:
            return dict(status='needs_review_before_dispatch',reason='finite_diversity_trials_exhausted',
                requested_points=count,qualified_points=len(proposals),proposals=proposals,
                snapshots=snapshots,rejected_proposals=rejected,
                dispatch_policy=deepcopy(DISPATCH_POLICY),new_native_jobs=0,
                objective_values_created=0,goal_complete=False)
    return dict(status='qualified_pending_native_batch',requested_points=count,
        qualified_points=len(proposals),proposals=proposals,snapshots=snapshots,
        rejected_proposals=rejected,dispatch_policy=deepcopy(DISPATCH_POLICY),
        new_native_jobs=0,objective_values_created=0,goal_complete=False)


def verify_terminal_history(path, task, stage):
    """Replay immutable score identities without reading any human outcomes."""
    history=read(path);identity=search.validate_history(history,task,'source_0')
    initial=bound(stage['design']['reserved_histories'][task])
    if (history['identity']!=initial['identity'] or history['identity_sha256']!=initial['identity_sha256']
            or identity['objective_sha256']!=stage['objective']['sha256']
            or any(r['status'] in ('pending','technical_failure') for r in history['records'])):
        raise ValueError('Resolve/independently review all real requests under the unchanged fitting identity')
    existing={r['id']:r for r in history['records']}
    for original in initial['records']:
        actual=existing.get(original['id'])
        if actual is None or any(actual[n]!=original[n] for n in ('unit_point','parameter_key','evaluation_key')):
            raise ValueError('Every initial native reservation must be preserved and resolved')
        transitions=[t for t in history['transitions'] if t['pending_record']['id']==original['id']]
        if (len(transitions)!=1 or transitions[0]['pending_record']!=original
                or transitions[0]['terminal_record_sha256']!=search.fingerprint(actual)):
            raise ValueError('Initial pending-to-measured history chain changed')
    for row in history['records']:
        measurement=row.get('measurement')
        if not measurement or row.get('measurement_sha256')!=measurement['sha256']:
            raise ValueError('Every prior record needs its real preserved scorer receipt')
        result=bound(measurement)
        expected={'valid':'valid','infeasible':'infeasible','invalid_objective':'invalid'}[row['status']]
        if (result['status']!=expected or result['task']!=task or result['context']!='source_0'
                or result['parameter_key']!=row['parameter_key'] or result['registration']!=stage['objective']
                or result.get('actual_native_objective') is not True
                or result.get('score_is_surrogate_prediction') is not False
                or result.get('held_human_outcomes_read') is not False):
            raise ValueError('An unverified, surrogate or foreign scorer result cannot steer this batch')
        control=read(Path(measurement['path']).parent/'controller.json')
        if control['status']!='terminal_'+result['status'] or control['result']!=measurement:
            raise ValueError('The scorer must really be terminal with its exact preserved result')
        bank=bound(result['native_bank']);reference=bound(result['reference_bank'])
        for bank_value in (bank,reference):
            if (bank_value['schema']!='verified_six_intrinsic_full_noisy_R1_v30'
                    or bank_value['status']!='verified'
                    or bound(bank_value['design'])['bindings']['objective_registration']!=stage['objective']):
                raise ValueError('Actual native bank/ownTRAIN objective provenance changed')
            bank_manifest=bound(bank_value['jobs_manifest'])
            bank_state=bound(bank_value['terminal_state'])
            if bank_manifest['run_id']!=bank_state['run_id']:
                raise ValueError('Native measurement has a foreign terminal state')
        entries=[e for e in bank['candidates'] if e['task']==task and e['parameter_key']==row['parameter_key']]
        if (len(entries)!=1 or entries[0]['unit_point']!=row['unit_point']
                or entries[0]['candidate']['mapping_sha256']!=identity['head_sha256']
                or entries[0]['native_paths']!=180*int(task[0])
                or entries[0]['native_repeats_per_image']!=1):
            raise ValueError('Every GP record needs its exact full real native point')
        from behavioral.research.goal32_native_objective import native_provenance
        native_provenance(bank,entries[0],task,row['parameter_key'],stage['objective'])
        endpoint=entries[0]
        if sha(endpoint['endpoint_path'])!=endpoint['endpoint_sha256']:
            raise ValueError('The actual native endpoint bytes changed')
        reference_entries=[e for e in reference['candidates'] if e['task']==task and e['unit_point']==[.5]*6]
        if len(reference_entries)!=1:
            raise ValueError('Exactly one real center reference required')
        native_provenance(reference,reference_entries[0],task,
            reference_entries[0]['parameter_key'],stage['objective'])
        if row['status']=='valid':
            if (row['objective']!=result['objective'] or result.get('independent_observer_replay_passed') is not True
                    or result.get('all_required_mean_groups_predicted') is not True):
                raise ValueError('A valid J needs all original independently replayed behavioral means')
            delta={n:result['choice_metrics']['candidate'][n]-result['choice_metrics']['reference'][n]
                   for n in search.CONSTRAINTS}
            if row['constraints']!=delta:
                raise ValueError('Original separate choice guards changed')
            if (row.get('noise_variance')!=result.get('noise_variance')
                    or result.get('noise_variance') is None and row.get('noise_status')!='unresolved_R1'):
                raise ValueError('Do not turn unresolved R1 uncertainty into measured variance')
    center=[r for r in history['records'] if r['unit_point']==[.5]*6]
    if len(center)!=1 or center[0]['status']!='valid' or any(center[0]['constraints'][n]>1e-12 for n in search.CONSTRAINTS):
        raise ValueError('Fresh center is not a valid objective; stop for cause review')
    return history


def initial_stage(jobs):
    jobs=Path(jobs).resolve();manifest=read(jobs)
    work=WORK/'kaggle_parallel_vision'/manifest['run_id']
    control=read(work/'goal32_native_controller.json')
    if (control['status']!='initial_native_results_scored'
            or any(c.get('status')=='running' for c in control['children'].values())):
        raise ValueError('Initial native controller/scorers are not terminal; no future batch may be prepared')
    preparation=read(work/'preparation.json')
    if preparation['jobs_manifest']!=bind(jobs) or len(manifest['jobs'])!=6:
        raise ValueError('Exact completed six-point initial stage required')
    design=bound(manifest['native_measurement_design'])
    objective=design['bindings']['objective_registration'];bound(objective)
    if preparation['bindings']['objective_registration']!=objective:
        raise ValueError('The initial objective identity changed')
    bank=bound(control['verified_bank']);terminal=bound(control['terminal_state'])
    if (bank['status']!='verified' or bank['jobs_manifest']!=bind(jobs)
            or bank['terminal_state']!=control['terminal_state'] or bank['design']!=manifest['native_measurement_design']
            or terminal['run_id']!=manifest['run_id']
            or any(terminal['jobs'][j['job']]['status']!='COMPLETE'
                   or terminal['jobs'][j['job']]['ref']!=j['kernel_slug']
                   or terminal['jobs'][j['job']]['version_number']!=1 for j in manifest['jobs'])):
        raise ValueError('Initial exact-v1 native banks must be complete and independently verified')
    execution=read(work/'execution_registration.json')
    if (execution['jobs_manifest']!=bind(jobs)
            or execution['native_design']!=manifest['native_measurement_design']):
        raise ValueError('The original execution registration is not bound to this stage')
    for name,digest in execution['source_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError('Frozen initial implementation changed: '+name)
    if execution['objective_registration']!=objective:
        raise ValueError('Initial execution and observer objective differ')
    costs=control.get('costs')
    if not costs or bound(costs).get('all_prior_charges_retained') is not True:
        raise ValueError('Initial actual costs and all carried charges must be preserved')
    return dict(manifest=manifest,manifest_binding=bind(jobs),work=work,design=design,
        objective=objective,bank=control['verified_bank'],terminal=control['terminal_state'],
        costs=costs,preparation=preparation,execution=execution,
        controller=bind(work/'goal32_native_controller.json'))


def clone_portable(source, destination):
    """Reuse complete immutable initial bytes; never copy new repository code."""
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if not destination.is_relative_to(WORK.resolve()) or destination.exists():
        raise ValueError('Only a fresh source view inside project work may be created')
    manifest=read(source/'source_manifest.json');destination.mkdir(parents=True)
    for name,digest in {**manifest['files'],'source_manifest.json':sha(source/'source_manifest.json')}.items():
        if name.startswith('wheelhouse/'):
            continue
        old=(source/name).resolve();new=(destination/name).resolve()
        if not old.is_relative_to(source) or not new.is_relative_to(destination) or sha(old)!=digest:
            raise ValueError('Initial immutable portable source changed or has an unsafe path')
        new.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(old,new)
        except OSError:shutil.copyfile(old,new)
        if sha(old)!=digest or sha(new)!=digest:
            raise ValueError('Reused complete source streams differ')
    return bind(destination/'source_manifest.json')


def replace_notebook_job(body, job):
    tree=ast.parse(body)
    node=next(n for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))
    literal=node.value.args[0].args[0].args[0]
    old_token=ast.get_source_segment(body,literal)
    if old_token is None or body.count(old_token)!=1:
        raise ValueError('One exact encoded notebook job literal required')
    encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
    result=body.replace(old_token,repr(encoded),1);ast.parse(result)
    return result


def check_source(job, stage):
    notebook=Path(job['directory'])/'native_images.ipynb'
    if sha(notebook)!=job['notebook_sha256']:
        raise ValueError('The initial immutable bootstrap notebook changed')
    if sha(job['bundle_path'])!=job['bundle_sha256']:
        raise ValueError('Exact initial source ZIP changed')
    spec=job['bundle_input']
    if (spec['sha256']!=job['bundle_sha256'] or spec['version']!=1 or spec['is_private'] is not True
            or spec['ref'].split('/')[0]!=job['account']):
        raise ValueError('Reuse only that account\'s exact original private v1 source')
    journal=stage['work']/'source_uploads'/(job['job']+'.json')
    saved=read(journal)
    if (saved['status']!='ready_private_v1' or saved['ref']!=spec['ref']
            or saved['version']!=1 or saved['bundle_sha256']!=job['bundle_sha256']):
        raise ValueError('The original account-owned source is not certified ready v1')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        manifest=json.loads(archive.read('source_manifest.json'))
        if set(archive.namelist())!=set(manifest['files'])|{'source_manifest.json'}:
            raise ValueError('Original source ZIP has foreign or missing members')
        for name,digest in manifest['files'].items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                    raise ValueError('Original source member changed')
    return journal


def reserve_preparation_intents(stage, prepared, run):
    """Overlapping single-task/full batches cannot reserve one history twice."""
    intents={task:WORK/'goal32_adaptive_preparation_intents'/(search.fingerprint(dict(
        initial_stage=stage['manifest_binding'],task=task,history=bind(data['history_path'])))+'.json')
        for task,data in prepared.items()}
    with ExitStack() as stack:
        for path in sorted(intents.values()):stack.enter_context(state_lock(path))
        if any(path.exists() for path in intents.values()):
            raise FileExistsError('This terminal task history already has an adaptive preparation; reconcile it first')
        for task,path in intents.items():
            write_json(path,dict(status='preparing_not_submitted',run_id=run,task=task,
                initial_stage=stage['manifest_binding'],terminal_history=bind(prepared[task]['history_path']),
                new_native_jobs=0,goal_complete=False))
    return intents


def build(stamp, initial_jobs, histories, *, points_per_task=3, tasks=TASKS,
          accounts=None, quota=None, seed=0, max_points=24, prior_costs=None, check_only=False):
    cpu,tick=time.process_time(),time.monotonic()
    if not re.fullmatch(r'\d{8}t\d{6}z',stamp) or not tasks or not set(tasks).issubset(TASKS):
        raise ValueError('Fresh UTC timestamp and original task selection required')
    if len(set(tasks))!=len(tasks):raise ValueError('Do not duplicate a task')
    stage=initial_stage(initial_jobs);prepared={};all_jobs=[]
    costs_binding=bind(prior_costs) if prior_costs is not None else stage['costs']
    if bound(costs_binding).get('all_prior_charges_retained') is not True:
        raise ValueError('The carried actual-cost ledger must preserve all prior charges')
    for task in tasks:
        history_path=Path(histories[task]).resolve()
        history=verify_terminal_history(history_path,task,stage)
        if len(history['records'])>3 and prior_costs is None:
            raise ValueError('Later adaptive rounds require their latest explicit carried cost ledger')
        receipt=propose_batch(history,task,points_per_task,seed=seed,max_points=max_points)
        if receipt['status']!='qualified_pending_native_batch':
            return dict(status='needs_review_before_preparation',task=task,proposal_receipt=receipt,
                        new_jobs_prepared=0,new_native_jobs=0,goal_complete=False)
        parents=[j for j in stage['manifest']['jobs'] if j['tasks']==[task]]
        chosen=list(accounts[task]) if accounts and task in accounts else [j['account'] for j in parents[:points_per_task]]
        if len(chosen)!=points_per_task or len(set(chosen))!=len(chosen):
            raise ValueError('One distinct previously certified account is required per point')
        lookup={j['account']:j for j in parents}
        if any(a not in lookup for a in chosen):
            raise ValueError('Another account has no certified copy of this initial private source')
        parents=[lookup[a] for a in chosen]
        original_source=stage['work']/'source_portable'/task
        parent=parents[0];cap_spec=parent['evidence_capsule']
        capsule=load_capsule(original_source/cap_spec['relative_directory'],cap_spec['manifest_sha256'],
            task,parent['expected_checkpoint_sha256'][task])
        plans=[];journals=[]
        for parent,proposal in zip(parents,receipt['proposals']):
            journals.append(check_source(parent,stage))
            spec=deepcopy(parent['joint_intrinsic_design'])
            spec.update(unit_point=proposal['unit_point'],parameter_key=proposal['parameter_key'],method=proposal['kind'])
            plans.append((spec,make_plan(capsule,task,spec)))
        prepared[task]=dict(history=history,history_path=history_path,receipt=receipt,
                            parents=parents,source=original_source,plans=plans,journals=journals)
        all_jobs.extend(parents)
    quota_binding=None
    if quota is not None:
        quota=Path(quota).resolve();quota_values=read(quota)
        for parent in all_jobs:
            q=quota_values[parent['account']]
            age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
            if (q['status']!='available' or q['profile']!=parent['profile'] or q['remaining_hours']<=0
                    or not 0<=age<600):
                raise ValueError('Fresh real quota required; software budget caps are not restored')
        quota_binding=bind(quota)
    future_output=sum((len(plan['batches'])+8)*4*1024**2 for d in prepared.values() for _,plan in d['plans'])
    portable_fallback=sum(sum(p.stat().st_size for p in d['source'].rglob('*') if p.is_file()
                             and '__pycache__' not in p.parts) for d in prepared.values())
    required=future_output+portable_fallback+SAVE_RESERVE+8*1024**2
    storage=dict(required_bytes=required,full_output_forecast_bytes=future_output,
        reused_source_ZIP_new_bytes=0,portable_copy_fallback_bytes=portable_fallback,
        new_code_and_registration_allowance_bytes=8*1024**2,save_reserve_bytes=SAVE_RESERVE)
    free=shutil.disk_usage(WORK).free
    if free<required:raise OSError('All future raw artifacts, source views and save reserve must fit')
    if check_only:
        return dict(status='adaptive_preparation_preflight_only',initial_jobs=stage['manifest_binding'],
            proposals={t:d['receipt'] for t,d in prepared.items()},storage=storage,free_bytes=free,
            new_native_jobs=0,new_jobs_prepared=0,goal_complete=False)
    run='goal32-six-intrinsic-adaptive-'+stamp
    target,work=ROOT/'dist/kaggle_parallel_vision'/run,WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite a prospective adaptive stage')
    intents=reserve_preparation_intents(stage,prepared,run)
    target.mkdir(parents=True);work.mkdir(parents=True)
    design_path=work/'native_measurement_design.json';jobs=[];specs={};reused_sources={}
    for task,data in prepared.items():
        reused_sources[task]=clone_portable(data['source'],work/'source_portable'/task)
        for slot,(parent,proposal,snapshot,(spec,plan),old_journal) in enumerate(zip(data['parents'],
                data['receipt']['proposals'],data['receipt']['snapshots'],data['plans'],data['journals'])):
            index=len(data['history']['records'])+slot;name=f'wang-g32a-{task[0]}c-p{index}'
            directory=target/name;directory.mkdir()
            history_path=work/'histories'/task/f'pending_{slot:02d}.json';write_json(history_path,snapshot)
            job=deepcopy(parent)
            job.pop('notebook_sha256',None)
            job.update(job=name,directory=str(directory),run_id=run,
                kernel_slug=parent['account']+'/'+name+'-'+stamp,
                stage='research_goal32_six_intrinsic_actual_native_adaptive',
                operation='finite_pending_batch_from_actual_native_GP_objectives',
                native_plan=plan,changed_parameters=proposal['parameters'],joint_intrinsic_design=spec,
                GP_evaluation_key=proposal['evaluation_key'],GP_pending_record_id=snapshot['records'][-1]['id'],
                GP_history_identity_sha256=snapshot['identity_sha256'],GP_support_sha256=snapshot['identity']['support_sha256'],
                adaptive_initial_stage=stage['manifest_binding'],adaptive_input_history=bind(data['history_path']))
            # Source ZIP path, hash, input filename, account-owned source ref,
            # baseline anchor, fixtures, frozen SNN/head and readout stay exact.
            previous_nb=read(Path(parent['directory'])/'native_images.ipynb')
            previous_nb['cells'][1]['source']=replace_notebook_job(previous_nb['cells'][1]['source'],job)
            previous_nb['cells'][0]['source']='# Goal32 adaptive actual-native point\nExact initial immutable source reused; GP predictions are proposals only. Full R1 bank, not final R10.'
            notebook=directory/'native_images.ipynb';write_json(notebook,previous_nb);job['notebook_sha256']=sha(notebook)
            metadata=read(Path(parent['directory'])/'kernel-metadata.json')
            metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=notebook.name)
            write_json(directory/'kernel-metadata.json',metadata);write_json(directory/'job-spec.json',job)
            journal=work/'source_uploads'/(name+'.json');journal.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(old_journal,journal)
            if sha(journal)!=sha(old_journal):raise ValueError('Exact original private source receipt changed')
            jobs.append(job);specs[name]=spec
    bindings=dict(stage['design']['bindings'],objective_registration=stage['objective'],
        initial_stage=stage['manifest_binding'],initial_verified_bank=stage['bank'],
        initial_controller=stage['controller'],prior_actual_costs=costs_binding,quota=quota_binding)
    design=dict(schema='prospective_goal32_six_intrinsic_adaptive_native_measurements_v1',
        status='prepared_before_any_new_native_measurement',recorded_at=datetime.now(timezone.utc).isoformat(),
        run_id=run,jobs=specs,bindings=bindings,dispatch_policy=deepcopy(DISPATCH_POLICY),
        histories={t:bind(d['history_path']) for t,d in prepared.items()},
        reserved_histories={t:bind(work/'histories'/t/f'pending_{points_per_task-1:02d}.json') for t in prepared},
        proposal_receipts={t:d['receipt'] for t,d in prepared.items()},
        reference_bank=stage['bank'],source_manifest_views=reused_sources,
        source_sha256=dict(stage['design']['source_sha256'],
            **{str(Path(__file__).relative_to(ROOT)).replace('\\','/'):sha(__file__)}),
        exact_initial_source_reused=True,new_source_uploads=0,
        new_SNN_training=False,new_connector_training=False,raw_human_upload=False,
        planned_new_native_paths=sum(180*int(j['tasks'][0][0]) for j in jobs),
        native_repeats_per_image=1,final_R10_confirmation=False,best_replaced=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(design_path,design)
    manifest_path=target/'jobs_manifest.json'
    write_json(manifest_path,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=stage['manifest']['round_id'],
        stage=jobs[0]['stage'],native_measurement_design=bind(design_path),jobs=jobs))
    state_path=work/'deployment.json'
    write_json(state_path,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest_path),
        status='prepared_not_submitted',jobs={j['job']:dict(ref=j['kernel_slug'],account=j['account'],profile=j['profile'],
            status='PREPARED_NOT_SUBMITTED',version_number=None) for j in jobs}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest_path),state=str(state_path),
        native_measurement_design=bind(design_path),bindings=bindings,storage=storage,
        free_before_bytes=free,free_after_bytes=shutil.disk_usage(work).free,
        reused_private_sources={j['job']:dict(bundle_path=j['bundle_path'],bundle_sha256=j['bundle_sha256'],
            bundle_input=j['bundle_input']) for j in jobs},
        input_weight_backup_root=stage['preparation']['input_weight_backup_root'],
        requires_adaptive_controller_reference_bank_and_history_reuse=True,
        existing_initial_API_job_count_compatible=len(jobs)==6,
        required_reference_bank=stage['bank'],new_source_uploads=0,new_native_jobs=0,
        prepared_jobs=len(jobs),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result)
    for task,intent in intents.items():
        write_json(intent,dict(status='prepared_not_submitted',run_id=run,task=task,
            jobs_manifest=bind(manifest_path),native_measurement_design=bind(design_path),
            new_native_jobs=0,goal_complete=False))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',required=True)
    parser.add_argument('--initial-jobs',type=Path,required=True)
    parser.add_argument('--history-3class',type=Path)
    parser.add_argument('--history-4class',type=Path)
    parser.add_argument('--tasks',choices=TASKS,nargs='+',default=list(TASKS))
    parser.add_argument('--points-per-task',type=int,default=3)
    parser.add_argument('--accounts-3class',help='Comma-separated subset of its three original certified accounts')
    parser.add_argument('--accounts-4class',help='Comma-separated subset of its three original certified accounts')
    parser.add_argument('--quota',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--max-points',type=int,default=24,help='Finite useful round allowance; not a project time cap')
    parser.add_argument('--prior-costs',type=Path,help='Required latest append-only cost ledger after the first adaptive round')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    history_paths={'3class':args.history_3class,'4class':args.history_4class}
    if any(history_paths[t] is None for t in args.tasks):parser.error('Supply the real terminal history for every selected task')
    accounts={t:getattr(args,'accounts_'+t).split(',') for t in args.tasks if getattr(args,'accounts_'+t)}
    result=build(args.stamp,args.initial_jobs,history_paths,points_per_task=args.points_per_task,tasks=args.tasks,
        accounts=accounts,quota=args.quota,seed=args.seed,max_points=args.max_points,
        prior_costs=args.prior_costs,check_only=args.check_only)
    print(json.dumps(result))
