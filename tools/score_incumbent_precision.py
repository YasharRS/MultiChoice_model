"""OwnTRAIN observation fitting for the explicitly new native event-variance bank.

The legacy parser is used only for its original reference/parent. New physical
paths have their own complete provenance checks. No held human outcomes, new
neural simulation, acquisition, or best-model promotion occurs here.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import sys
import time
import zipfile
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from behavioral.research.goal32_native_objective import (
    bind, read, bound, sha, joint_from_raw, calibrate_and_verify, choice_gate)
from behavioral.research.class_shared_coupling_objective import REQUIRED_SOURCES as PRIOR_SOURCES
from behavioral.research.incumbent_precision_contract import BANK_SCHEMA, SOURCE_CONTRACT
from behavioral.research.incumbent_precision_plan import load_capsule, reconstruct_plan, DATA_PHASE, NATIVE_SEED
from behavioral.research.incumbent_precision_validation import validate_rows
from behavioral.research.population_gain_fit import metrics, GUARDS
from behavioral.pilot.observation import make_native
from bridge.class_shared_coupling_capsule import mapping_identity
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.score_goal33_native_point import reference_identity, reuse_reference

SCHEMA = 'goal34_incumbent_precision_ownTRAIN_objective_registration_v1'
RESULT_SCHEMA = 'goal34_incumbent_precision_actual_native_ownTRAIN_objective_v1'
REQUIRED_SOURCES = tuple(dict.fromkeys((*PRIOR_SOURCES, *SOURCE_CONTRACT,
    'tools/score_incumbent_precision.py', 'tools/score_goal33_native_point.py')))
COMMON = ('protocol','stimulus_preparation','confidence_families','objective_formula',
          'choice_guards','nonworse_tolerance','attempt_watchdogs_seconds','max_nfev')


def require(value, message):
    if not value: raise ValueError(message)


def constraint_deltas(candidate, reference, tolerance=1e-12):
    require(set(candidate)==set(reference)==set(GUARDS), 'All five separate choice metrics required')
    values = {n: float(candidate[n]-reference[n]-tolerance) for n in GUARDS}
    require(all(math.isfinite(v) for v in values.values()), 'Nonfinite deltas are not measurements')
    return values


def registration_inputs(path, task):
    reg=read(path); prior=bound(reg['prior_objective']); physical=bound(reg['precision_registration'])
    require(reg.get('schema')==SCHEMA and reg.get('context')=='source_0'
        and reg.get('held_outcomes_used') is False
        and reg.get('max_fit_processes')==2 and reg.get('threads_per_process')==1
        and reg.get('worker_watchdog_seconds')==1200.
        and reg.get('feasibility_reference')=='original_cached_reference'
        and reg.get('parent_comparison')=='separate_diagnostic_not_new_feasibility'
        and reg.get('nonworse_tolerance')==1e-12 and reg.get('choice_guards')==list(GUARDS)
        and all(reg[n]==prior[n] for n in COMMON),
        'Original J, observers, guards and prospective source0 scope must remain unchanged')
    require(physical.get('schema')=='goal34_registered_fixed_incumbent_precision_interaction'
        and physical['shared_objective']==reg['prior_objective']
        and physical['original_J_and_five_choice_guards_unchanged'] is True,
        'Registered distinct physical intervention required')
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256']),
        'Register native, observer, replay, scorer and provenance sources')
    for name,digest in reg['source_sha256'].items():
        require(sha(ROOT/name)==digest, 'Registered source changed: '+name)
    design=bound(reg['native_design'])
    require(design['registration']==reg['precision_registration'], 'Executed physical design ownership differs')
    for spec in physical['tasks'].values(): bound(spec['parent_measurement'])
    require(task in physical['tasks'], 'Unregistered task')
    return reg,physical,design


def replay_anchor(proof, anchor, name):
    require(proof.get('status')=='verified' and proof.get('anchor_sha256')==anchor['sha256']
        and proof.get('checks',{}).get('passed') is True
        and proof['checks'].get('checks') and all(v is True for v in proof['checks']['checks'].values())
        and proof.get('source_ref')==anchor['ref'] and proof.get('source_version')==1==anchor['version']
        and proof.get('source_batch')==anchor['batch']
        and proof.get('technical_anchor_not_a_scored_new_trial') is True,
        'Independent '+name+' actual input/count/raster replay required')


def frozen_input_family(capsule, physical, task):
    spec=physical['tasks'][task]; template=bound(spec['template_manifest'])
    expected=dict(template, parameters=spec['frozen_input_parameters'])
    expected['mapping_sha256']=mapping_identity(expected)
    require(capsule.manifest==expected, 'Frozen current connector, q95, clock or input parameters changed')
    require(capsule.manifest['parent']['circuit']==spec['circuit'], 'Frozen incumbent intrinsic circuit changed')


def load_native_entry(bank_path, registration, task, parameter_key, stimuli, policy):
    reg,physical,design=registration_inputs(registration,task); bank=read(bank_path)
    require(bank.get('schema')==BANK_SCHEMA and bank.get('status')=='verified',
        'Complete independently verified NEW event-variance bank required')
    require(bank['design']==reg['native_design'], 'Unregistered physical measurement design')
    manifest=bound(bank['jobs_manifest']); terminal=bound(bank['terminal_state'])
    require(manifest['run_id']==terminal['run_id'] and manifest['native_measurement_design']==bank['design'],
        'Actual terminal native run differs')
    expected={n:reg['source_sha256'][n] for n in SOURCE_CONTRACT}
    require(bank['collector_source_sha256']==expected, 'Independent physical source contract differs')
    jobs={j['job']:j for j in manifest['jobs']}; proofs={p['job']:p for p in bank['jobs']}
    require(len(jobs)==len(manifest['jobs'])==4 and len(proofs)==len(bank['jobs'])==4
        and set(jobs)==set(proofs)==set(design['jobs'])
        and all(p['status']=='verified' for p in proofs.values()), 'Every registered arm needs one complete proof')
    entries=[e for e in bank['candidates'] if e['task']==task and e['parameter_key']==parameter_key]
    require(len(entries)==1, 'Exactly one owned physical point required')
    entry=entries[0]; job=jobs[entry['job']]; proof=proofs[entry['job']]; saved=terminal['jobs'][entry['job']]
    require(saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug']
        and job['tasks']==[task] and job['expected_version_number']==1
        and job.get('incumbent_precision_v34') is True
        and job['incumbent_precision_design']==design['jobs'][job['job']]
        and job.get('connector_weights_changed') is False and job.get('human_data_uploaded') is False,
        'Actual private exact-v1 physical arm ownership differs')
    replay_anchor(proof['fixed_parent_anchor'],job['parent_anchor'],'fixed-parent')
    replay_anchor(proof['current_input_anchor'],job['precision_input_anchor'],'current-input a1')
    require(proof['old_anchor']['status']=='verified' and proof['old_anchor']['actual_spike_checks']['passed']
        and proof['parallel']['status']=='verified' and len(set(proof['parallel']['physical_pci']))==2,
        'Original native replay and independent concurrent CUDA devices required')
    inv=bound(proof['inventory']); run=Path(bank['terminal_state']['path']).parent
    require(Path(proof['inventory']['path']).resolve()==(run/'artifact_inventory'/(job['job']+'.json')).resolve()
        and inv.get('schema')=='vision_artifact_inventory_v1' and inv.get('backup_complete') is True
        and inv['version_number']==1 and inv['ref']==job['kernel_slug'] and inv['job']==job['job']
        and inv['account']==job['account'] and inv['files']
        and all(f['backup_status'] in ('downloaded','verified') for f in inv['files'])
        and proof['published_files']==len(inv['files']), 'Preserve every exact-version published file first')
    require(sha(job['bundle_path'])==job['bundle_sha256'], 'Actual source capsule changed')
    with zipfile.ZipFile(job['bundle_path']) as source:
        sm=json.loads(source.read('source_manifest.json'))
        require(set(source.namelist())==set(sm['files'])|{'source_manifest.json'}
            and len(source.namelist())==len(set(source.namelist())), 'Foreign/duplicate source payload')
        require(not any(sm.get(n) for n in ('contains_human_data','human_outcomes_included',
            'contains_vision_weights','human_response_targets_included','raw_human_records_included')),
            'Forbidden raw human/credential/weight payload')
        for name,digest in expected.items():
            require(sm['files'].get(name)==digest
                and hashlib.sha256(source.read(name)).hexdigest()==digest, 'Actual numerical source differs: '+name)
    capspec=job['evidence_capsule']
    capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,capspec['manifest_sha256'],task,
        job['expected_checkpoint_sha256'][task])
    frozen_input_family(capsule,physical,task); plan=reconstruct_plan(job,capsule); n=180*int(task[0])
    require(entry['coupling_point']==plan['point'] and entry['candidate']==plan['candidates'][0]
        and entry['parameters']==plan['point']['parameters'] and entry['native_paths']==n
        and entry['image_indices']==list(range(n)) and entry['native_repeats_per_image']==1
        and entry['sensory_event_precision_changed'] is True and entry['connector_weights_changed'] is False
        and entry['intrinsic_parameters_changed'] is False and entry['full_presented_stimulus_coverage'] is True
        and entry['final_R10_confirmation'] is False and job['decision_readout']==policy,
        'Full-R1 actual sensory variance identity or frozen readout changed')
    endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']); bound_path=bind(endpoint['path'])
    require(bound_path==endpoint, 'Actual endpoint bytes changed')
    samples={s['index']:s for s in stimuli}; require(set(samples)==set(range(n)), 'Full stimulus identity required')
    rows=[]
    with Path(endpoint['path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line); i=row['index']; path=row['physical_native_path']
            require(type(row['choice']) is int and type(row['tie']) is bool and type(row['timeout']) is bool
                and i in samples and all(row[n]==samples[i][n] for n in ('source_id','label','noise_level'))
                and path['ref']==job['kernel_slug'] and row['phase']==DATA_PHASE,
                'Actual source/image/noise/physical identity differs')
            if row['choice']>=0:
                require(0<=row['choice']<int(task[0]) and not row['tie'] and not row['timeout']
                    and all(row[n] is not None and math.isfinite(row[n]) and row[n]>=0 for n in ('L_s','gap_hz')),
                    'Unique choices need actual finite latency and gap')
            else:
                require(row['choice']==-1 and bool(row['tie'])!=bool(row['timeout']),
                    'Ties and omissions must remain distinct actual outcomes')
            rows.append(row)
    validate_rows(rows,plan,policy)
    return bank,entry,rows,endpoint,capsule,job


def prepare(registration,bank_path,reference_bank_path,task,parameter_key):
    reg,physical,_=registration_inputs(registration,task); shared=bound(reg['prior_objective'])
    require(bind(reference_bank_path)==shared['reference_bank'], 'Original paired reference required')
    from tools.score_goal33_native_point import prepare as reference_prepare
    from behavioral.research.joint_intrinsic_domain import key
    d=reference_prepare(shared['prior_Ax_objective']['path'],reference_bank_path,reference_bank_path,
        task,key(task,'source_0',[.5]*6))
    identity=reference_identity(d,task,shared['prior_Ax_objective']['path'])
    prior=bound(shared['prior_Ax_objective']); prep=bound(prior['stimulus_preparation'])
    stimuli=bound(prep['tasks'][task]['stimulus_plan'])['stimuli']
    bank,entry,allrows,endpoint,capsule,job=load_native_entry(bank_path,registration,task,parameter_key,
        stimuli,shared['readout_policies'][task])
    sources=set(d['fold']['train_ids']); rows=[r for r in allrows if r['source_id'] in sources]
    require(capsule.manifest['TRAIN_signature']==d['fold']['train_signature']
        and len(rows)*20==len(d['train']), 'Original ownTRAIN support changed')
    def streams(values):return {r['index']:tuple(r[n] for n in ('source_id','label','noise_level','slot','repeat','native_seed')) for r in values}
    require(streams(rows)==streams(d['reference']), 'Original native paired streams differ')
    parent_binding=physical['tasks'][task]['parent_measurement']; parent=bound(parent_binding)
    if task=='3class':
        parent_data=reference_prepare(parent['registration']['path'],parent['native_bank']['path'],
            parent['reference_bank']['path'],task,parent['parameter_key'])
    else:
        from tools.score_class_shared_coupling import prepare as parent_prepare
        parent_data=parent_prepare(parent['registration']['path'],parent['native_bank']['path'],
            parent['reference_bank']['path'],task,parent['parameter_key'])
    require(parent['status']=='valid' and parent['held_human_outcomes_read'] is False
        and parent_data['fold']==d['fold'] and streams(parent_data['rows'])==streams(rows)
        and parent['choice_metrics']==parent_data['models'], 'Fixed incumbent measurement/ownTRAIN support differs')
    candidate=metrics(d['target'].matrix,make_native(rows,int(task[0])).matrix,int(task[0]))
    models=dict(candidate=candidate,reference=d['models']['reference'])
    d.update(reg=dict(d['reg'],**reg),rows=rows,entry=entry,endpoint=endpoint,bank=bank,job=job,
        models=models,gate=choice_gate(candidate,models['reference'],entry['readout_eligible'] and d['gate']['controls_eligible']),
        reference_cache_identity=identity,parent_measurement=parent_binding,parent=parent,
        parent_choice_metrics=parent_data['models']['candidate'])
    return d


def score(registration,bank,reference_bank,task,parameter_key,output,reference_cache):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve all existing/live attempts; never duplicate')
    output.mkdir(parents=True); cpu,tick=time.process_time(),time.monotonic()
    record=dict(schema=RESULT_SCHEMA,status='starting',task=task,context='source_0',parameter_key=parameter_key,
        registration=bind(registration),native_bank=bind(bank),reference_bank=bind(reference_bank),
        actual_native_objective=True,objective=None,noise_variance=None,constraint_noise_variances=None,
        noise_variance_status='unresolved_single_actual_repeat_not_zero_variance',
        score_is_surrogate_prediction=False,held_human_outcomes_read=False,new_native_paths=0,
        human_fit_accepted=False,goal_complete=False,best_promoted=False)
    control=dict(status='running',pid=os.getpid(),command=sys.argv,started_at=datetime.now(timezone.utc).isoformat())
    def progress(value):
        if time.monotonic()-tick>1200.:raise TimeoutError('Operational scorer watchdog')
        item=dict(value,task=task,parameter_key=parameter_key,pid=os.getpid(),elapsed_seconds=time.monotonic()-tick)
        write_json(output/'progress.json',item); print('GOAL34_PRECISION_OBJECTIVE '+json.dumps(item),flush=True)
    with state_lock(output/'controller.json'):
        write_json(output/'controller.json',control)
        try:
            d=prepare(registration,bank,reference_bank,task,parameter_key); reg,fold,train=d['reg'],d['fold'],d['train']
            costs_path=reg['native_costs_to_bind_at_fit']; costs=read(costs_path)
            require(costs.get('schema')=='goal34_native_precision_append_only_costs_v1'
                and costs.get('status')=='native_bank_verified'
                and costs.get('verified_bank')==bind(bank) and costs.get('jobs_manifest')==d['bank']['jobs_manifest']
                and costs.get('terminal_state')==d['bank']['terminal_state']
                and costs.get('all_prior_charges_retained') is True
                and costs.get('new_charge_is_this_block_only') is True and costs.get('prior_costs'),
                'Completed native preservation/cost ledger required before fitting')
            record.update(native_costs=bind(costs_path),parameters=d['entry']['parameters'],
                actual_output_head_sha256=d['entry']['candidate']['mapping_sha256'],
                human_supervised_connector=d['entry']['human_supervised_connector'],
                original_TRAIN_signature=fold['train_signature'],human_TRAIN_rows=len(train),
                full_presented_native_images=180*int(task[0]),ownTRAIN_native_paths=len(d['rows']),
                reference_endpoint=d['reference_endpoint'],candidate_endpoint=d['endpoint'],
                original_TRAIN_margins=fold['human_human_margins'],choice_metrics=d['models'],
                choice_guards=d['gate']['guards'],native_controls_eligible=d['gate']['controls_eligible'],
                choice_guard_deltas=constraint_deltas(d['models']['candidate'],d['models']['reference']),
                choice_feasible=bool(d['gate']['eligible']),parent_measurement=d['parent_measurement'],
                parent_choice_metrics=d['parent_choice_metrics'],
                candidate_minus_parent_choice_deltas=constraint_deltas(d['models']['candidate'],d['parent_choice_metrics']),
                parent_comparison_changes_original_feasibility=False)
            write_json(output/'ownTRAIN_choices.json',dict(metrics=d['models'],gate=d['gate'],
                parent_choice_metrics=d['parent_choice_metrics'],human_response_matrix=d['target'].matrix.tolist(),
                original_TRAIN_signature=fold['train_signature'],held_outcomes_read=False))
            from tools.summarize_pooled_human_fit import learn_noimage,predict_noimage,metrics_for_prediction
            mapping=learn_noimage(train,int(task[0])); null=metrics_for_prediction(d['target'],predict_noimage(mapping,[g[0] for g in d['target'].groups]))
            record['noimage']=dict(TRAIN_noise_only_fitted_control=True,raw=null,
                objective=joint_from_raw(null,fold['human_human_margins']),not_a_held_control_score=True)
            if not d['gate']['controls_eligible']:
                record.update(status='native_control_infeasible',reason='native_controls_ineligible_scientific_not_retryable',
                    observer_fits_started=False,reference_observer_reused=False)
            else:
                reference,cache_binding=reuse_reference(reference_cache,d['reference_cache_identity'])
                record.update(reference_observer_reused=True,reference_observer_cache=cache_binding)
                candidate=calibrate_and_verify(train,d['rows'],task,fold,output/'observers/candidate',reg,progress)
                objective,ref=candidate['objective'],reference['objective']; parent=d['parent']
                require(parent.get('independent_observer_replay_passed') is True and parent.get('objective_details',{}).get('status')=='valid_complete_means',
                    'Original incumbent observer certificate required')
                raw=objective['raw']; parent_raw=parent['objective_details']['raw']
                record.update(status='valid' if d['gate']['eligible'] else 'measured_infeasible',
                    objective=objective['total'],objective_details=objective,matched_reference_objective=ref,
                    candidate_minus_reference_J=objective['total']-ref['total'],
                    fixed_parent_objective=parent['objective_details'],candidate_minus_parent_J=objective['total']-parent['objective'],
                    candidate_minus_parent_endpoint_errors={n:raw[n]-parent_raw[n] for n in raw},
                    relative_J_improvement_vs_parent=(parent['objective']-objective['total'])/parent['objective'],
                    primary_confidence=reg['confidence_families'][task],candidate_calibration=candidate['result'],
                    reference_calibration=reference['result'],observer_fits_started=True,
                    independent_observer_replay_passed=True,all_required_mean_groups_predicted=True)
            record['source_sha256']=reg['source_sha256']
        except Exception as exc:
            import traceback
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            record.update(status='invalid',objective=None,error=type(exc).__name__+': '+str(exc),failure_is_not_a_valid_J=True)
        record.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            completed_at=datetime.now(timezone.utc).isoformat(),costs_are_additive_new_attempt_only=True,prior_costs_not_reset=True)
        write_json(output/'result.json',record)
        control.update(status='terminal_'+record['status'],result=bind(output/'result.json'),completed_at=record['completed_at'])
        write_json(output/'controller.json',control)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','bank','reference-bank','output','reference-cache'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--parameter-key',required=True)
    a=p.parse_args();r=score(a.registration,a.bank,a.reference_bank,a.task,a.parameter_key,a.output,a.reference_cache)
    print(json.dumps({n:r.get(n) for n in ('status','task','parameter_key','objective','choice_guard_deltas')}))
    raise SystemExit(1 if r['status']=='invalid' else 0)
