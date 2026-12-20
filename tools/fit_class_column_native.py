"""OwnTRAIN scoring of the separate Goal35 five-point K3 pilot at actual R3.

This scope adapter keeps the original objective and matched M1/time observers.
It never treats pilot R3 as full-TRAIN R1, consumes held outcomes, runs a neural
simulation, promotes an incumbent, or makes an adaptive request. Registration
is frozen before reading human response values.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.observation import make_native
from behavioral.research.class_column_contract import BANK_SCHEMA, SOURCE_CONTRACT
from behavioral.research.class_column_plan import DATA_PHASE
from behavioral.research.goal32_native_objective import (
    bind, bound, read, sha, own_rows, calibrate_and_verify, choice_gate)
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import metrics, GUARDS
from tools.kaggle_parallel_vision import write_json, state_lock

SCHEMA = 'goal35_K3_class_column_matched_pilot_R3_objective_registration_v1'
RESULT_SCHEMA = 'goal35_K3_class_column_actual_pilot_R3_ownTRAIN_result_v1'
PROPOSAL = ROOT/'research/GOAL35_K3_CLASS_COLUMN_NATIVE_PROPOSAL_20261105.json'
ORIGINAL = ROOT/'research/GOAL34_INCUMBENT_PRECISION_OBJECTIVE_20261105.json'
THREAD_SOURCES = (
    'behavioral/research/goal32_native_objective.py',
    'behavioral/research/pooled_protocol.py', 'behavioral/research/pooled_observation.py',
    'behavioral/pilot/observation.py', 'behavioral/research/population_gain_fit.py',
    'behavioral/research/nmda_charge_reporting.py',
    'behavioral/research/mean_confidence_transfer.py',
    'behavioral/research/wang_bo_observation.py',
    'tools/review_nmda_charge_observers.py', 'tools/review_mean_confidence_transfer.py',
    'tools/review_locked_pooled_means.py', 'tools/review_human_bridge_observers.py',
    'tools/cpu_fit_slots.py', 'tools/fit_class_column_native.py')


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def paired_streams(rows):
    """Candidate batch IDs differ; all original physical seed/slot streams must match."""
    result = {}
    for row in rows:
        identity = (row['index'], row['repeat'])
        require(identity not in result, 'Duplicate image/repeat is not an extra native repetition')
        result[identity] = tuple(row[n] for n in ('source_id', 'label', 'noise_level', 'slot', 'native_seed'))
    return result


def check_rows(rows, selection):
    samples = {r['index']: r for r in selection['rows']}
    require(len(samples) == 150 and len(rows) == 450, 'Actual paired150-image R3 pilot required')
    seen = paired_streams(rows)
    require(set(seen) == {(i, r) for i in samples for r in range(3)},
            'Every pilot image needs three ACTUAL repeats')
    physical = set()
    for row in rows:
        sample = samples[row['index']]
        require(all(row[n] == sample[n] for n in ('source_id', 'label', 'noise_level'))
            and row['phase'] == DATA_PHASE, 'Native image/class/noise alignment differs')
        require(type(row['choice']) is int and type(row['tie']) is bool and type(row['timeout']) is bool,
                'Native decision flags must be explicit')
        if row['choice'] >= 0:
            require(row['choice'] < 3 and not row['tie'] and not row['timeout']
                and all(row[n] is not None and math.isfinite(row[n]) and row[n] >= 0
                        for n in ('L_s', 'gap_hz')), 'Unique decisions need actual latency/gap')
        else:
            require(row['choice'] == -1 and row['tie'] != row['timeout'],
                    'Ties and omissions stay distinct with no invented decision')
        p = row['physical_native_path']
        path = tuple(p[n] for n in ('ref', 'version', 'batch', 'slot', 'seed'))
        require(path not in physical and p['version'] == 1 and p['slot'] == row['slot']
            and p['seed'] == row['native_seed'], 'Actual physical path duplicated or changed')
        physical.add(path)
    return seen


def native_inputs(bank_path):
    """Metadata/endpoint checks only: this function never loads a human table."""
    bank = read(bank_path)
    require(bank.get('schema') == BANK_SCHEMA and bank.get('status') == 'verified'
        and bank.get('native_data_paths') == 2250 and bank.get('held_human_outcomes_read') is False
        and bank.get('raw_human_rows_read') == 0, 'Independently verified actual five-point R3 bank required')
    design = bound(bank['design']); manifest = bound(bank['jobs_manifest']); terminal = bound(bank['terminal_state'])
    require(manifest['native_measurement_design'] == bank['design']
        and manifest['run_id'] == terminal['run_id'] == design['run_id'], 'Native run/design ownership changed')
    require(bank['authority_bindings'] == design['bindings']
        and design['bindings']['proposal'] == bind(PROPOSAL), 'Prospective family authority differs')
    proposal = bound(design['bindings']['proposal'])
    require(proposal['schema'] == 'prospective_goal35_K3_class_column_native_credit_spec_v1',
            'Separate two-DoF registered proposal required')
    membership = bound(bank['ownTRAIN_membership'])
    jobs = manifest['jobs']; proofs = {p['job']: p for p in bank['jobs']}
    require(len(jobs) == len(proofs) == 3 and set(proofs) == {j['job'] for j in jobs},
            'All three submitted repeat shards need independent proof')
    selection = jobs[0]['native_plan']['pilot_selection']
    require(all(j['native_plan']['pilot_selection'] == selection for j in jobs), 'Shard pilot tables differ')
    require(selection['table_sha256'] == hashlib.sha256(json.dumps(selection['rows'], sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest(), 'Pilot metadata table changed')
    require(selection['human_outcomes_used'] is False and selection['held_human_outcomes_used'] is False
        and len(selection['selected_source_ids']) == 30 and selection['five_inner_blocks'] == 5
        and membership['status'] == 'verified' and membership['human_outcome_files_opened'] is False,
        'Original outcome-free pilot membership proof required')
    expected = {n: design['source_sha256'][n] for n in SOURCE_CONTRACT}
    require(bank['collector_source_sha256'] == expected, 'Frozen native executor/collector contract differs')
    for job in jobs:
        saved = terminal['jobs'][job['job']]; proof = proofs[job['job']]
        inv = bound(proof['inventory'])
        require(saved['status'] == 'COMPLETE' and saved['version_number'] == 1
            and saved['ref'] == job['kernel_slug'] and proof['status'] == 'verified'
            and inv.get('backup_complete') is True and inv['ref'] == job['kernel_slug']
            and inv['version_number'] == 1 and inv['job'] == job['job']
            and all(f['backup_status'] in ('downloaded', 'verified') for f in inv['files']),
            'Every available exact-version artifact must be preserved')
    entries = {e['point_name']: e for e in bank['candidates']}
    require(set(entries) == {p['name'] for p in proposal['initial_native_design']['points']}
        and len(entries) == len(bank['candidates']) == 5, 'Exact five prospective points required')
    rows = {}
    for name, entry in entries.items():
        require(entry['task'] == '3class' and entry['context'] == 'source_0'
            and entry['native_paths'] == 450 and entry['native_repeats_per_image'] == 3
            and entry['full_presented_stimulus_coverage'] is False
            and entry['final_R10_confirmation'] is False, 'Pilot fidelity must not become full-coverage R10')
        spec = dict(path=entry['endpoint_path'], sha256=entry['endpoint_sha256'])
        require(bind(spec['path']) == spec, 'Actual native endpoint bytes changed')
        with Path(spec['path']).open(encoding='utf-8') as stream:
            values = [json.loads(line) for line in stream]
        require(all(row['candidate'] == entry['candidate']['id'] for row in values),
                'A point cannot borrow another mapping\'s native rows')
        check_rows(values, selection)
        rows[name] = values
    require(all(paired_streams(v) == paired_streams(rows['center']) for v in rows.values()),
            'Competing settings must use the same image/repeat/slot/seed streams')
    return bank, proposal, selection, entries, rows


def register(bank_path, native_costs, output):
    output = Path(output).resolve()
    require(not output.exists(), 'Never overwrite a registered scorer design')
    bank, proposal, selection, entries, _ = native_inputs(bank_path)
    original = read(ORIGINAL)
    require(original['confidence_families']['3class'] == 'M1'
        and original['choice_guards'] == list(GUARDS) and original['nonworse_tolerance'] == 1e-12,
        'Original objective/observer/guard contract changed')
    for name in THREAD_SOURCES:
        if name != 'tools/fit_class_column_native.py':
            require(sha(ROOT/name) == original['source_sha256'][name], 'Original observer source differs: '+name)
    costs = read(native_costs)
    require(costs.get('verified_bank') == bind(bank_path)
        and costs.get('all_prior_charges_retained') is True
        and costs.get('new_charge_is_this_block_only') is True, 'Native append-only cost ledger required')
    reg = dict(schema=SCHEMA, status='registered_before_human_response_access', recorded_at=now(),
        proposal=bind(PROPOSAL), original_observer_contract=bind(ORIGINAL), native_bank=bind(bank_path),
        native_costs=bind(native_costs), protocol=original['protocol'],
        stimulus_preparation=original['stimulus_preparation'],
        confidence_families={'3class':'M1'}, attempt_watchdogs_seconds=original['attempt_watchdogs_seconds'],
        max_nfev=original['max_nfev'], worker_watchdog_seconds=1200.,
        max_fit_processes=2, threads_per_process=1,
        objective_formula=original['objective_formula'], choice_guards=list(GUARDS), nonworse_tolerance=1e-12,
        baseline='fresh_matched_center_pilot_R3', sources=selection['selected_source_ids'],
        pilot_table_sha256=selection['table_sha256'],
        block_win_definition='strict reduction of original normalized choice component; all five block guard deltas also reported',
        source_sha256={n:sha(ROOT/n) for n in THREAD_SOURCES},
        held_human_outcomes_read=False, full_TRAIN_R1_reused_as_pilot_reference=False,
        best_promoted=False, human_fit_accepted=False, goal_complete=False)
    write_json(output, reg)
    return reg


def choice_reviews(train, rows, selection, fold):
    target = make_target(train, 3, norms=fold['norms'])
    measured = {n:metrics(target.matrix, make_native(rr, 3).matrix, 3) for n,rr in rows.items()}
    center = measured['center']; margin = fold['human_human_margins']
    component = lambda value: .5*(value['choice_jsd']/margin['choice_jsd']+value['accuracy_mae']/margin['accuracy'])
    blocks = {n:[] for n in rows}
    for block in range(5):
        sources = {r['source_id'] for r in selection['rows'] if r['inner_source_block'] == block}
        human = [r for r in train if r['source_id'] in sources]
        expected = make_target(human, 3, norms=fold['norms'])
        current = {n:metrics(expected.matrix, make_native([r for r in rr if r['source_id'] in sources],3).matrix,3)
                   for n,rr in rows.items()}
        for name,value in current.items():
            gate = choice_gate(value, current['center'], True)
            blocks[name].append(dict(block=block, metrics=value, center=current['center'],
                choice_component=component(value), center_choice_component=component(current['center']),
                choice_component_win=bool(component(value)<component(current['center'])-1e-12),
                choice_guards=gate['guards'], all_block_guards_nonworse=gate['eligible']))
    return dict(metrics=measured, center=center, blocks=blocks,
        components={n:component(value) for n,value in measured.items()},
        human_response_matrix=target.matrix.tolist(), groups=[list(x) for x in target.groups])


def score(registration, output):
    output = Path(output).resolve()
    require(not output.exists(), 'Never duplicate a live/terminal fitting attempt')
    reg = read(registration)
    require(reg['schema'] == SCHEMA and reg['baseline'] == 'fresh_matched_center_pilot_R3'
        and reg['confidence_families'] == {'3class':'M1'}, 'Registered pilot objective/observer scope required')
    for name,digest in reg['source_sha256'].items():
        require(sha(ROOT/name) == digest, 'Frozen scorer source changed: '+name)
    bound(reg['native_costs']); bound(reg['original_observer_contract']); bound(reg['proposal'])
    bank_path = reg['native_bank']['path']; require(bind(bank_path) == reg['native_bank'], 'Native bank changed')
    bank, proposal, selection, entries, rows = native_inputs(bank_path)
    require(selection['table_sha256'] == reg['pilot_table_sha256'], 'Registered pilot identity differs')
    protocol = bound(reg['protocol']); prep = bound(reg['stimulus_preparation'])
    require(prep['protocol'] == reg['protocol'], 'Original stimulus/protocol identity differs')
    fold = next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold'] == 0)
    require(fold['train_signature'] == proposal['frozen_identity']['TRAIN_signature'], 'Original source0 signature differs')
    dataset = protocol['dataset']; require(sha(dataset['trials_path']) == dataset['trials_sha256'], 'Human data changed')
    # own_rows discards every outer-held identity before parsing response values.
    own = own_rows(dataset['trials_path'], '3class', fold)
    sources = set(selection['selected_source_ids'])
    require(sources.issubset(fold['train_ids']), 'Pilot source escaped ownTRAIN')
    train = [r for r in own if r['source_id'] in sources]
    require(len(train) == 3000 and len({r['subject_id'] for r in train}) == 20, 'All20 people/3000 pilot rows required')
    aligned = {(r['source_id'],float(r['noise_level'])):r for r in selection['rows']}
    for row in train:
        require(aligned[(row['source_id'],row['noise_level'])]['label'] == row['true_label_vision'],
                'Human/native class mapping differs')
    output.mkdir(parents=True)
    cpu,tick = time.process_time(),time.monotonic()
    record = dict(schema=RESULT_SCHEMA,status='running',registration=bind(registration),
        native_bank=reg['native_bank'],task='3class',context='source_0',human_TRAIN_rows=3000,
        noisy_images=150,native_repeats_per_image=3,held_human_outcomes_read=False,
        original_TRAIN_margins=fold['human_human_margins'],new_native_paths=0,
        best_promoted=False,human_fit_accepted=False,goal_complete=False,points={})
    attempt_started = tick
    def progress(value):
        require(time.monotonic()-attempt_started < reg['worker_watchdog_seconds'], 'Operational per-point scorer watchdog')
        item=dict(value,elapsed_seconds=time.monotonic()-tick,pid=os.getpid())
        write_json(output/'progress.json',item); print('GOAL35_COLUMN_OBJECTIVE '+json.dumps(item),flush=True)
    with state_lock(output/'controller.json'):
        write_json(output/'controller.json',dict(status='running',pid=os.getpid(),command=sys.argv,started_at=now()))
        try:
            choices = choice_reviews(train,rows,selection,fold)
            write_json(output/'ownTRAIN_choices.json',dict(choices,held_human_outcomes_read=False))
            for name in ('center',*[p['name'] for p in proposal['initial_native_design']['points'] if p['name']!='center']):
                attempt_started = time.monotonic()
                progress(dict(point=name,phase='matched_M1_time_calibration'))
                controls = entries[name]['readout_eligible'] and entries['center']['readout_eligible']
                gate = choice_gate(choices['metrics'][name],choices['center'],controls)
                item=dict(point_name=name,status='starting',native_choice_metrics=choices['metrics'][name],
                    center_choice_metrics=choices['center'],choice_gate=gate,blocks=choices['blocks'][name],
                    choice_component=choices['components'][name],center_choice_component=choices['components']['center'])
                try:
                    require(controls, 'Native controls ineligible; no reporter can rescue native failure')
                    calibration = calibrate_and_verify(train,rows[name],'3class',fold,output/'observers'/name,reg,progress)
                    p=entries[name]['parameters']
                    u=np.asarray([p['u_cow'],p['u_dog'],-p['u_cow']-p['u_dog']])
                    penalty=float(.01*np.mean((u/math.log(1.10))**2))
                    item.update(status='valid' if gate['eligible'] else 'measured_choice_infeasible',
                        calibration=calibration['result'],independent_observer_replay=bind(output/'observers'/name/'independent_replay.json'),
                        objective=calibration['objective'],J_reg=calibration['objective']['total']+penalty,
                        regularization_penalty=penalty,parameters=entries[name]['parameters'])
                except Exception as exc:
                    item.update(status='invalid_preserved_no_valid_J',error=type(exc).__name__+': '+str(exc),objective=None)
                record['points'][name]=item; write_json(output/'intermediate.json',record)
            center=record['points']['center']
            qualified=[]
            for name,item in record['points'].items():
                if name=='center': continue
                reduce=(choices['components']['center']-item['choice_component'])/choices['components']['center']
                wins=sum(b['choice_component_win'] for b in item['blocks'])
                item.update(relative_choice_component_reduction=reduce,source_block_wins=wins,
                    continuation_qualified=bool(item['status']=='valid' and center['status']=='valid'
                        and reduce>=.01 and wins>=3 and item['objective']['total']<center['objective']['total']))
                if item['continuation_qualified']: qualified.append(name)
            record.update(status='TRAIN_attempts_terminal',actual_nonzero_continuation_candidates=qualified,
                measured_nonzero_continuation_gate_passed=bool(qualified),adaptive_request_generated=False,
                prospective_predicted_direction_gate_not_yet_evaluated=True,
                independent_native_credit_review_pending=True)
        except Exception as exc:
            import traceback
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            record.update(status='invalid_preserved',error=type(exc).__name__+': '+str(exc))
        record.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            completed_at=now(),all_prior_costs=reg['native_costs'],costs_are_additive_new_attempt_only=True)
        write_json(output/'result.json',record)
        write_json(output/'controller.json',dict(status='terminal_'+record['status'],pid=os.getpid(),
            result=bind(output/'result.json'),completed_at=record['completed_at']))
    return record


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('register')
    for name in ('bank','native-costs','output'): p.add_argument('--'+name,type=Path,required=True)
    p=sub.add_parser('score')
    for name in ('registration','output'): p.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    value=register(args.bank,args.native_costs,args.output) if args.action=='register' else score(args.registration,args.output)
    print(json.dumps({n:value.get(n) for n in ('status','measured_nonzero_continuation_gate_passed','actual_nonzero_continuation_candidates')}))
    raise SystemExit(1 if value.get('status')=='invalid_preserved' else 0)
