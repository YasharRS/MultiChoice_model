"""Independent full native and scalar review of one registered W0 feedback pair.

The original pinned raw auditor is replayed in RAM. Human targets, actual
stream coverage, reference arrays, scores and guards have separate checks.
No fitting, API, new neural execution, history mutation or final acceptance.
"""
import argparse
import collections
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
FINAL = O / 'W0_sensory_variance_fixed_finalizer_01'
REF = 'yasharkhiabanian/w0-sensory-varfix-fe47294e7cb8'
OFFSET = .40484409904298024
GUARDS = ('accuracy_mae', 'choice_jsd', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
sys.path.insert(0, str(R))

def raw(path):
    path = Path(path).resolve()
    value = str(path)
    return Path('\\\\?\\' + value if os.name == 'nt' and not value.startswith('\\\\?\\') else value).read_bytes()

def read(path):
    return json.loads(raw(path))

def pin(path):
    data = raw(path)
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))

def checked(receipt):
    assert pin(receipt['path'])['sha256'] == receipt['sha256'], receipt['path']
    return read(receipt['path'])

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def close(left, right):
    assert math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12), (left, right)

def validate_rows(rows, target, identity, plan):
    assert sum(part['repeat'] == 0 for part in plan['repeats']) == 1
    repeat = plan['repeats'][0]
    assert repeat['repeat'] == 0 and repeat['seed'] == 2026110201
    expected = {item['index']:(repeat['seed'], slot)
        for batch in repeat['batches']
        for slot, item in enumerate(batch['items'] if isinstance(batch, dict) else batch)
        if item is not None}
    assert len(rows) == len(expected) == 720 and set(expected) == set(range(720))
    assert {(row['repeat'], row['index']) for row in rows} == {(0, i) for i in range(720)}
    for row in rows:
        assert (row['native_seed'], row['slot']) == expected[row['index']]
        assert row['total_neurons'] == 4000 and row['geometry_sha256'] == identity['geometry']['geometry_sha256']
        assert row['native_protocol_sha256'] == identity['native_protocol']['protocol_sha256']
        assert target['image_metadata'][str(row['index'])] == [row['source_id'], row['noise_level'], row['label']]
        assert row['choice'] in (-1, 0, 1, 2, 3)
        assert type(row['tie']) is bool and type(row['timeout']) is bool
        assert not (row['tie'] and row['timeout'])
        assert (row['choice'] >= 0) == (not (row['tie'] or row['timeout']))
        if row['choice'] >= 0:
            assert math.isfinite(row['L_s']) and row['L_s'] >= 0

def compare_scope(reference, candidate, scope, scalar):
    scalar.compare_score(reference, checked(scope['scores']['reference']))
    scalar.compare_score(candidate, checked(scope['scores']['candidate']))
    close(reference['J'], scope['J_reference'])
    close(candidate['J'], scope['J_candidate'])
    deltas = {key:candidate['metrics'][key] - reference['metrics'][key] for key in GUARDS}
    flags = {key:value <= 1e-12 for key, value in deltas.items()}
    for key in GUARDS:
        close(deltas[key], scope['five_guard_deltas'][key])
    assert scope['five_guards'] == flags and scope['all_five_guards_noninferior'] == all(flags.values())
    assert scope['accepted'] is False and scope['confidence_not_scored'] is True
    assert scope['no_fitted_choice_readout'] and scope['no_fitted_DT_regression']
    return deltas, flags

def ram_replay(packet, approved_repo, deployment, inventory, saved):
    parent, source = packet.collector_function()
    marker = '    from tools.propose_final_wang_fit import save'
    assert source.count(marker) == source.count('    output.mkdir(parents=True)') == 1
    memory = {}
    def ram_save(path, value):
        frozen = json.loads(json.dumps(value, allow_nan=False))
        data = (json.dumps(frozen, indent=2, allow_nan=False) + '\n').encode()
        memory[str(Path(path).resolve())] = frozen
        return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(data).hexdigest())
    source = source.replace(marker, marker + '\n    save = _ram_save')
    source = source.replace('    output.mkdir(parents=True)', '    # Independent RAM-only verification sink.')
    namespace = dict(parent.__globals__, _ram_save=ram_save)
    exec(compile(source, packet.__file__ + ':independent_RAM_review', 'exec'), namespace)
    destination = Path(__file__).parent / '_RAM_ONLY_W0_FEEDBACK_REVIEW_01'
    assert not destination.exists()
    replayed = namespace['collect'](approved_repo, deployment, inventory, destination)
    assert len(replayed['records']) == len(saved['records']) == 2
    for left, right in zip(replayed['records'], saved['records'], strict=True):
        for key in ('endpoints', 'native_validation'):
            assert memory[left[key]['path']] == checked(right[key])
        for key in right.keys() - {'endpoints', 'native_validation'}:
            assert left[key] == right[key], key
    assert memory[replayed['cost_ledger']['path']] == checked(saved['cost_ledger'])
    for key in ('schema', 'source_identity', 'inventory', 'bridge_lock', 'baseline_selected_replay_passed'):
        assert replayed[key] == saved[key], key
    assert not destination.exists()

def reference_arrays(packet, preparation, deployment, bank, np):
    from tools import review_wang_accuracy_dt_native as audit
    from behavioral.research.final_wang_native import load_archive
    old_record, previous, lock = packet.previous.frozen.reference_archive(preparation, deployment['request'], audit)
    remote = dict(ref=REF, version=1, owner=deployment['job']['account'], job=deployment['job']['job'])
    current, _ = audit.complete_inventory(bank['inventory']['path'], Path(bank['deployment']['path']).parent, remote)
    old_id, new_id = old_record['physical_trial_identity'], bank['records'][0]['physical_trial_identity']
    fields = ('pool_counts', 'time_ms', 'input_evidence', 'gain_hz', 'class_log_gains', 'class_multipliers',
        'choice', 'crossing_time_ms', 'neural_latency_ms', 'confidence_rate_gap_hz', 'tie', 'timeout', 'pre_stimulus_crossing')
    elements = 0
    for batch in range(36):
        prefixes = [f'wang_fit/native/trials/{identity}/repeat-00/batch-{batch:04d}/' for identity in (old_id, new_id)]
        proofs = [read(archive.verified[prefix + 'verified.json']) for archive, prefix in zip((previous, current), prefixes)]
        arrays = [load_archive(archive.verified[prefix + proof['activity']])
            for archive, prefix, proof in zip((previous, current), prefixes, proofs)]
        for field in fields:
            left, right = (np.asarray(array[field]) for array in arrays)
            assert left.shape == right.shape and left.dtype == right.dtype
            assert np.array_equal(left, right, equal_nan=True), (batch, field)
            elements += left.size
    return dict(batches=36, array_comparisons=36*len(fields), scalar_elements=elements,
        all_raw_reference_arrays_exact=True, per_neuron_DATA_rasters_claimed=False)

def run(registration):
    reg = read(registration)
    assert reg['local_readonly_diagnostic_only'] and reg['no_new_parameter_or_mapping_selection']
    assert pin(__file__)['sha256'] == reg['source']['sha256']
    for receipt in reg['pins']:
        assert pin(receipt['path'])['sha256'] == receipt['sha256']
    life = module(reg['lifecycle']['path'], '_W0_feedback_review_lifecycle')
    runtime = checked(reg['terminal_runtime'])
    assert runtime['status'] == 'native_R1_bank_scored_pending_independent_review' and not life.pid_alive(runtime['pid'])
    complete = checked(reg['completion_record'])
    assert complete['status'] == runtime['status'] and complete['accepted'] is False
    cpu, wall = time.process_time(), time.monotonic()
    destination = Path(reg['output'])
    assert not destination.exists()
    scalar = module(reg['scalar_helper']['path'], '_independent_W0_feedback_scalar')
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock, Path(reg['coordination_root'])):
        import numpy as np
        from threadpoolctl import threadpool_limits
        from tools import w0_sensory_variance_fixed_gpu as packet
        from tools import w0_sensory_variance_contract as native
        with threadpool_limits(limits=1):
            bank = checked(complete['native_bank'])
            assert bank['schema'] == native.BANK_SCHEMA and bank['baseline_selected_replay_passed']
            deployment = checked(bank['deployment'])
            assert deployment['job']['kernel_slug'] == REF and deployment['submission']['version_number'] == 1
            assert deployment['dataset']['is_private'] is True and deployment['dataset']['version'] == 1
            assert deployment['parents'] == [] and deployment['source_fingerprint'] == deployment['submission']['source_fingerprint']
            checked(deployment['notebook'])
            preparation = checked(reg['preparation'])
            for receipt in preparation['source_modules'].values():
                assert pin(receipt['path'])['sha256'] == receipt['sha256']
            bridge = checked(bank['bridge_lock'])
            target = checked(bridge['target'])
            scalar.human_rebuild(target)
            assert bridge['DT_offset_s'] == OFFSET and bridge['DT_slope'] == 1. and bridge['geometry']['total_neurons'] == 4000
            assert bank['selected_head_sha256'] == bridge['selected_head_sha256'] == '85864481a13db182f66e40c4bc2fc8d4ef73a1cae2274e491c301e97e5ea591d'
            native.validate_trials(deployment['request'], bridge['current_intrinsic_parameters'], bridge['selected_class_gain_spec'], bridge['mode'])
            inventory = checked(bank['inventory'])
            assert inventory['session_status'] == 'COMPLETE' and inventory['backup_complete'] and inventory['listing_stale'] is False
            assert inventory['ref'] == REF and inventory['version_number'] == 1 and not inventory['errors']
            files = inventory['files']
            assert inventory['available_files'] == inventory['downloaded_files'] == len(files)
            assert len({item['name'] for item in files}) == len(files)
            size, proofs = 0, []
            for item in files:
                receipt = pin(item['local_path'])
                assert receipt['sha256'] == item['sha256'] and receipt['bytes'] == item['size_bytes']
                size += receipt['bytes']
                if item['name'].startswith('wang_fit/native/trials/') and item['name'].endswith('/verified.json'):
                    proofs.append(item)
            counts = collections.Counter('control' if '/control-' in item['name'] else 'DATA' for item in proofs)
            assert counts == dict(DATA=72, control=4)
            kinetic=[read(item['local_path']) for item in files if item['name'].endswith('/kinetic_gate.json')]
            assert len(kinetic)==2 and all(set(gate['cases'])=={'default','mixed_ab','mixed_ba','variance_ab','variance_ba','variance_pair'} and gate['cpu_cuda_validated'] and gate['full_neurons_per_replica']==4000 for gate in kinetic)
            for stage in complete['stages']:
                assert stage['exit_code'] == stage['launcher_exit_code'] == stage['worker_exit_code'] == 0
                assert stage['worker_confirmed_exited'] and stage['launcher_confirmed_exited'] and stage['process_receipts_immutable']
                guard = checked(stage['network_guard'])
                assert guard['network_disabled'] and guard['pid'] == stage['worker_pid'] and guard['stage_nonce'] == stage['stage_nonce']
            ram_replay(packet, Path(reg['approved_repo']), Path(bank['deployment']['path']), Path(bank['inventory']['path']), bank)
            rows = [checked(record['endpoints']) for record in bank['records']]
            plan = checked(deployment['plan'])
            for record, part, trial in zip(bank['records'], rows, deployment['request']['trials'], strict=True):
                assert record['repeat_ids'] == [0] and record['intrinsic_parameters'] == trial['parameters']
                assert record['class_gain_spec'] == trial['class_gain_spec'] and record['native_controls_eligible']
                validate_rows(part, target, bridge, plan)
            assert rows[0] == checked(bridge['selected_R0_endpoints'])
            scores = [scalar.manual_score(target, part, OFFSET) for part in rows]
            scope = checked(complete['scope_review'])
            deltas, flags = compare_scope(scores[0], scores[1], scope, scalar)
            arrays = reference_arrays(packet, preparation, deployment, bank, np)
            seconds = math.fsum((lambda proof:proof['native_end']-proof['native_start'])(read(item['local_path'])) for item in proofs)
            cost = checked(bank['cost_ledger'])
            assert math.isclose(seconds, cost['native_device_seconds'], rel_tol=0, abs_tol=1e-8)
            assert cost['reused_native_device_seconds'] == 0 and not cost['synthetic'] and not cost['fantasy']
            assert cost['authoritative_job_wall_seconds'] is None
            candidate, reference = scores[1], scores[0]
            HH = candidate['metrics']['accuracy_mae'] <= target['margins']['accuracy'] and candidate['metrics']['DT_mean_mae_s'] <= target['margins']['DT']
            qualified = all(flags.values()) and candidate['J'] < reference['J'] - 1e-6
            proposal = checked(reg['proposal_review'])
    report = dict(schema='independent_actual_W0_sensory_variance_R1_review_v1', status='passed',
        reviewed_at=datetime.now(timezone.utc).isoformat(), source=pin(__file__), registration=pin(registration),
        scalar_helper=reg['scalar_helper'], completion_record=reg['completion_record'], verified_bank=complete['native_bank'],
        human_target_independently_rebuilt=True, human_rows=14324, people=20, images_per_arm=720, DATA_paths=1440,
        actual_repeats=[0], masterseed=2026110201, fixed_DT_offset_s=OFFSET, fixed_DT_slope=1.,
        independent_scores=dict(reference=reference, candidate=candidate), J_reduction_percent=100*(1-candidate['J']/reference['J']),
        five_guard_deltas=deltas, five_guards=flags, all_five_point_guards_nonworse=all(flags.values()),
        actual_R1_screen_qualified_for_paired_confirmation=qualified, both_HH_components_within_bounds=bool(HH),
        proposed_J_not_measurement=None,
        full_raw_auditor_replayed_in_RAM=True, raw_auditor_core_checks_unchanged_with_explicit_six_case_extension=True,
        separate_human_score_stream_array_and_guard_checks=True,
        reference_array_replay=arrays, files_rehashed=len(files), inventory_bytes=size, proof_counts=dict(counts),
        native_device_seconds=seconds, cost_ledger=bank['cost_ledger'],
        additional_prior_cost_ledger=scope['additional_prior_cost_ledger'],
        native_cost_ancestry_not_duplicate_new_neural_charges=True, authoritative_billed_wall_seconds=None,
        neural_SEM_not_estimated_from_R1=True, confidence_not_fitted_or_scored=True,
        only_mean_matched_sensory_event_variance_changes=True,
        next_action='Register fresh paired R3 before promotion.' if qualified else 'Preserve the measured result and use its conditional response changes; no unchanged point retry.',
        process_CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall,
        no_new_fits=True, no_API=True, no_new_native_run=True, accepted=False, final_identity_locked=False)
    destination.mkdir()
    with (destination/'report.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(report=pin(destination/'report.json'), J_reduction_percent=report['J_reduction_percent'],
        R1_screen_qualified=qualified, HH_pass=bool(HH), CPU_seconds=report['process_CPU_seconds'])))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    run(parser.parse_args().registration)
