"""Independent native-only K3 five-case/150-image/three-repeat pilot review.

Read complete preserved worker artifacts, exact input schedules, parameter
readbacks and actual counts/rasters. No human observations, held outcomes,
behavioral fitting or accepted-fit/model-selection claim enters this collector.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np

from behavioral.pilot.common import fingerprint, THRESHOLDS
from behavioral.research.class_column_contract import SOURCE_CONTRACT, BANK_SCHEMA
from behavioral.research.class_column_input import batch_input, metadata_capsule, compare_fixed_parent
from behavioral.research.class_column_plan import (
    load_capsule, reconstruct_plan, DATA_PHASE, PARENT_PHASE, CENTER_PHASE, PROBE_PHASE, NATIVE_SEED)
from behavioral.research.class_column_validation import verify_parallel, verify_old_anchor, validate_rows, validate_union
from behavioral.research.case_locked_readout import apply_policy, row_metadata
from behavioral.research.control_eligibility import preferred_response
from bridge.class_column_capsule import TRAIN_SIGNATURE, parent_circuit
from decision.readout import causal_rates, threshold_readout
from decision.config import WangConfig
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_class_shared_coupling import resolve_design
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt


DESIGN_SCHEMA = 'goal35_class_column_native_design_v1'
POLICY = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0.,
    dwell_ms=50., gate_fraction=.25)


def require(value, message):
    if not value:
        raise ValueError(message)


def bound(spec):
    require(bind(spec['path']) == spec, 'Immutable collector binding changed')
    return read(spec['path'])


def validate_scope(manifest, deployment, design):
    jobs = manifest['jobs']
    require(manifest['run_id'] == deployment['run_id'] and design.get('schema') == DESIGN_SCHEMA,
        'Exact separately typed class-column measurement run required')
    require(len(jobs) == 3 and len({j['job'] for j in jobs}) == 3
        and len({j['kernel_slug'] for j in jobs}) == 3
        and set(design['jobs']) == {j['job'] for j in jobs}
        and set(deployment['jobs']) == {j['job'] for j in jobs}, 'Three distinct complete repeat jobs required')
    require({j['class_column_design']['repeat'] for j in jobs} == {0, 1, 2},
        'Every prospective native repeat0/1/2 required exactly once')
    first = jobs[0]
    for job in jobs:
        saved = deployment['jobs'][job['job']]
        require(saved['status'] == 'COMPLETE' and type(saved['version_number']) is int
            and saved['version_number'] == 1 and saved['ref'] == job['kernel_slug'],
            'Exact COMPLETE submitted ref/v1 required')
        require(job['class_column_design'] == design['jobs'][job['job']]
            and job.get('class_column_native_v35') is True and job['tasks'] == ['3class']
            and job['n_choices'] == 3 and job.get('native_seed') == NATIVE_SEED
            and job.get('human_supervised_connector') is True and job.get('snn_training') is False
            and job.get('recurrent_fitting') is False and job.get('coupling_fitting') is True
            and job.get('human_data_uploaded') is False and job.get('required_GPU_workers') == 2
            and job['decision_readout'] == POLICY, 'Frozen supervised K3 pilot/circuit/readout scope changed')
        require(job['evidence_capsule'] == first['evidence_capsule']
            and job['expected_checkpoint_sha256'] == first['expected_checkpoint_sha256']
            and job['native_plan']['candidates'] == first['native_plan']['candidates']
            and job['native_plan']['pilot_selection'] == first['native_plan']['pilot_selection']
            and job['native_plan']['coverage']['native_data_paths'] == 750
            and job['native_plan']['technical_batch_count'] == 8,
            'Every shard must retain the same fixed five cases and150-image pilot')
    return sorted(jobs, key=lambda j: j['class_column_design']['repeat'])


def verify_membership(design, jobs):
    audit = bound(design['bindings']['ownTRAIN_source_membership'])
    plan = jobs[0]['native_plan']; selection = plan['pilot_selection']
    sources = sorted(plan['ownTRAIN_source_ids'])
    require(audit.get('status') == 'verified' and audit.get('task') == '3class'
        and audit.get('context') == 'source_0' and audit.get('TRAIN_signature') == TRAIN_SIGNATURE
        and audit.get('ownTRAIN_source_ids') == sources
        and len(sources) == len(set(sources)) == 84
        and audit.get('ownTRAIN_source_ids_sha256') == fingerprint(sources)
        and audit.get('pilot_selection_sha256') == fingerprint(selection)
        and audit.get('pilot_image_indices') == selection['image_indices']
        and audit.get('ownTRAIN_images') == 420
        and len(audit.get('ownTRAIN_image_indices', [])) == 420
        and audit.get('class_source_counts') == dict(cow=28, dog=28, horse=28)
        and set(selection['selected_source_ids']).issubset(sources)
        and set(selection['image_indices']).issubset(audit['ownTRAIN_image_indices'])
        and audit.get('held_human_outcomes_read') is False
        and audit.get('human_outcome_files_opened') is False,
        'Metadata-only original source0 membership/preflight proof required')
    for name in ('protocol', 'stimulus_preparation', 'stimulus_plan', 'parent_human_manifest'):
        require(bind(audit[name]['path']) == audit[name], 'Membership provenance changed: '+name)
    return design['bindings']['ownTRAIN_source_membership']


def verify_source_contract(design):
    hashes = design.get('source_sha256', {})
    require(set(SOURCE_CONTRACT).issubset(hashes), 'Complete typed native collector contract must be bound')
    for name, digest in hashes.items():
        path = (ROOT/name).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == digest, 'Frozen native source changed: '+name)
    for name in ('objective_registration', 'goal', 'proposal'):
        spec = design['bindings'][name]
        require(bind(spec['path']) == spec, 'Prospective authority changed: '+name)
    return {name: hashes[name] for name in SOURCE_CONTRACT}


def verify_server_proof(path, jobs_path, jobs, deployment):
    server = read(path); records = {r['ref']: r for r in server.get('jobs', [])}
    require(server.get('status') == 'verified' and server.get('jobs_manifest') == bind(jobs_path)
        and set(records) == {j['kernel_slug'] for j in jobs}, 'Full official exact-version submission audit required')
    for job in jobs:
        row = records[job['kernel_slug']]; saved = deployment['jobs'][job['job']]
        require(row.get('version') == 1 and row.get('is_private') is True
            and row.get('enable_gpu') is True and row.get('machine_shape') == 'NvidiaTeslaT4'
            and row.get('source_fingerprint') == saved.get('source_fingerprint'),
            'Official source/version/privacy/GPU request changed')
    return bind(path)


def complete_inventory(inv):
    v = inv.value
    require(v.get('backup_complete') is True and v.get('listing_stale') is not True
        and v.get('session_status') == 'COMPLETE' and v.get('input_weights', {}).get('backup_complete') is True
        and inv.files and not inv.unavailable, 'Every published output and input checkpoint must be preserved first')


def verify_published_source(inv, job):
    require(sha(job['bundle_path']) == job['bundle_sha256'], 'Canonical source capsule changed')
    code = 'wang_code/'+job['bundle_sha256'][:16]+'/'
    with zipfile.ZipFile(job['bundle_path']) as source:
        sm = json.loads(source.read('source_manifest.json'))
        require(set(source.namelist()) == set(sm['files']) | {'source_manifest.json'}, 'Uninventoried source payload')
        require(inv.json(code+'source_manifest.json') == sm, 'Published source manifest differs')
        require(all(sm.get(n) is False for n in ('contains_human_data', 'human_outcomes_included',
            'contains_vision_weights', 'human_response_targets_included')), 'Forbidden private payload')
        for name, digest in sm['files'].items():
            if name.startswith('wheelhouse/'):
                with source.open(name) as stream:
                    require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, 'Dependency wheel changed')
            else:
                require(sha(inv.get(code+name)) == digest, 'Published source/feature/fixture changed: '+name)
    caproot = Path(job['evidence_origin_manifest']).parent
    cap_manifest = read(caproot/'manifest.json')
    parent_dir = cap_manifest['parent']['directory']
    reference_dir = read(caproot.parent/parent_dir/'manifest.json')['reference_directory']
    roots = {job['evidence_capsule']['relative_directory'].rstrip('/')+'/': caproot,
        parent_dir+'/': caproot.parent/parent_dir, reference_dir+'/': caproot.parent/reference_dir}
    # The capsule also carries the preserved class-shared source from the
    # corresponding prior native run. Check its bytes against that source.
    prior = {'yasharrs': 't4', 'yshahir': 't5', 'aahm18766': 't7'}
    require(job['account'] in prior, 'Unknown prior class-shared source account')
    work = caproot.parents[2]
    roots['class_shared_evidence/'] = (work/'kaggle_parallel_vision'/
        'goal33-coupling-native-20261105t060000z'/'source_portable'/
        ('wang-g33c-3c-'+prior[job['account']])/'class_shared_evidence')
    for name, digest in sm['files'].items():
        if name.startswith(('evidence_inputs/', 'human_evidence/', 'class_column_evidence/',
                'coupling_evidence/', 'class_shared_evidence/')):
            matches = [(prefix, root) for prefix, root in roots.items() if name.startswith(prefix)]
            require(len(matches) == 1, 'Undeclared or ambiguous local evidence source')
            prefix, root = matches[0]
            path = (root/name[len(prefix):]).resolve()
            require(path.is_relative_to(root.resolve()) and sha(path) == digest, 'Local frozen evidence differs')
    return code


def cpu_reference(inv, job, code, plan, supplemental):
    directory = code+job['synaptic_CPU_reference']['relative_directory']+'/'
    original = inv.json(directory+'report.json'); index = inv.json(directory+'index.json')
    require(sha(inv.get(directory+'report.json')) == job['synaptic_CPU_reference']['manifest_sha256']
        == index['original_report']['sha256'] and sha(inv.get(directory+'index.json')) == job['CPU_portable_index_sha256']
        and original['source_hashes'] == index['source_hashes'], 'Exact protected-kinetic CPU report/index required')
    taskref = index['tasks']['3']
    files = {'fixture.npz': dict(path=taskref['fixture']['relative_path'], sha256=taskref['fixture']['sha256'])}
    for name, case in taskref['cases'].items():
        files[name+'.npz'] = dict(path=case['snapshot']['relative_path'], sha256=case['snapshot']['sha256'])
    reference = dict(source_hashes=index['source_hashes'],
        parameter_cases={n: c['parameters'] for n, c in taskref['cases'].items()}, cases={'3': dict(files=files)})
    exact_in_original = all(any(p == candidate['circuit']
        for values in reference['parameter_cases'].values() for p in values)
        for candidate in plan['candidates'])
    if not exact_in_original:
        require(supplemental is not None, 'Exact t11 circuit needs independent supplemental CPU/CUDA proof')
        require(all(candidate['circuit'] == supplemental['exact_circuit'] for candidate in plan['candidates']),
            'Supplemental CPU/CUDA physical parameters differ from actual image circuit')
        require(supplemental['physics_source_hashes'] == reference['source_hashes'],
            'Supplemental physical implementation differs')
    return reference


def verify_gate_arguments(inv, job, reference, code):
    for gpu in (0, 1):
        worker = inv.json(f'human_outputs/parallel_workers/gpu{gpu}/result.json')
        folder = 'human_outputs/'+worker['gate_path']+'/'
        gate = inv.json(folder+'report.json')
        require(gate['schema'] == 'protected_kinetic_full_neuron_gpu_v30'
            and gate['CPU_reference_sha256'] == job['synaptic_CPU_reference']['manifest_sha256'],
            'Every per-device protected-kinetic CPU/CUDA case is required')
        fixture = code+job['synaptic_CPU_reference']['relative_directory']+'/'+reference['cases']['3']['files']['fixture.npz']['path']
        with np.load(inv.get(fixture), allow_pickle=False) as archive:
            rates = archive['rates'].copy()
        for name, parameters in reference['parameter_cases'].items():
            verify_receipt(inv, folder+name+'_arguments.json', parameters, rates)


def parent_anchor_proof(inv, job, plan, code, raw, e, gain, *, center):
    spec = job['parent_anchor']
    require(spec == plan['parent']['anchor'] and sha(inv.get(code+spec['relative_path'])) == spec['sha256'],
        'Current t11 parent fixture ownership changed')
    with np.load(inv.get(code+spec['relative_path']), allow_pickle=False) as z:
        fixed = {name: z[name] for name in z.files}
    proof = dict(status='verified', anchor_sha256=spec['sha256'], checks=compare_fixed_parent(fixed, raw, e, gain),
        source_ref=spec['ref'], source_version=1, source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)
    filename = 'fixed_parent_verification.json'
    if center:
        proof.update(typed_zero_log_gain_center_equals_parent=True, cached_image_paths_reused_as_data=0)
        filename = 'typed_center_verification.json'
    return proof, filename


def verify_batch(inv, job, capsule, plan, batch, cfg, code):
    path = f"human_outputs/batches/batch_{batch['index']:04d}/"
    meta = inv.json(path+'batch.json')
    require(all(meta[n] == batch[n] for n in ('index', 'items', 'setting', 'phase')), 'Saved canonical batch program differs')
    e, gain, slots, physical, schedule, audit = batch_input(capsule, batch, cfg)
    require(meta['circuit_parameters'] == physical.to_dict() and meta['valid_slots'] == slots
        and meta['padded_slots'] == [s for s in range(20) if s not in slots]
        and meta['native_seed'] == cfg.seed and meta['decision_readout_policy'] == job['decision_readout']
        and meta['selected_readout_backend'] == 'exact_case_locked_policy_v1', 'Actual parameters/slots/readout differ')
    require(inv.json(path+'human_bridge.json') == audit
        and meta['human_bridge_spec'] == audit['spec']
        and sha(inv.get(path+'human_bridge.json')) == meta['human_bridge_sha256'], 'Typed sensory provenance changed')
    require(meta['model_sha256'] == metadata_capsule(capsule, batch).cases[batch['setting']['evidence_case']]['mapping_sha256'],
        'Declared effective class-column mapping changed')
    receipt = meta['runtime_argument_receipt']; receipt_path = 'human_outputs/'+receipt['relative_path']
    require(sha(inv.get(receipt_path)) == receipt['sha256'], 'Actual argument receipt changed')
    receipt_proof = verify_receipt(inv, receipt_path, [physical.to_dict()]*20, schedule)
    for name, spec in meta['artifacts'].items():
        inv.bound(path+name, spec)
    with np.load(inv.get(path+'activity.npz'), allow_pickle=False) as saved:
        raw = {name: saved[name] for name in saved.files}
        counts, clock = raw['pool_counts'], raw['time_ms']
        require(counts.shape == (20, 3, 30000) and counts.dtype.kind in 'ui'
            and np.all(counts <= 240) and clock.shape == (30000,)
            and np.allclose(clock, np.arange(30000)*.1, rtol=0, atol=1e-8), 'Actual full2000-neuron counts/clock differ')
        verify_rasters(raw, counts, 3)
        require(np.array_equal(raw['input_evidence'], e) and float(raw['gain_hz']) == gain,
            'Actual frozen spike-derived evidence/rate scale differs')
        anchor = None
        if batch['phase'] in (PARENT_PHASE, CENTER_PHASE):
            anchor, filename = parent_anchor_proof(inv, job, plan, code, raw, e, gain, center=batch['phase'] == CENTER_PHASE)
            require(inv.json(path+filename) == anchor, 'Worker exact parent/neutral center raster proof differs')
        rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
    decoded = apply_policy(rates, clock, job['decision_readout'], window_ms=1000.)
    with np.load(inv.get(path+'selected_readout.npz'), allow_pickle=False) as saved:
        require(set(saved.files) == set(decoded) and all(np.allclose(saved[n], value, rtol=1e-10, atol=1e-8,
            equal_nan=True) for n, value in decoded.items()), 'Exact causal/dwell/gate selected readout differs')
    with np.load(inv.get(path+'readout.npz'), allow_pickle=False) as saved:
        expected_keys = set()
        for threshold in THRESHOLDS:
            replay = threshold_readout(rates, clock, threshold_hz=threshold, stimulus_on_ms=50)
            for name, value in replay.items():
                key = f'h{threshold:g}_{name}'; expected_keys.add(key)
                require(np.allclose(saved[key], value, rtol=1e-10, atol=1e-8, equal_nan=True), 'Diagnostic threshold replay differs')
        require(set(saved.files) == expected_keys, 'Unregistered diagnostic readout fields')
    probe = None
    if batch['phase'] == PROBE_PHASE:
        require(audit.get('technical_image_adapter_probe') is True
            and audit.get('technical_probe_kind') == 'nonzero_input_reconstruction'
            and audit.get('class_column_transfer_applied') is True
            and audit.get('parameters') == capsule.point_parameters['cow_plus_horse_minus'],
            'Declared nonzero adapter input probe is missing')
        probe = dict(status='verified', actual_raw_input_and_parameters_reconstructed=True,
            actual_full_counts_and_rasters_checked=True, cached_nonzero_spike_reference_claimed=False,
            technical_probe_not_a_scored_new_trial=True, batch=batch['index'])
    rows = []
    for slot in slots:
        item = batch['items'][slot]
        def number(name):
            value = decoded[name][slot]
            return float(value) if np.isfinite(value) else None
        rows.append(dict(task='3class', candidate=batch['setting']['id'], setting=batch['setting'],
            threshold_hz=job['decision_readout']['threshold_hz'], phase=batch['phase'], batch=batch['index'],
            slot=slot, **item, choice=int(decoded['choice'][slot]), tie=bool(decoded['tie'][slot]), timeout=bool(decoded['timeout'][slot]),
            L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000.,
            gap_hz=number('confidence_rate_gap_hz'), input_mean_hz=np.mean(schedule[500:10500, slot], axis=0).tolist(),
            native_seed=cfg.seed, readout_gate_fraction=job['decision_readout']['gate_fraction'], **row_metadata(job['decision_readout']),
            physical_native_path=dict(ref=job['kernel_slug'], version=1, batch=batch['index'], slot=slot, seed=cfg.seed)))
    return rows, decoded, dict(phase=batch['phase'], parent_or_center=anchor, nonzero_probe=probe,
        runtime_arguments=receipt_proof)


def write_endpoints(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    return bind(path)


def collect(jobs, state, output, design_path=None, supplemental_jobs=None, supplemental_state=None):
    jobs, state, output = (Path(p).resolve() for p in (jobs, state, output))
    if output.exists():
        raise FileExistsError('Preserve each independent typed native pilot review')
    cpu, tick = time.process_time(), time.monotonic()
    manifest, deployment = read(jobs), read(state)
    design_path, design = resolve_design(manifest, design_path)
    ordered = validate_scope(manifest, deployment, design)
    sources = verify_source_contract(design); membership = verify_membership(design, ordered)
    server = verify_server_proof(state.parent/'server_submission_validation_01.json', jobs, ordered, deployment)
    require((supplemental_jobs is None) == (supplemental_state is None), 'Both supplemental run bindings required')
    supplemental = None
    if supplemental_jobs is not None:
        from tools.review_goal35_t11_cuda_control import verify
        supplemental = verify(supplemental_jobs, supplemental_state, pilot_jobs=jobs)
        require(supplemental['original_pilot_jobs_manifest'] == bind(jobs),
            'Supplemental control must cover this exact pilot manifest')
    output.mkdir(parents=True); proofs = []; shards = []; all_controls = []
    for job in ordered:
        saved = deployment['jobs'][job['job']]
        inv = WindowsArtifactInventory(state.parent/'artifact_inventory'/(job['job']+'.json'), job, saved, state.parent)
        complete_inventory(inv); code = verify_published_source(inv, job)
        report = inv.json('human_outputs/report.json')
        require(report['status'] == 'complete' and report['job'] == {n: v for n, v in job.items() if n != 'notebook_sha256'},
            'Published complete typed job differs')
        cfg = WangConfig(3, batch_size=20, seed=NATIVE_SEED, stim_on_ms=50, stim_off_ms=1050)
        require(report['config'] == cfg.to_dict() and report['snn_training'] is False
            and report['recurrent_fitting'] is False and report['human_fitting'] is False
            and report['human_data_uploaded'] is False, 'Actual full frozen circuit or supervision scope differs')
        caproot = Path(job['evidence_origin_manifest']).parent
        capsule = load_capsule(caproot, job['evidence_capsule']['manifest_sha256'], '3class', job['expected_checkpoint_sha256']['3class'])
        plan = reconstruct_plan(job, capsule)
        require(plan == inv.json('human_outputs/native_plan.json'), 'Executed pilot plan differs')
        reference = cpu_reference(inv, job, code, plan, supplemental)
        parallel = verify_parallel(inv, job, plan, cfg, reference, code)
        old_anchor = verify_old_anchor(inv, job, code)
        verify_gate_arguments(inv, job, reference, code)
        rows = []; controls = {}; anchors = {}; technical_count = 0
        for batch in plan['batches']:
            current, decoded, proof = verify_batch(inv, job, capsule, plan, batch, cfg, code)
            if batch['phase'] == DATA_PHASE:
                rows.extend(current)
            else:
                technical_count += len(current)
            if batch['index'] in (4, 5):
                require(batch['setting'] == plan['candidates'][0] and all('control' in i for i in batch['items'] if i is not None),
                    'Nominal fixed-t11 controls must bypass image multipliers')
                if batch['phase'] == 'background_control':
                    controls['background_crossings'] = int(np.count_nonzero(~decoded['timeout']))
                else:
                    controls['preferred'] = preferred_response(batch['items'], decoded['choice'], 3)
            if batch['phase'] in (PARENT_PHASE, CENTER_PHASE, PROBE_PHASE):
                anchors[batch['phase']] = proof
        require(set(anchors) == {PARENT_PHASE, CENTER_PHASE, PROBE_PHASE}
            and set(controls) == {'background_crossings', 'preferred'}, 'All current/center/nonzero probes and native controls are mandatory')
        paths = validate_rows(rows, plan, job['decision_readout'])
        shard_path = output/(job['job']+'_actual_repeat_endpoints.jsonl')
        endpoint = write_endpoints(shard_path, rows)
        shards.append(dict(rows=rows, plan=plan)); all_controls.append(controls)
        proofs.append(dict(job=job['job'], repeat=plan['repeat_shard'], status='verified',
            inventory=bind(inv.path), endpoint=endpoint, native_data_paths=paths['native_data_paths'],
            typed_path_scope=paths, parallel=parallel, old_anchor=old_anchor, input_probes=anchors,
            nominal_controls=controls, technical_canonical_batches=8, technical_paths_excluded=technical_count,
            technical_replays_are_not_independent_data=True, published_files=len(inv.files)))
    union = validate_union(shards, POLICY)
    eligible = all(c['background_crossings'] <= 1 and c['preferred']['eligible'] for c in all_controls)
    candidates = []
    first_plan = shards[0]['plan']
    for point_name, candidate in zip(first_plan['point_parameters'], first_plan['candidates']):
        # Name order is made explicit by the native point case map, never by JSON dictionary serialization order.
        point_name = next(name for name, case in first_plan['point_case_names'].items() if case == candidate['evidence_case'])
        rows = [r for shard in shards for r in shard['rows'] if r['candidate'] == candidate['id']]
        require(len(rows) == 450 and {r['repeat'] for r in rows} == {0, 1, 2}
            and {r['index'] for r in rows} == set(first_plan['coverage']['image_indices']), 'Complete realR3 point paths required')
        path = output/(point_name+'_actual_R3_endpoints.jsonl'); endpoint = write_endpoints(path, rows)
        candidates.append(dict(task='3class', context='source_0', point_name=point_name, candidate=candidate,
            parameters=first_plan['point_parameters'][point_name], endpoint_path=endpoint['path'], endpoint_sha256=endpoint['sha256'],
            native_paths=450, native_repeats_per_image=3, image_indices=first_plan['coverage']['image_indices'],
            readout_eligible=eligible, nominal_control_provenance='Same fixed t11 circuit; direct controls bypass image transfer in each shard; repeated seed/slot controls are not new independent observations.',
            human_supervised_connector=True, connector_weights_changed=point_name != 'center',
            typed_connection_identity_changed=True, frozen_parent_center_neutral=point_name == 'center',
            intrinsic_parameters_changed=False, sensory_event_precision_changed=False,
            full_presented_stimulus_coverage=False, all_original_ownTRAIN_coverage=False, final_R10_confirmation=False))
    result = dict(schema=BANK_SCHEMA, status='verified', jobs_manifest=bind(jobs), terminal_state=bind(state),
        design=bind(design_path), authority_bindings=design['bindings'], ownTRAIN_membership=membership,
        server_submission_validation=server, jobs=proofs, candidates=candidates, union=union,
        collector_source_sha256=sources, repaired_collector_sha256=sha(__file__),
        supplemental_physics_proof=supplemental,
        native_data_paths=2250, all_native_image_paths_new=True,
        cached_image_paths_reused=0, pilot_noisy_images=150, pilot_source_images=30,
        native_repeats_per_image_per_point=3, original_source0_ownTRAIN_signature=TRAIN_SIGNATURE,
        full_presented_stimulus_coverage=False, all_original_ownTRAIN_coverage=False,
        new_human_fits=0, new_observer_fits=0, raw_human_rows_read=0,
        held_human_outcomes_read=False, no_best_promotion=True, human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--design', type=Path)
    parser.add_argument('--supplemental-jobs', type=Path)
    parser.add_argument('--supplemental-state', type=Path)
    args = parser.parse_args()
    result = collect(args.jobs, args.state, args.output, args.design, args.supplemental_jobs, args.supplemental_state)
    print(json.dumps(dict(status=result['status'], native_data_paths=result['native_data_paths'])))
