"""Independently collect the exact Goal38 K3 image-specific oracle pilot."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import THRESHOLDS
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.dual_gpu import native_equal
from behavioral.research import goal38_k3_image_oracle_gpu as oracle
from bridge.schedule import construct_schedule
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, cpu_cuda_gate, same_arrays
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
EXPECTED_PREP = '09f5f0506d9891ceeaf5157b9a898b74a4de81c5381059b5058e0edc39dfe962'
SCHEMA = 'verified_goal38_K3_image_oracle_R0_v1'
ANCHOR = 'protected_full_anchor'
BATCH_FILES = {'activity.npz', 'readout.npz', 'selected_readout.npz', 'applied_rate_bins.npz'}
IDENTITY = ('index','source_id','label','noise_level','split','repeat','expected_slot')
REPLAY_SOURCES = ('behavioral/research/goal38_k3_image_oracle_gpu.py',
                  'behavioral/research/descriptive_native_contract.py',
                  'behavioral/research/case_locked_readout.py','tools/prepare_goal38_k3_image_oracle.py',
                  'bridge/schedule.py','decision/readout.py','decision/protected_kinetic_validation.py',
                  'decision/synaptic_precision.py','decision/standalone_argument_readback.py')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def checked(ref):
    path = Path(ref['path']).resolve(strict=True)
    require(bind(path) == ref, 'Immutable input changed: ' + path.name)
    return path


def byte_checked(ref):
    path = Path(ref['path']).resolve(strict=True)
    require(path.is_relative_to(WORK) and path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256'],
            'A bound original raw archive changed')
    return path


def auth(preparation, digest, terminal, server):
    require(digest == EXPECTED_PREP and sha(preparation) == digest, 'Exact immutable oracle preparation required')
    prep = read(preparation)
    work = preparation.parent
    require(terminal == work/'terminal_deployment_01.json' and server == work/'server_submission_validation_01.json',
            'Exact immutable terminal and server submission audit paths required')
    manifest = checked(prep['jobs_manifest'])
    job, = read(manifest)['jobs']
    offline = read(checked(prep['preflight']))
    old = read(checked(offline['preparation']))
    package_path = work/'package_validation_01.json'
    package = read(package_path)
    require(prep['schema'] == 'goal38_K3_image_oracle_notebook_preparation_v1'
            and prep['status'] == 'prepared_not_submitted' and prep['task'] == '3class'
            and prep['source_bundle'] == dict(path=job['bundle_path'],sha256=job['bundle_sha256'])
            and prep['native_paths_planned'] == job['new_native_image_paths'] == 60
            and prep['native_candidate_batches'] == prep['technical_packed_batches'] == 6
            and job['native_execution'] == oracle.BACKEND and job['candidate_eligible_as_final_model'] is False
            and job['preselected_shared_connector_unchanged'] is True and job['same_cohort_target_informed'] is True
            and all(job[key] is False for key in ('raw_human_records_included','human_data_uploaded',
                                                 'snn_training','recurrent_fitting','human_fitting'))
            and old['schema'] == 'goal38_K3_image_oracle_offline_preparation_v1'
            and old['status'] == 'prepared_not_submitted' and old['planned_candidate_paths'] == 60
            and package['status'] == 'verified_prepared_not_submitted' and package['preparation'] == bind(preparation)
            and package['archive'] == prep['source_bundle'] and package['actual_CUDA'] is False
            and package['no_raw_human_trials_or_exact_targets'] is True,
            'Original target-informed diagnostic package or scientific scope differs')
    checked(prep['notebook'])
    checked(prep['goal'])
    state, proof_doc = read(terminal), read(server)
    saved = state['jobs'][job['job']]
    proof, = proof_doc['jobs']
    source = job['bundle_input']
    access = saved['preflight']['datasets'][source['ref'].split('/')[-1]]
    require(state['run_id'] == job['run_id'] and Path(state['jobs_manifest']).resolve() == manifest
            and set(state['jobs']) == {job['job']} and saved['status'] in ('COMPLETE','ERROR','FAILED','CANCELLED','CANCEL_ACKNOWLEDGED')
            and proof_doc['schema'] == 'official_private_GPU_exact_submission_review_v1'
            and proof_doc['status'] == 'verified' and proof_doc['jobs_manifest_sha256'] == prep['jobs_manifest']['sha256']
            and proof['ref'] == saved['ref'] == job['kernel_slug'] and proof['version'] == saved['version_number'] == 1
            and proof['is_private'] is True and proof['enable_gpu'] is True and proof['requested_machine'] == 'NvidiaTeslaT4'
            and proof['source_fingerprint'] == saved['source_fingerprint'] == prepare_job(job)[2]
            == prep['notebook_source_fingerprint'] and saved['preflight']['ok'] is True
            and access['is_private'] is True and access['access'] == 'ok'
            and source['is_private'] is True and source['version'] == access['version'] == 1
            and source['sha256'] == job['bundle_sha256'] and source['ref'].split('/')[0] == job['account'],
            'Official private GPU exact version or terminal state differs')
    inv = WindowsArtifactInventory(work/'artifact_inventory'/f"{job['job']}.json",job,saved,work)
    require(inv.value['backup_complete'] is True and inv.value['session_status'] == saved['status']
            and not inv.unavailable and not inv.value.get('listing_stale'),
            'All exact-version available artifacts must be preserved and hash-verified')
    return prep, job, old, package_path, saved, proof, inv


def verify_source(prep, job, inv, temporary):
    prefix = 'wang_code/'+job['bundle_sha256'][:16]+'/'
    with ZipFile(checked(prep['source_bundle'])) as archive:
        manifest_bytes = archive.read('source_manifest.json')
        manifest = json.loads(manifest_bytes)
        names = archive.namelist()
        members = manifest['files']
        require(manifest['schema'] == 'goal38_K3_image_oracle_immutable_source_v1'
                and set(names) == set(members)|{'source_manifest.json'} and len(names) == len(set(names))
                and sha256(manifest_bytes).hexdigest() == job['source_manifest_sha256']
                and manifest['derived_coarse_behavior_conditioned_rates'] is True
                and all(manifest[key] is False for key in ('contains_human_data','human_outcomes_included',
                     'contains_vision_weights','human_response_targets_included'))
                and manifest['original_input_review_sha256'] == prep['preflight']['sha256']
                and inv.get(prefix+'source_manifest.json').read_bytes() == manifest_bytes,
                'Exact runtime source or absence of raw participant data not authenticated')
        for name,digest in members.items():
            member = safe_member(name)
            data = archive.read(name)
            require(sha256(data).hexdigest() == digest and sha(inv.get(prefix+name)) == digest,
                    'Published immutable member differs: '+name)
            if name.startswith(('oracle_input/','oracle_anchor/','validation_evidence/protected_kinetics/')):
                destination = temporary.joinpath(*member.parts)
                destination.parent.mkdir(parents=True,exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(data)
        require(all(sha(ROOT/name) == members[name] for name in REPLAY_SOURCES),
                'Local decoding sources differ from immutable submitted versions')
    return dict(source_archive=prep['source_bundle'],source_manifest_sha256=job['source_manifest_sha256'],
                published_source_members_verified=len(members),runtime_source_hashes={n:members[n] for n in REPLAY_SOURCES})


def exact_arrays(a,b):
    return (set(a) == set(b) and all(a[name].dtype == b[name].dtype
            and np.array_equal(a[name],b[name],equal_nan=True) for name in a))


def decode(raw, readout):
    validate_counts(raw,3)
    verify_rasters(raw,raw['pool_counts'],3)
    rates = causal_rates(raw['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50.)
    return rates,apply_policy(rates,raw['time_ms'],readout,window_ms=1000.)


def evidence_for(bundle,batch,phase):
    e = np.zeros((20,30,3),dtype=np.float64)
    bins = np.zeros_like(e)
    valid = [i for i,item in enumerate(batch['items']) if item is not None]
    g = oracle.GAIN
    if phase == ANCHOR:
        e = bundle['anchor'].copy()
        bins = e * g
    else:
        expected = bundle['payload']
        position = {int(i):n for n,i in enumerate(expected['indices'])}
        for slot in valid:
            i = position[batch['items'][slot]['index']]
            if phase == oracle.PARITY_PHASE:
                e[slot] = expected['neutral_evidence'][i]
                bins[slot] = e[slot] * g
            elif phase == oracle.DATA_PHASE:
                bins[slot] = expected['oracle_rates_hz'][i]
                e[slot] = bins[slot] / g
            else:
                raise ValueError('Unknown oracle phase')
    schedule = construct_schedule(bins,1.,offset_ms=1050.)
    require(not np.any(schedule[:500]) and not np.any(schedule[10500:])
            and not np.any(bins[sorted(set(range(20))-set(valid))]), 'Oracle input escaped clock or blank slots')
    return e,bins,schedule,valid


def verify_batch(inv,folder,job,bundle,batch,phase):
    cfg = oracle.configuration()
    expected,bins,schedule,slots = evidence_for(bundle,batch,phase)
    meta = inv.json(folder+'batch.json')
    physical = bundle['physical'].to_dict()
    require(all(meta[key] == value for key,value in dict(batch,setting=bundle['setting'],phase=phase).items())
            and meta['valid_slots'] == slots and meta['padded_slots'] == sorted(set(range(20))-set(slots))
            and meta['native_seed'] == cfg.seed and meta['raster_slot'] == 0
            and meta['model_sha256'] == bundle['setting']['mapping_sha256']
            and meta['evidence_case'] == bundle['setting']['evidence_case']
            and meta['evidence_capsule_sha256'] == job['image_oracle']['manifest_sha256']
            and meta['executed_physical_parameters'] == meta['circuit_parameters'] == physical
            and meta['input_window_ms'] == [50.,1050.] and meta['decision_readout_policy'] == job['decision_readout']
            and meta['selected_readout_backend'] == 'exact_case_locked_policy_v1'
            and meta['bin_boundaries_ms'] == (np.rint(np.linspace(50.,1050.,31)/.1)*.1).tolist()
            and set(meta['artifacts']) == BATCH_FILES | ({'replay_verification.json'} if phase != oracle.DATA_PHASE else set()),
            'Archived batch metadata, physical identity or artifacts differ')
    for name,ref in meta['artifacts'].items():
        inv.bound(folder+name,ref)
    receipt = meta['runtime_argument_receipt']
    relative = str(safe_member(receipt['relative_path']))
    path = OUTPUT+relative
    require(relative.startswith('argument_receipts/') and sha(inv.get(path)) == receipt['sha256'],
            'Actual serialized Brian2CUDA argument receipt changed')
    verify_receipt(inv,path,[physical]*20,schedule)
    raw = arrays(inv.get(folder+'activity.npz'))
    require(np.array_equal(raw['input_evidence'],expected) and float(raw['gain_hz']) == oracle.GAIN,
            'Actual native input evidence or gain differs')
    applied = arrays(inv.get(folder+'applied_rate_bins.npz'))
    require(exact_arrays(applied,dict(rates_hz=bins,active_slots=np.asarray(slots,dtype=np.int16)))
            and meta['applied_rate_bins_sha256'] == oracle.digest_array(bins),
            'Actual applied rate bins differ from the committed program')
    rates,chosen = decode(raw,job['decision_readout'])
    require(exact_arrays(arrays(inv.get(folder+'selected_readout.npz')),chosen),
            'Locked choices did not reproduce exactly from raw integer counts')
    diagnostic = {f'h{h:g}_{key}':v for h in THRESHOLDS for key,v in
                  threshold_readout(rates,raw['time_ms'],threshold_hz=h,stimulus_on_ms=50.).items()}
    require(same_arrays(arrays(inv.get(folder+'readout.npz')),diagnostic),
            'Diagnostic threshold readout did not reproduce')
    return raw,chosen,slots,bins


def number_or_none(value, scale=1.):
    return float(value)/scale if np.isfinite(value) else None


def readout_values(decoded,slot):
    return dict(choice=int(decoded['choice'][slot]),tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]),
                L_s=number_or_none(decoded['neural_latency_ms'][slot],1000.),
                gap_hz=number_or_none(decoded['confidence_rate_gap_hz'][slot]))


def historical(old,plan,readout):
    expected = {item['index']:item for batch in plan['batches'] for item in batch['items'] if item is not None}
    original_groups = {r['archived_batch']:r for r in old['original_activity_and_selected_readout']}
    jobs = read(checked(old['original_jobs']))['jobs']
    parent = next(j for j in jobs if j['kernel_slug'] == oracle.REF)
    original = {}
    with checked(old['original_endpoint']).open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['repeat'] == 0 and row['index'] in expected:
                require(row['index'] not in original, 'Duplicate protected endpoints')
                original[row['index']] = row
    require(set(original) == set(expected) and len(original_groups) == 22
            and set(original_groups) == {item['parent_path']['batch'] for item in expected.values()},
            'Exact 22 archived groups and 60 matched endpoints required')
    by_group = {}
    for idx,entry in original_groups.items():
        raw = arrays(byte_checked(entry['activity']))
        chosen = arrays(byte_checked(entry['selected_readout']))
        _,rebuilt = decode(raw,readout)
        require(exact_arrays(chosen,rebuilt), 'Protected source readout did not replay')
        by_group[idx] = (raw,chosen)
    for idx,item in expected.items():
        p = item['parent_path']
        archived = original[idx]
        old_item = parent['native_plan']['batches'][p['batch']]['items'][p['slot']]
        _,chosen = by_group[p['batch']]
        require(all(item[k] == archived[k] == old_item[k] for k in IDENTITY)
                and archived['physical_native_path'] == p and archived['native_seed'] == oracle.SEED
                and archived['setting'] == plan['scope']['original_parent_setting']
                and all(archived[k] == value for k,value in readout_values(chosen,p['slot']).items()),
                'Protected historical identity or readout changed')
    return original,by_group


def exact_slot(raw,chosen,old_raw,old_chosen,slot):
    require(float(raw['gain_hz']) == float(old_raw['gain_hz']) == oracle.GAIN
            and np.array_equal(raw['time_ms'],old_raw['time_ms'])
            and np.array_equal(raw['pool_counts'][slot],old_raw['pool_counts'][slot])
            and np.array_equal(raw['input_evidence'][slot],old_raw['input_evidence'][slot])
            and exact_arrays({k:v[slot] for k,v in chosen.items()},{k:v[slot] for k,v in old_chosen.items()}),
            'Packed neutral slot differs from the actual preserved protected trajectory')
    if slot == 0:
        for prefix in ('raster','raster_i'):
            def ordered(record):
                a = [record[prefix+'_'+name] for name in ('indices','times_ms','trial_ids','pool_ids')]
                order = np.lexsort((a[3],a[2],a[0],np.rint(a[1]/.1).astype(np.int64)))
                return [value[order] for value in a]
            require(all(np.array_equal(x,y) for x,y in zip(ordered(raw),ordered(old_raw),strict=True)),
                    'Packed retained slot-0 raster differs from actual historical raster')


def inspect_gates(inv,job,report,bundle,source,workers):
    cfg = oracle.configuration()
    fixture_dir = source/'validation_evidence/protected_kinetics'
    index,task = load_index(fixture_dir,3)
    require(sha(fixture_dir/'index.json') == job['CPU_portable_index_sha256']
            and index['original_report']['sha256'] == job['synaptic_CPU_reference']['manifest_sha256'],
            'Pinned CPU fixture index changed')
    anchors = inv.json(OUTPUT+'anchor_parallel_approved.json')
    serial_dir = OUTPUT+'parallel_workers/gpu0/anchor_serial/'
    anchor = dict(index=oracle.ANCHOR_BATCH,items=job['protected_anchor']['items'])
    serial,selected,_,_ = verify_batch(inv,serial_dir,job,bundle,anchor,ANCHOR)
    serial_proof = oracle.verify_anchor(serial,selected,job,source)
    require(inv.json(serial_dir+'replay_verification.json') == serial_proof,
            'Exact original full serial anchor did not replay')
    serial_time = inv.json(OUTPUT+'parallel_workers/gpu0/anchor_serial.json')
    devices,checks,intervals,gates = [],{},[],[]
    for gpu,worker in enumerate(workers):
        folder = OUTPUT+f'parallel_workers/gpu{gpu}/'
        compiled = inv.json(folder+'compiled.json')
        payload = inv.json(OUTPUT+f'parallel_payload{gpu}.json')
        require(worker == inv.json(folder+'result.json') and worker['gpu'] == payload['gpu'] == gpu
                and worker['status'] == 'complete' and worker['assigned_buckets'] == oracle.ASSIGNMENT[str(gpu)]
                and worker['config'] == cfg.to_dict() == compiled['config'] and payload['job'] == embedded_job(job)
                and worker['physical_pci'] == compiled['physical_pci']
                and compiled['physical_parameters'] == report['physical_parameters'] == bundle['physical'].to_dict()
                and worker['gate_path'] == ('gpu_validation' if gpu == 0 else f'parallel_workers/gpu{gpu}/gpu_validation'),
                'Worker physical CUDA gate identity or transport changed')
        compiler = compiled['compile_check']
        require(compiler['passed'] is True and compiler['nvcc_cxx17_switches'] == 2 and compiler['cxx11_switches'] == 0,
                'Effective pinned host and CUDA compiler proof required')
        gate = cpu_cuda_gate(inv,job,worker,dict(compiled,gate_sha256=worker['gate_sha256']),(fixture_dir,index,task,None))
        gates.append(dict(gpu=gpu,cases=len(gate['cases']),gate_sha256=worker['gate_sha256']))
        devices.append(worker['physical_pci'])
        interval = inv.json(folder+'anchor_parallel.json')
        require(interval['index'] == serial_time['index'] == oracle.ANCHOR_BATCH and interval['phase'] == ANCHOR
                and interval['n'] == 20 and interval['directory'] == f'parallel_workers/gpu{gpu}/anchor_parallel'
                and serial_time['native_end'] <= interval['native_start'] < interval['native_end'],
                'Archived serial and concurrent execution order differs')
        intervals.append(interval)
        raw,chosen,_,_ = verify_batch(inv,folder+'anchor_parallel/',job,bundle,anchor,ANCHOR)
        proof = oracle.verify_anchor(raw,chosen,job,source)
        checks[str(gpu)] = native_equal(serial,raw)
        require(inv.json(folder+'anchor_parallel/replay_verification.json') == proof and checks[str(gpu)]['passed']
                and np.array_equal(raw['input_evidence'],serial['input_evidence']),
                'Protected original and exact concurrent anchors differ')
    overlap = min(r['native_end'] for r in intervals)-max(r['native_start'] for r in intervals)
    require(len(set(devices)) == 2 and overlap > 0 and anchors['status'] == 'verified'
            and anchors['exact_serial_parallel_checks'] == checks and anchors['physical_devices'] == devices
            and anchors['physical_overlap_seconds'] == overlap and anchors['technical_paths_not_scored'] is True,
            'Two distinct devices must perform an actually overlapping, bitwise-valid replay')
    return dict(physical_devices=devices,overlap_seconds=overlap,cpu_cuda_fixtures=gates,original_serial_anchor=serial_proof,
                exact_concurrent_anchors=checks,last_anchor_native_end=max(r['native_end'] for r in intervals))


def neutral_then_candidate(inv,job,bundle,execution,gate,protected,historical_groups):
    plan = bundle['plan']
    approval_path = OUTPUT+'packed_neutral_approved.json'
    approved = inv.json(approval_path)
    require(approved['status'] == 'verified' and execution['packed_neutral_proof_sha256'] == sha(inv.get(approval_path))
            and approved['candidate_paths_before_approval'] == 0 and approved['retained_technical_paths'] == 60
            and approved['original_full_anchor_proof_sha256'] == sha(inv.get(OUTPUT+'anchor_parallel_approved.json')),
            'All packed neutral paths must pass before any candidate')
    workers = execution['workers']
    old_rows,candidate,proof_rows,neutral_ends = {},{},[],[]
    for gpu,worker in enumerate(workers):
        prefix = OUTPUT+f'parallel_workers/gpu{gpu}/'
        neutral = inv.json(prefix+'neutral_finished.json')
        indices = oracle.ASSIGNMENT[str(gpu)]
        require(neutral['status'] == 'verified' and neutral['buckets'] == worker['neutral']
                and [r['index'] for r in worker['neutral']] == [r['index'] for r in worker['candidate']] == indices,
                'Each device must first replay its own three neutral packs')
        for row in worker['neutral']:
            i = row['index']
            path = f'parallel_workers/gpu{gpu}/neutral/batch_{i:04d}'
            folder = OUTPUT+path+'/'
            batch = plan['batches'][i]
            raw,chosen,slots,_ = verify_batch(inv,folder,job,bundle,batch,oracle.PARITY_PHASE)
            require(row['phase'] == oracle.PARITY_PHASE and row['directory'] == path and row['n'] == len(slots)
                    and gate['last_anchor_native_end'] <= row['native_start'] < row['native_end'],
                    'Full protected replay must precede every packed neutral path')
            retained,paths = [],[]
            for slot in slots:
                item = batch['items'][slot]
                j,p = item['index'],item['parent_path']
                old,old_readout = historical_groups[p['batch']]
                exact_slot(raw,chosen,old,old_readout,slot)
                require(j not in old_rows and p['slot'] == slot, 'Duplicate or changed neutral physical slot')
                old_rows[j] = protected[j]
                retained.append(j)
                paths.append(p)
            proof_file = folder+'replay_verification.json'
            require(inv.json(proof_file) == dict(status='verified',retained_indices=retained,original_parent_paths=paths),
                    'Saved neutral proof differs from the independent archived trajectory replay')
            proof_rows.append(dict(index=i,gpu=gpu,paths=len(retained),proof_sha256=sha(inv.get(proof_file)),
                                   proof_path=path+'/replay_verification.json'))
            neutral_ends.append(row['native_end'])
    require(sorted(proof_rows,key=lambda x:x['index']) == approved['buckets'] and len(old_rows) == 60,
            'All six packed neutral buckets and original slots must match')
    for worker in workers:
        for row in worker['candidate']:
            i = row['index']
            path = f'batches/batch_{i:04d}'
            require(row['phase'] == oracle.DATA_PHASE and row['directory'] == path
                    and max(neutral_ends) <= row['native_start'] < row['native_end'],
                    'Candidate CUDA work started before all six neutral packs completed')
            batch = plan['batches'][i]
            _,chosen,slots,bins = verify_batch(inv,OUTPUT+path+'/',job,bundle,batch,oracle.DATA_PHASE)
            require(row['n'] == len(slots), 'Candidate native paths differ')
            readout = job['decision_readout']
            for slot in slots:
                item = batch['items'][slot]
                j = item['index']
                require(j in old_rows and j not in candidate, 'Duplicate or unmatched image-specific candidate')
                identity = {key:item[key] for key in IDENTITY}
                candidate[j] = dict(identity, **readout_values(chosen,slot), native_seed=oracle.SEED,batch=i,slot=slot,
                    setting=bundle['setting'],image_specific_oracle_input=True,threshold_hz=readout['threshold_hz'],
                    readout_rule=readout['rule'],readout_dwell_ms=readout['dwell_ms'],readout_margin_hz=readout['margin_hz'],
                    readout_gate_fraction=readout['gate_fraction'],
                    physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=i,slot=slot,seed=oracle.SEED),
                    paired_baseline_native_path=item['parent_path'],applied_maximum_Hz=float(bins[slot].max()),
                    comparison_descriptive_only=True,eligible_as_final_model=False)
    require(set(candidate) == set(old_rows) == set(bundle['positions']) and len(candidate) == 60,
            'Exact all 60 candidate/reference identities are required')
    return candidate,old_rows,dict(verified_neutral_packed_buckets=6,neutral_paths_verified=60,
                                  neutral_paths_counted_as_candidate_data=0,all_neutral_paths_verified_before_candidates=True)


def completed(prep,job,old,server,inv,work):
    report = inv.json(OUTPUT+'report.json')
    result = inv.json(OUTPUT+'result.json')
    require(report['schema'] == 'goal38_K3_image_oracle_gpu_report_v1' and report['status'] == 'complete'
            and report['job'] == embedded_job(job) and report['result'] == result and report['worker_exit_code'] == 0
            and report['native_execution'] == oracle.BACKEND and report['cpu_fallback'] is False
            and report['scientific_status'] == 'paired_R0_paths_complete' and report['human_data_uploaded'] is False
            and report['config'] == oracle.configuration().to_dict() and result['status'] == 'complete'
            and result['planned_batches'] == 6 and result['planned_candidate_paths'] == result['actual_native_image_paths'] == 60
            and result['stage'] == oracle.DATA_PHASE and result['technically_valid_for_comparison'] is True
            and result['packed_neutral_approved'] is True and result['human_fit_accepted'] is False,
            'The native worker must complete the exact 60-image diagnostic')
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)}-{'report.json'}
    require(set(report['artifacts']) == published, 'Complete published worker artifact inventory differs')
    for name,ref in report['artifacts'].items():
        inv.bound(OUTPUT+str(safe_member(name)),ref)
    runtime = verify_pinned_worker(job,server,inv)
    execution = inv.json(OUTPUT+'parallel_execution.json')
    workers = execution['workers']
    require(execution['schema'] == oracle.BACKEND and execution['status'] == 'complete'
            and execution['dispatch'] == inv.json(OUTPUT+'parallel_dispatch.json') == oracle.ASSIGNMENT
            and execution['actual_extra_replay_paths_used_as_data'] == 0 and len(workers) == 2
            and sorted((r for worker in workers for r in worker['candidate']),key=lambda r:r['index']) == result['batches'],
            'Two-device candidate ownership or aggregation changed')
    with TemporaryDirectory(prefix='oracle_verify_source_',dir=work) as temp:
        source = Path(temp).resolve()
        source_proof = verify_source(prep,job,inv,source)
        bundle = oracle.preflight_job(job,source)
        require(bundle['plan'] == inv.json(OUTPUT+'native_plan.json'), 'Actual native plan differs from sealed package')
        protected,groups = historical(old,bundle['plan'],job['decision_readout'])
        gate = inspect_gates(inv,job,report,bundle,source,workers)
        cand,paired,parity = neutral_then_candidate(inv,job,bundle,execution,gate,protected,groups)
    changed = sum((cand[i]['choice'],cand[i]['tie'],cand[i]['timeout']) !=
                  (paired[i]['choice'],paired[i]['tie'],paired[i]['timeout']) for i in cand)
    return dict(source_proof=source_proof,pinned_runtime=runtime,native_data_paths=60,paired_protected_paths=60,
                changed_native_choice_states=changed,candidate_ties=sum(x['tie'] for x in cand.values()),
                candidate_timeouts=sum(x['timeout'] for x in cand.values()),
                candidate_choice_counts={str(key):value for key,value in sorted(Counter(x['choice'] for x in cand.values()).items())},
                physical_gates=gate,packed_neutral_proof=parity),cand,paired


def write_rows(path,rows):
    with path.open('x',encoding='utf8',newline='\n') as stream:
        for i in sorted(rows):
            stream.write(json.dumps(rows[i],allow_nan=False,sort_keys=True)+'\n')
    return bind(path)


def collect(preparation,digest,terminal,server,output):
    cpu,wall = time.process_time(),time.monotonic()
    preparation,terminal,server,output = [Path(p).resolve() for p in (preparation,terminal,server,output)]
    prep,job,old,package,saved,proof,inv = auth(preparation,digest,terminal,server)
    work = preparation.parent
    require(output.is_relative_to(work) and output.parent.is_dir() and not output.exists(),
            'Use fresh immutable output under the exact oracle run')
    common = dict(schema=SCHEMA,task='3class',preparation=bind(preparation),jobs_manifest=prep['jobs_manifest'],
                  offline_package_validation=bind(package),collector=bind(__file__),terminal=bind(terminal),
                  server_validation=bind(server),inventory=bind(inv.path),original_archive_endpoint=old['original_endpoint'],
                  published_files_rehashed=len(inv.verified),terminal_status=saved['status'],
                  target_informed_same_cohort_diagnostic=True,eligible_as_final_model=False,shared_connector_changed=False,
                  raw_human_rows_read=False,held_human_outcomes_scored=False,new_human_fits=0,human_fit_accepted=False)
    if saved['status'] == 'COMPLETE':
        body,cand,paired = completed(prep,job,old,proof,inv,work)
        record = dict(common,status='verified',**body)
    else:
        candidate_report = OUTPUT+'result.json'
        progress = inv.json(candidate_report) if candidate_report in inv.verified else None
        record = dict(common,status='verified_terminal_unscored',native_data_paths=None,paired_protected_paths=0,
                      saved_worker_result=progress)
    with state_lock(output.with_suffix('.lock')):
        require(not output.exists(),'Preserve earlier collection')
        output.mkdir()
        if record['status'] == 'verified':
            record['candidate_endpoint'] = write_rows(output/'candidate_endpoints.jsonl',cand)
            record['protected_endpoint'] = write_rows(output/'protected_R0_endpoints.jsonl',paired)
        record.update(actual_process_seconds=time.process_time()-cpu,actual_wall_seconds=time.monotonic()-wall)
        path = output/'comparison.json'
        write_json(path,record)
    return bind(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('preparation','terminal','server','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--preparation-sha256',required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.preparation,args.preparation_sha256,args.terminal,args.server,args.output)))


if __name__ == '__main__':
    main()
