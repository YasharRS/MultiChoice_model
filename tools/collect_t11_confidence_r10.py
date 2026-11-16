"""Reconstruct t11 endpoints from the archived first repeat and verified GPU shards."""

from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from behavioral.research.dual_gpu import native_equal
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools import build_t11_confidence_r10 as build
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal38_k3_pool_common_pilot import RATE, VARIABLES, classify, endpoint, full_argument_list
from tools.collect_goal38_paired_recurrence import arrays
from tools.collect_goal41_k3_focal_repeat import cpu_cuda_fixture, verify_archive_members
from tools.kaggle_parallel_vision import now, prepare_job, write_json
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


PREFIX = 'human_outputs/'
require = build.require
checked, bind, read, sha = (build.focal.checked, build.focal.bind, build.focal.read, build.focal.sha)


class OriginalInventory:
    def __init__(self, ref):
        self.info = read(checked(ref))

    def get(self, name):
        return build.focal.archive_artifact(self.info, name)


def proof(inv, folder, batch, job, expected, guards):
    name = folder + 'batch.json'
    meta = inv.json(name)
    seed = batch['native_seed']
    require(all(meta[k] == v for k,v in batch.items()) and meta['valid_slots'] == list(range(20))
            and not meta['padded_slots'] and meta['model_sha256'] == build.focal.worker.MAPPING
            and meta['circuit_parameters'] == batch['setting']['circuit']
            and meta['decision_readout_policy'] == job['decision_readout'] and meta['input_window_ms'] == [50., 1050.0],
            'Native batch metadata differs from exact stimulus, setting or physical assignment')
    for name, receipt in meta['artifacts'].items():
        require('/' not in name and '\\' not in name, 'Native artifact escaped its batch')
        inv.bound(folder+name, receipt)
    activity = inv.get(folder+'activity.npz')
    raw = arrays(activity)
    build.worker.validate_counts(raw, 3)
    require(np.array_equal(raw['input_evidence'], expected) and float(raw['gain_hz']) == build.focal.worker.GAIN,
            'Saved per-image physical evidence or gain changed')
    verify_rasters(raw, raw['pool_counts'], 3)
    compiled, receipt = (meta[k] for k in ('compiled_seed_receipt', 'runtime_argument_receipt'))
    base = PREFIX + compiled['relative_path']
    pci = meta['physical_pci']
    require(pci in guards and sha(inv.get(base)) == compiled['sha256'], 'Physical device or compiled receipt changed')
    if base not in guards[pci]:
        comp = inv.json(base)
        cfg = WangConfig(3, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.)
        source = inv.bound(base.removesuffix('compiled.json')+'generated_main.cu', comp['generated_main'])
        require(comp['seed'] == comp['rng_literal'] == seed and comp['physical_pci'] == pci
                and comp['config'] == cfg.to_dict()
                and re.findall(r'\brandom_number_buffer\.set_seed\s*\(\s*(\d+)ULL\s*\)',
                               source.read_text(encoding='utf-8')) == [str(seed)], 'Compiled RNG literal or model changed')
        guards[pci][base] = seed
    require(guards[pci][base] == seed, 'Registered seed differs from actual compiled binary')
    args = PREFIX + receipt['relative_path']
    require(sha(inv.get(args)) == receipt['sha256'], 'Native arguments receipt changed')
    full_argument_list(inv.json(args), VARIABLES, {RATE})
    require(verify_receipt(inv, args, [batch['setting']['circuit']]*20,
                           construct_schedule(expected, build.focal.worker.GAIN, offset_ms=1050.))['passed'],
            'Full runtime synapse or Hz readback differs')
    chosen = classify(raw, job['decision_readout'])
    saved = arrays(inv.get(folder+'selected_readout.npz'))
    require(set(saved) == set(chosen) and all(np.array_equal(saved[k], chosen[k], equal_nan=True) for k in chosen),
            'Saved choice or confidence evidence differs from independently decoded spikes')
    return raw, chosen, bind(activity), pci


def collect_shard(prep_ref, registration, origin):
    prep_path = checked(prep_ref)
    prep, work = read(prep_path), prep_path.parent
    manifest_path = checked(prep['jobs_manifest'])
    job, = read(manifest_path)['jobs']
    terminal_path, server_path = work/'terminal_deployment_01.json', work/'server_submission_validation_01.json'
    terminal, official = read(terminal_path), read(server_path)
    saved = terminal['jobs'][job['job']]
    server, = official['jobs']
    require(prep['registration'] == registration and prep['repeat_ids'] == job['repeat_ids']
            and terminal['run_id'] == prep['run_id'] == job['run_id'] and prep['raw_human_data_uploaded'] is False
            and official['status'] == 'verified' and official['jobs_manifest_sha256'] == prep['jobs_manifest']['sha256']
            and saved['status'] == 'COMPLETE' and saved['ref'] == server['ref'] == job['kernel_slug']
            and saved['version_number'] == server['version'] == job['expected_version_number'] == 1
            and saved['source_fingerprint'] == server['source_fingerprint'] == prepare_job(job)[2]
            and server['is_private'] and server['enable_gpu'] and server['requested_machine'] == 'NvidiaTeslaT4',
            'Verified terminal private exact v1 GPU run required')
    inventory = work/'artifact_inventory'/(job['job']+'.json')
    inv = WindowsArtifactInventory(inventory, job, saved, work)
    require(inv.value['backup_complete'] and inv.value['session_status'] == 'COMPLETE'
            and not inv.value['listing_stale'] and not inv.unavailable, 'Exact complete backup required')
    runtime = verify_pinned_worker(job, server, inv)
    source, archived_graph = verify_archive_members(inv, job, OriginalInventory(origin[-1]['original_t11_inventory']))
    plan, expected = build.build_plan(origin[1], origin[3], origin[4], tuple(job['repeat_ids']))
    require(plan == job['native_plan'] == inv.json(PREFIX+'native_plan.json'), 'Exact submitted and executed plans differ')
    return collect_spikes(inv, job, plan, expected, origin, source, runtime, archived_graph, prep_ref,
                          bind(terminal_path), bind(server_path), bind(inventory))


def collect_spikes(inv, job, plan, expected, origin, source, runtime, graph, prep, terminal, official, inventory):
    result, report = (inv.json(PREFIX+name+'.json') for name in ('result', 'report'))
    require(report['status'] == result['status'] == 'complete' and result['planned_batches'] == len(plan['batches'])
            and result['native_plan_sha256'] == plan['plan_sha256']
            and report['job'] == {k:v for k,v in job.items() if k != 'notebook_sha256'}
            and report['full_neurons_per_replica'] == 2000 and result['full_neurons_per_replica'] == 2000
            and report['technical_anchor_not_counted'] and result['human_rows_used'] is False,
            'Complete measured native execution required')
    return read_verified_spikes(inv, job, plan, expected, origin, source, runtime, graph, prep, terminal, official,
                                inventory, result, report)


def read_verified_spikes(inv, job, plan, expected, origin, source, runtime, graph, prep, terminal, official,
                         inventory, result, report):
    require(result['trial_count'] == 1620 and result['batches'] == sorted(result['batches'], key=lambda row: row['index'])
            and [row['index'] for row in result['batches']] == list(range(82)),
            'A physical batch was missing or duplicated')
    for name, receipt in report['artifacts'].items():
        inv.bound(PREFIX+name, receipt)
    reference = arrays(checked(origin[2]))
    approval = inv.json(PREFIX+'parallel_replay_approved.json')
    devices = approval['physical_devices']
    require(approval['status'] == 'verified' and len(devices) == len(set(devices)) == 2
            and approval['replay_paths_not_counted_as_extra_repetitions'] is True and approval['actual_input_batch'] == 0,
            'Approved dual device non-scoring archive replay required')
    guards = {pci:{} for pci in devices}
    anchors, gate_refs = [], []
    for gpu, pci in enumerate(devices):
        folder = PREFIX+f'gpu{gpu}_anchor/'
        child = inv.json(folder+'result.json')
        raw, _, _, actual_pci = proof(inv, folder+'replay/', plan['batches'][0], job, expected[0], guards)
        equality = native_equal(reference, raw)
        require(pci == actual_pci == child['physical_pci'] and child['repeat'] == 0 and child['status'] == 'complete'
                and equality['passed'] and equality == approval['checks'][gpu]['checks']
                and child['old_anchor'] == approval['checks'][gpu], 'Exact historical spike replay failed')
        gate_refs.append(cpu_cuda_fixture(inv, source, folder, job, child))
        anchor, = child['completed_batches']
        anchors.append(anchor)
    old_end = max(row['native_end'] for row in anchors)
    overlap = min(row['native_end'] for row in anchors)-max(row['native_start'] for row in anchors)
    require(overlap > 0 and approval['overlap_seconds'] == overlap and result['batches'][0] == anchors[0],
            'Archived replay must have physically overlapped on both GPUs')
    for leaf in ('activity.npz','selected_readout.npz','batch.json'):
        require(sha(inv.get(PREFIX+'batches/batch_0000/'+leaf)) == sha(inv.get(PREFIX+'gpu0_anchor/replay/'+leaf)),
                'Canonical technical anchor is not the verified GPU 0 replay')
    groups = build.worker.worker_batches(plan)
    dispatch = inv.json(PREFIX+'parallel_dispatch.json')
    require(dispatch == dict(groups=groups, replay_batch_index=0, replay_devices=[0,1],
                             native_plan_sha256=plan['plan_sha256']), 'Actual device dispatch differs')
    for group in groups:
        gpu, repeat = group['gpu'], group['repeat']
        child = inv.json(PREFIX+f'gpu{gpu}_repeat{repeat}/result.json')
        require(child['status'] == 'complete' and child['physical_pci'] == devices[gpu]
                and all(child[k] == v for k,v in group.items())
                and child['completed_batches'] == [result['batches'][i] for i in group['batches']],
                'Missing or mismatched native seed worker')
    endpoints, spike_refs = [], []
    for batch, ran, values in zip(plan['batches'][1:],result['batches'][1:],expected[1:],strict=True):
        number = batch['index']
        block = origin[3][(number-1) % 27]
        gpu, repeat, seed = ran['gpu'], ran['repeat'], batch['native_seed']
        require(ran['n'] == 20 and ran['technical_replay'] is False and ran['phase'] == batch['phase']
                and ran['seed'] == seed == build.SEEDS[repeat]
                and old_end <= ran['native_start'] < ran['native_end'], 'Missing fresh physical run or invalid execution clock')
        dest = PREFIX+f'batches/batch_{number:04d}/'
        _, chosen, spike_ref, gpu_pci = proof(inv, dest, batch, job, values, guards)
        require(gpu_pci == devices[gpu] == ran['physical_pci'], 'Scientific path assigned to the wrong physical GPU')
        spike_refs.append(spike_ref)
        for slot, (old, item) in enumerate(zip(block,batch['items'],strict=True)):
            require(item == build.focal.item(old['index'],repeat,slot), 'Native stimulus/slot association differs')
            path = dict(ref=job['kernel_slug'],version=1,batch=number,slot=slot,seed=seed)
            row = dict(old, **endpoint(chosen,slot))
            row.update(repeat=repeat,batch=number,native_seed=seed,phase=batch['phase'],physical_native_path=path)
            endpoints.append(row)
    return endpoints, dict(preparation=prep, terminal=terminal, official=official, inventory=inventory,
                           runtime=runtime, archived_graph=graph, physical_devices=devices, CPU_CUDA_fixtures=gate_refs,
                           technical_replay_overlap_s=overlap, repeats=job['repeat_ids'], paths=len(endpoints),
                           compressed_spike_batches=spike_refs, notebook_seconds=report['wall_seconds'])


def collect(index, output):
    start = perf_counter()
    index_ref = bind(index)
    spec = read(checked(index_ref))
    reg = spec['registration']
    locked = read(checked(reg))
    origin = build.original()
    require(locked['original'] == origin[-1] and locked['exact_circuit'] == origin[1] and len(spec['preparations']) == 3,
            'Original exact t11 physical inputs or target registration changed')
    shards, rows = [], [row for block in origin[3] for row in block]
    for prep in spec['preparations']:
        endpoints, record = collect_shard(prep, reg, origin)
        shards.append(record)
        rows.extend(endpoints)
    require(len(rows) == 5400 and Counter((r['index'],r['repeat']) for r in rows)
            == Counter((i,r) for i in range(540) for r in range(10)), 'Missing or duplicated real image repetition')
    for index, repeat_paths in groupby(sorted(rows,key=lambda row: row['index']), lambda r:r['index']):
        paths = [row['physical_native_path'] for row in repeat_paths]
        require(len({(p['seed'],p['slot']) for p in paths}) == 10, f'Nonunique per-image physical streams {index}')
    output.mkdir(parents=True, exist_ok=False)
    path = output/'t11_endpoints_R10.jsonl'
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        for row in sorted(rows,key=lambda row:(row['index'],row['repeat'])):
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    report = output/'verification.json'
    write_json(report, dict(schema='verified_exact_t11_full_confidence_R10_v1', status='verified',
                            dispatch_index=index_ref, registration=reg, source=bind(__file__), shards=shards,
                            endpoints=bind(path), native_paths=5400, new_native_paths=4860, archived_native_paths=540,
                            images=540, repeats_per_image=10, identical_frozen_input_schedules=True,
                            anchor_controls_not_counted=True, raw_human_data_read=False, verified_at=now(),
                            wall_seconds=perf_counter()-start))
    return bind(report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.index,args.output)))
