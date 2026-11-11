"""Independently collect the sealed four-choice Goal38 image oracle."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import time
from types import ModuleType
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import THRESHOLDS
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.dual_gpu import native_equal
from bridge.schedule import construct_schedule
from decision.protected_kinetic_validation import load_index
from decision.readout import causal_rates, threshold_readout
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, cpu_cuda_gate, same_arrays
from tools.collect_goal38_k3_image_oracle import (
    ANCHOR, BATCH_FILES, IDENTITY, REPLAY_SOURCES as K3_REPLAY_SOURCES, checked, exact_arrays,
    readout_values, require, write_rows,
)
from tools.goal38_k4_oracle_worker_source import MODULE, render
from tools.verify_goal38_k4_oracle_serializer_retry import corrected_worker
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
PARENT = ROOT / 'tools/collect_goal38_k3_image_oracle.py'
PARENT_SHA = 'e1982566a8f567f8c09aaf3e4b9c54175df2c2a06a90408dec7f29ab353c281c'
EXPECTED_PREP = '39063286fd5bcc79b2e45ead0484fcc019266713ae9c64b8179586298b807ad9'
EXPECTED_PACKAGE = 'd8de0365e40f6c0141c22b1c90fbb78b5289e131da00d584dbe42f653d93fa43'
SCHEMA = 'verified_goal38_K4_image_oracle_R0_v1'
REPLAY_SOURCES = K3_REPLAY_SOURCES[1:]
REPLAY_NODES = ('auth', 'decode', 'evidence_for', 'verify_batch', 'exact_slot', 'inspect_gates',
                'neutral_then_candidate', 'completed', 'collect')


def worker_contract():
    module = ModuleType('goal38_k4_oracle_archive_contract')
    module.__file__ = str(ROOT / MODULE)
    source = render()
    exec(compile(source, MODULE, 'exec'), module.__dict__)
    return module, sha256(source).hexdigest()


oracle, WORKER_SHA = worker_contract()


def repaired_worker_sha(prep, package):
    ref = prep.get('serializer_repair')
    if ref is None:
        require('serializer_repair' not in package, 'Unregistered serializer repair')
        return None
    proof = read(checked(ref))
    failed = read(checked(proof['failure']))
    original = read(checked(proof['failed_preparation']))
    worker = checked(proof['worker_source'])
    require(package.get('serializer_repair') == ref
            and proof['schema'] == 'goal38_K4_oracle_serializer_retry_proof_v1'
            and proof['status'] == 'verified_offline_no_remote_actions'
            and proof['failed_preparation']['sha256'] == EXPECTED_PREP
            and proof['original_worker_sha256'] == WORKER_SHA
            and proof['locked_guard_failure_reproduced'] is True and proof['serializer_tested_actual_anchor'] is True
            and proof['exact_native_and_archived_metadata'] is True and proof['new_native_paths'] == proof['new_fits'] == 0
            and proof['archived_replay']['status'] == 'verified'
            and failed['status'] == 'verified_cause_preserved' and failed['native_image_paths'] == 0
            and original['input_preparation'] == prep['input_preparation']
            and original['offline_worker_verification'] == prep['offline_worker_verification']
            and worker.read_bytes() == corrected_worker(render()),
            'The registered K4 retry changes more than verified serializer metadata')
    return proof['worker_source']['sha256']


def load_local_contract(preparation, digest):
    require(sha(preparation) == digest and preparation.is_relative_to(WORK),
            'Exact sealed K4 oracle preparation required')
    prep = read(preparation)
    job, = read(checked(prep['jobs_manifest']))['jobs']
    old = read(checked(prep['input_preparation']))
    offline = read(checked(prep['offline_worker_verification']))
    package_path = preparation.parent / 'package_validation_01.json'
    package = read(package_path)
    repair = repaired_worker_sha(prep, package)
    require(repair is not None or (digest == EXPECTED_PREP and sha(package_path) == EXPECTED_PACKAGE),
            'Exact original or technically repaired K4 package validation required')
    require(prep['schema'] == 'goal38_K4_image_oracle_notebook_preparation_v1'
            and prep['status'] == 'prepared_not_submitted' and prep['task'] == oracle.TASK
            and prep['source_bundle'] == dict(path=job['bundle_path'], sha256=job['bundle_sha256'])
            and prep['native_paths_planned'] == job['new_native_image_paths'] == oracle.PATHS
            and prep['native_candidate_batches'] == prep['technical_packed_batches'] == oracle.PACKS
            and job['native_execution'] == oracle.BACKEND and job['stage'] == oracle.DATA_PHASE
            and job['expected_checkpoint_sha256'] == {oracle.TASK: oracle.PROTECTED[oracle.TASK]['checkpoint']}
            and job['candidate_eligible_as_final_model'] is False and job['connector_weights_changed'] is False
            and job['same_cohort_target_informed'] is True and job['contains_coarse_aggregate_behavior'] is True
            and all(job[key] is False for key in ('raw_human_records_included', 'human_data_uploaded', 'snn_training',
                                                'recurrent_fitting', 'human_fitting', 'coupling_fitting'))
            and old['schema'] == 'goal38_K4_image_oracle_offline_preparation_v1'
            and old['status'] == 'prepared_not_submitted' and old['planned_candidate_paths'] == oracle.PATHS
            and old['original_groups'] == oracle.ORIGINAL_GROUPS and old['no_upload'] is True
            and offline['preparation'] == prep['input_preparation'] and offline['rendered_worker_sha256'] == WORKER_SHA
            and package['schema'] == 'goal38_K4_image_oracle_package_validation_v1'
            and package['status'] == 'verified_offline_not_submitted' and package['preparation'] == bind(preparation)
            and package['archive'] == prep['source_bundle'] and package['notebook'] == prep['notebook']
            and package['source_manifest_sha256'] == prep['source_manifest_sha256'] == job['source_manifest_sha256']
            and package['actual_cuda_checked'] is False and package['raw_human_data_included'] is False
            and package['derived_coarse_behavior_included'] is True and package['portable_imports'] is True,
            'Exact K4 diagnostic package, checkpoint or supervision scope differs')
    checked(prep['notebook'])
    checked(prep['pinned_parent'])
    return prep, job, old, package_path


def verify_source(prep, job, inv, temporary):
    prefix = 'wang_code/' + job['bundle_sha256'][:16] + '/'
    package = read(Path(prep['package_validation_path']))
    repair = repaired_worker_sha(prep, package)
    worker_sha = repair or WORKER_SHA
    with ZipFile(checked(prep['source_bundle'])) as archive:
        manifest_bytes = archive.read('source_manifest.json')
        manifest = json.loads(manifest_bytes)
        members = manifest['files']
        names = archive.namelist()
        require(manifest['schema'] == 'goal38_K4_image_oracle_immutable_source_v1' and manifest['task'] == oracle.TASK
                and set(names) == set(members) | {'source_manifest.json'} and len(names) == len(set(names))
                and sha256(manifest_bytes).hexdigest() == job['source_manifest_sha256']
                and members[MODULE] == worker_sha and manifest['derived_coarse_behavior_conditioned_rates'] is True
                and (repair is None or manifest.get('serializer_repair_sha256') == prep['serializer_repair']['sha256'])
                and all(manifest[key] is False for key in ('contains_human_data', 'human_outcomes_included',
                                                         'contains_vision_weights', 'human_response_targets_included'))
                and manifest['local_input_preparation_sha256'] == prep['input_preparation']['sha256']
                and manifest['offline_worker_proof_sha256'] == prep['offline_worker_verification']['sha256']
                and (inv is None or inv.get(prefix+'source_manifest.json').read_bytes() == manifest_bytes),
                'Exact K4 runtime source and privacy bindings changed')
        for name, digest in members.items():
            member = safe_member(name)
            data = archive.read(name)
            require(sha256(data).hexdigest() == digest and (inv is None or sha(inv.get(prefix+name)) == digest),
                    'An immutable source member differs: '+name)
            if name.startswith(('oracle_input/', 'oracle_anchor/', 'validation_evidence/protected_kinetics/')):
                target = temporary.joinpath(*member.parts).resolve()
                require(target.is_relative_to(temporary), 'Package member escaped scoped scratch')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
        require(all(sha(ROOT/name) == members[name] for name in REPLAY_SOURCES),
                'Local decoding sources differ from the immutable runtime sources')
    return dict(source_archive=prep['source_bundle'], source_manifest_sha256=job['source_manifest_sha256'],
                published_source_members_verified=len(members) if inv is not None else 0,
                sealed_source_members_verified=len(members),
                runtime_source_hashes={name:members[name] for name in (MODULE, *REPLAY_SOURCES)})


def physical_group(path):
    return path['ref'], path['version'], path['batch']


def historical(old, plan, readout):
    expected = {item['index']:item for batch in plan['batches'] for item in batch['items'] if item is not None}
    entries = {(row['archived_ref'], row['archived_version'], row['archived_batch']):row
               for row in old['original_activity_and_selected_readout']}
    jobs = {row['kernel_slug']:row for row in read(checked(old['original_jobs']))['jobs'] if row['tasks'] == [oracle.TASK]}
    inventories = {}
    for ref in old['original_inventories']:
        inv = read(checked(ref))
        require(inv['backup_complete'] and inv['session_status'] == 'COMPLETE' and inv['version_number'] == 1
                and inv['ref'] not in inventories, 'Original historical inventory is incomplete or repeated')
        inventories[inv['ref']] = (ref, {row['name']:row for row in inv['files']})
    require(set(inventories) == set(jobs) == set(oracle.REFS), 'Expected exactly the three preserved original K4 shards')
    original = {}
    with checked(old['original_endpoint']).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            if row['repeat'] == 0 and row['index'] in expected:
                require(row['index'] not in original, 'Duplicate protected endpoints')
                original[row['index']] = row
    group_items = defaultdict(list)
    for item in expected.values():
        group_items[physical_group(item['parent_path'])].append(item)
    require(set(original) == set(expected) and len(expected) == oracle.PATHS
            and set(group_items) == set(entries) and len(entries) == oracle.ORIGINAL_GROUPS,
            'Exact 32 archived groups and 80 matched endpoints required')

    @lru_cache(maxsize=4)
    def archived_arrays(group):
        entry = entries[group]
        return arrays(checked(entry['activity'])), arrays(checked(entry['selected_readout']))

    for group, items in group_items.items():
        ref, version, batch = group
        entry, (inventory_ref, files) = entries[group], inventories[ref]
        require(entry['inventory'] == inventory_ref and version == 1, 'Original group inventory binding changed')
        for name, kind in [('activity.npz', 'activity'), ('selected_readout.npz', 'selected_readout'), ('batch.json', 'batch_metadata')]:
            member = files[f'human_outputs/batches/batch_{batch:04d}/{name}']
            require(entry[kind] == dict(path=member['local_path'], sha256=member['sha256']), 'Archived member identity changed')
        raw, selected = archived_arrays(group)
        _, rebuilt = decode(raw, readout)
        require(exact_arrays(selected, rebuilt), 'Protected source readout did not replay')
        meta = read(checked(entry['batch_metadata']))
        archived_batch = jobs[ref]['native_plan']['batches'][batch]
        require(meta['native_seed'] == oracle.SEED and meta['decision_readout_policy'] == readout
                and meta['setting'] == archived_batch['setting'] == plan['scope']['original_parent_setting'],
                'Original protected batch physical setting changed')
        for item in items:
            archived, path = original[item['index']], item['parent_path']
            slot = path['slot']
            old_item = archived_batch['items'][slot]
            require(old_item == meta['items'][slot] and all(item[k] == archived[k] == old_item[k] for k in IDENTITY)
                    and archived['physical_native_path'] == path and path['seed'] == archived['native_seed'] == oracle.SEED
                    and archived['setting'] == archived_batch['setting']
                    and all(archived[k] == value for k, value in readout_values(rebuilt, slot).items()),
                    'Protected historical identity or readout changed')
    return original, archived_arrays


EDITS = {
    'decode': (('validate_counts(raw,3)', 'validate_counts(raw,oracle.K)'),
               ("verify_rasters(raw,raw['pool_counts'],3)", "verify_rasters(raw,raw['pool_counts'],oracle.K)")),
    'evidence_for': (('(20,30,3)', '(20,30,oracle.K)'),),
    'inspect_gates': (('load_index(fixture_dir,3)', 'load_index(fixture_dir,oracle.K)'),),
    'neutral_then_candidate': (
        ("approved['retained_technical_paths'] == 60", "approved['retained_technical_paths'] == oracle.PATHS"),
        ('its own three neutral packs', 'its own four neutral packs'),
        ("historical_groups[p['batch']]", 'historical_groups(physical_group(p))'),
        ('len(old_rows) == 60', 'len(old_rows) == oracle.PATHS'),
        ('All six packed neutral', 'All eight packed neutral'),
        ('all six neutral packs completed', 'all eight neutral packs completed'),
        ('len(candidate) == 60', 'len(candidate) == oracle.PATHS'),
        ('all 60 candidate/reference', 'all 80 candidate/reference'),
        ('verified_neutral_packed_buckets=6,neutral_paths_verified=60',
         'verified_neutral_packed_buckets=oracle.PACKS,neutral_paths_verified=oracle.PATHS'),
    ),
    'completed': (
        ('goal38_K3_image_oracle_gpu_report_v1', 'goal38_K4_image_oracle_gpu_report_v1'),
        ("report['config'] == oracle.configuration().to_dict()", "report['schedules_encode_coarse_aggregate_behavior'] is True\n"
         "            and report['held_generalization_established'] is False\n"
         "            and report['config'] == oracle.configuration().to_dict()"),
        ("result['planned_batches'] == 6", "result['planned_batches'] == oracle.PACKS"),
        ("result['actual_native_image_paths'] == 60", "result['actual_native_image_paths'] == oracle.PATHS"),
        ('exact 60-image diagnostic', 'exact 80-image diagnostic'),
        ('native_data_paths=60,paired_protected_paths=60', 'native_data_paths=oracle.PATHS,paired_protected_paths=oracle.PATHS'),
    ),
    'collect': (("schema=SCHEMA,task='3class'", 'schema=SCHEMA,task=oracle.TASK'),),
}


def load_replay_core():
    raw = PARENT.read_bytes()
    require(sha256(raw).hexdigest() == PARENT_SHA, 'The immutable K3 collector changed')
    source = raw.decode('utf-8')
    nodes = {node.name:node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    blocks = []
    for name in REPLAY_NODES:
        block = dedent(ast.get_source_segment(source, nodes[name]))
        if name == 'auth':
            tail = '\n    state, proof_doc = read(terminal), read(server)'
            require(block.count(tail) == 1, 'Pinned exact-version authentication tail differs')
            block = '''def auth(preparation, digest, terminal, server):
    prep, job, old, package_path = load_local_contract(preparation, digest)
    work = preparation.parent
    require(terminal == work/'terminal_deployment_01.json' and server == work/'server_submission_validation_01.json',
            'Exact immutable terminal and server submission audit paths required')
    manifest = checked(prep['jobs_manifest'])''' + tail + block.split(tail, 1)[1]
        for old, new in EDITS.get(name, ()):
            require(block.count(old) == 1, f'Expected one pinned replay adaptation in {name}: {old}')
            block = block.replace(old, new)
        blocks.append(block)
    exec(compile('\n\n'.join(blocks), str(Path(__file__).with_name('goal38_k4_oracle_replay_core.py')), 'exec'), globals())


load_replay_core()


def offline_check(preparation, digest):
    prep, job, old, package = load_local_contract(preparation, digest)
    with TemporaryDirectory(prefix='oracle_k4_offline_', dir=preparation.parent) as temporary:
        source = Path(temporary).resolve(strict=True)
        require(source.is_relative_to(preparation.parent), 'Offline scratch escaped the verified package')
        proof = verify_source(prep, job, None, source)
        bundle = oracle.preflight_job(job, source)
        fixture = source / 'validation_evidence/protected_kinetics'
        index, task = load_index(fixture, oracle.K)
        require(sha(fixture/'index.json') == job['CPU_portable_index_sha256']
                and index['original_report']['sha256'] == job['synaptic_CPU_reference']['manifest_sha256'],
                'Exact archived CPU fixture binding changed')
        protected, groups = historical(old, bundle['plan'], job['decision_readout'])
        for batch in bundle['plan']['batches']:
            expected, bins, _, slots = evidence_for(bundle, batch, oracle.PARITY_PHASE)
            for slot in slots:
                item = batch['items'][slot]
                original, selected = groups(physical_group(item['parent_path']))
                require(np.array_equal(expected[slot], original['input_evidence'][slot])
                        and np.array_equal(bins[slot], original['input_evidence'][slot]*oracle.GAIN)
                        and oracle.slot_proof(original, selected, slot) == item['neutral_expected'],
                        'The exact matched physical slot differs from portable neutrality')
    return dict(status='verified_offline_no_native_execution', task=oracle.TASK, protected_paths=len(protected),
                original_groups=oracle.ORIGINAL_GROUPS, original_shards=len(oracle.REFS), packed_groups=oracle.PACKS,
                cpu_fixture_cases=len(task['cases']), exact_full_anchor_reconstructed=True,
                sealed_source_members=proof['sealed_source_members_verified'], package=bind(package),
                raw_human_rows_read=False, new_native_paths=0)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--preparation-sha256', required=True)
    parser.add_argument('--offline-check', action='store_true')
    for name in ('terminal', 'server', 'output'):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    if args.offline_check:
        result = offline_check(args.preparation.resolve(), args.preparation_sha256)
    elif all(getattr(args, name) for name in ('terminal', 'server', 'output')):
        result = collect(args.preparation, args.preparation_sha256, args.terminal, args.server, args.output)
    else:
        parser.error('terminal collection requires --terminal, --server and --output')
    print(json.dumps(result))
