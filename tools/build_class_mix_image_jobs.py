"""Prepare two private disjoint TRAIN-only connector probes; never submit."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import lzma
import shutil
import sys
import time
import zipfile

import nbformat
import numpy as np

from tools.build_nmda_charge_image_jobs import read, sha, bind, BOOT
from tools.class_mix_native_sources import worker, validation, collector, controller
from tools.kaggle_parallel_vision import write_json
from behavioral.research.class_mix_image_plan import make_plan, BACKEND
from bridge.class_mix_capsule import EvidenceCapsule

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'
DESIGN = ROOT / 'research/POST_RELU_CLASS_MIX_NATIVE_20261103_v29.json'
OLD = ROOT / 'dist/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/jobs_manifest.json'
PROTOCOL = ROOT.parent / 'work/pooled_human_fit_20261101/protocol_01.json'


def assemble(parent, destination, portable, extra):
    current = {p.relative_to(ROOT).as_posix(): p for folder in ('decision', 'bridge', 'behavioral')
               for p in (ROOT / folder).rglob('*.py')}
    cpu = BASE / 'nmda_charge_CPU_reference_01'
    current.update({'validation_evidence/nmda_charge/' + p.relative_to(cpu).as_posix(): p
                    for p in cpu.rglob('*') if p.is_file()})
    current.update(extra)
    if sha(parent['bundle_path']) != parent['bundle_sha256']:
        raise ValueError('Frozen reference source changed')
    with zipfile.ZipFile(parent['bundle_path']) as old:
        source = json.loads(old.read('source_manifest.json'))
        if any(source[k] for k in ('contains_human_data', 'human_outcomes_included', 'contains_vision_weights')):
            raise ValueError('Original source must exclude humans/vision weights')
        files = dict(source['files']); files.update({n: sha(p) for n, p in current.items()})
        manifest = dict(schema='private_human_ownTRAIN_class_mix_native_source_v29', files=files,
            retained_parent_bundle_sha256=parent['bundle_sha256'],
            contains_human_data=False, human_outcomes_included=False, contains_vision_weights=False,
            human_response_targets_included=False, raw_human_records_included=False,
            contains_human_TRAIN_learned_connector=True, frozen_visual_head_unchanged=True,
            human_training_scope='One source0 ownTRAIN global post-ReLU4x4 matrix; raw targets remain local',
            fixed_SNN=True, fixed_recurrent_Wang=True, connector_weights_changed=True)
        with zipfile.ZipFile(destination, 'x', zipfile.ZIP_STORED) as new:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3; info.external_attr = 0o600 << 16
                src = current[name].open('rb') if name in current else old.open(name)
                with src, new.open(info, 'w') as dst:
                    state = hashlib.sha256()
                    for block in iter(lambda: src.read(1024 * 1024), b''):
                        state.update(block); dst.write(block)
                if state.hexdigest() != files[name]:
                    raise ValueError('Source member bytes changed')
            new.writestr('source_manifest.json', json.dumps(manifest, sort_keys=True, separators=(',', ':')))
    portable.mkdir()
    with zipfile.ZipFile(destination) as source:
        for name in [*files, 'source_manifest.json']:
            if name.startswith('wheelhouse/'):
                continue
            path = (portable / name).resolve()
            if not path.is_relative_to(portable.resolve()):
                raise ValueError('Unsafe portable source member')
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    return manifest


def build(stamp):
    cpu, tick = time.process_time(), time.monotonic()
    if DESIGN.exists():
        raise FileExistsError('Never overwrite prospective native registration')
    proof_path = BASE / 'K4_class_mix_CPU_TRAIN_review_01.json'; proof = read(proof_path)
    if proof['status'] != 'verified_CPU_proposal_only' or not proof['proposal_gate_passed']:
        raise ValueError('Independent TRAIN numerical proposal proof required')
    for fn, name in ((worker, 'behavioral/research/class_mix_image_gpu.py'),
                     (validation, 'behavioral/research/class_mix_image_validation.py'),
                     (collector, 'tools/collect_class_mix_images.py'),
                     (controller, 'tools/monitor_class_mix_images.py')):
        if (ROOT / name).read_bytes() != fn(ROOT):
            raise ValueError('Undeclared native stepping/proof change')
    parent = next(j for j in read(OLD)['jobs'] if j['job'] == 'wang-r10-4c-s0')
    original = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z'
    base_manifest = original / '4class_portable/evidence_inputs/manifest.json'
    base = read(base_manifest); protocol = read(PROTOCOL)
    fold = next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold'] == 0)
    with np.load(original / '4class_portable/evidence_inputs' / base['cases']['causal-kernel']['splits']['test_noisy']['relative_path'], allow_pickle=False) as z:
        sources = z['source_ids'].copy(); labels = z['labels'].copy()
    chosen = []
    for c in range(4):
        candidates = {str(sources[i]) for i in range(len(sources))
                      if labels[i] == c and str(sources[i]) in set(fold['train_ids'])}
        ordered = sorted(candidates, key=lambda s: hashlib.sha256(('class-mix-native-v29|seed0|' + s).encode()).hexdigest())
        if len(ordered) < 10:
            raise ValueError('Insufficient original balanced ownTRAIN sources')
        chosen.extend(ordered[:10])
    supports = []
    for shard in (0, 1):
        selected = {s for c in range(4) for s in chosen[c * 10 + shard * 5:c * 10 + shard * 5 + 5]}
        supports.append([i for i, s in enumerate(sources) if str(s) in selected])
    if any(len(s) != 100 for s in supports) or set(supports[0]) & set(supports[1]):
        raise ValueError('Two disjoint balanced100-image shards required')
    run = '20261031t201300z-class-mix-' + stamp
    target = ROOT / 'dist/kaggle_parallel_vision' / run
    work = ROOT.parent / 'work/kaggle_parallel_vision' / run
    if target.exists() or work.exists():
        raise FileExistsError('Preserve every prepared/submitted source')
    required = 2 * Path(parent['bundle_path']).stat().st_size + 2 * 100 * 4 * 1024**2 + 512 * 1024**2
    free = shutil.disk_usage(ROOT.anchor).free
    if required > free:
        raise OSError('Source/output/save forecast exceeds actual free storage')
    target.mkdir(parents=True); work.mkdir(parents=True)
    extra_root = work / 'new_payload'; extra_root.mkdir()
    matrix_path = extra_root / 'matrix.npy'
    with np.load(proof['matrix']['path'], allow_pickle=False) as z:
        matrix = z['matrix'].copy()
    np.save(matrix_path, matrix, allow_pickle=False)
    scope_path = extra_root / 'training_scope.json'
    write_json(scope_path, dict(schema='sanitized_ownTRAIN_class_mix_numerical_proof_v29', context='source_0',
        matrix_sha256=sha(matrix_path), original_ownTRAIN_signature=fold['train_signature'],
        independent_CPU_numerics_verified=True, raw_human_records_included=False,
        human_response_targets_included=False, native_fit_accepted=False,
        source_independent_review_sha256=sha(proof_path), learned_parameters=12))
    capsule_path = extra_root / 'manifest.json'
    write_json(capsule_path, dict(schema='human_ownTRAIN_post_ReLU_class_mix_v29', task='4class', context='source_0',
        reference_directory='evidence_inputs', reference_manifest_sha256=sha(base_manifest),
        identity=base['identity'], classes=base['classes'],
        upstream_visual_mapping_sha256=base['cases']['causal-kernel']['mapping_sha256'],
        fixed_scale95=base['cases']['causal-kernel']['positive_scale95'],
        matrix_path='matrix.npy', matrix_sha256=sha(matrix_path), training_scope_sha256=sha(scope_path),
        original_ownTRAIN_signature=fold['train_signature'], human_supervision_used=True,
        raw_human_records_included=False, human_response_targets_included=False,
        held_human_outcomes_used=False, native_effect_verified=False, SNN_training=False))
    invpath = original / 'artifact_inventory/wang-r10-4c-s0.json'
    entry = next(f for f in read(invpath)['files'] if f['name'] == 'human_outputs/batches/batch_0002/activity.npz')
    anchor = dict(relative_path='input_anchor/activity.npz', sha256=entry['sha256'],
        ref=parent['kernel_slug'], version=1, batch=2, source_inventory_sha256=sha(invpath))
    extra = {'class_mix_evidence/' + p.name: p for p in extra_root.iterdir()}
    extra['input_anchor/activity.npz'] = Path(entry['local_path'])
    bundle = target / 'source_4class.zip'; portable = work / '4class_portable'
    source = assemble(parent, bundle, portable, extra)
    cap = EvidenceCapsule(portable / 'class_mix_evidence', sha(capsule_path), '4class', parent['expected_checkpoint_sha256']['4class'])
    reference = parent['native_plan']['candidates'][0]
    owner = dict(context='source_0', original_ownTRAIN_signature=fold['train_signature'])
    design = dict(schema='prospective_paired_class_mix_full_Wang_ownTRAIN_pilot_v29',
        registered_at=datetime.now(timezone.utc).isoformat(), status='registered_before_upload_and_native',
        independent_CPU_review=bind(proof_path), CPU_result=bind(ROOT / 'research/POST_RELU_CLASS_MIX_CPU_RESULT_20261103_v29.json'),
        protocol=bind(PROTOCOL), cached_K4_reference_R10_bank=bind(original / 'verified_01/comparison.json'),
        source_selection='SHA256 class-mix-native-v29|seed0|source,10source/class from source0 TRAIN; all5noises; two disjoint5source/class shards',
        human_TRAIN_signature=fold['train_signature'], original_ownTRAIN_rows=11200,
        pilot_sources=40, pilot_images=200, actual_repeats_planned=3, new_native_paths_planned=600,
        formula='e(t)=ReLU(phiW_visual); new e(t)=e(t)M, globalnonnegative rowstochastic M,12freeparameters; no new q95/gain/circuit/readout fitting',
        interpretation='CPU CE improved while accuracy-pattern error worsened. Native effect unknown; no observer fitting before the original five nonworse guards. This is an explicit human-supervised connector comparator.',
        choice_policy=dict(metrics=['choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction'], nonworse_tolerance=1e-12,
            all_must_pass=True, original_human_human_margins_unchanged=True),
        observer_policy='Only if eligible: matched same-support ref/candidate current M1/time calibrations, original meanDT/RT/C and J; no held scoring.',
        prior_GPU_costs=bind(BASE / 'account_costs_after_recurrence_failure_01.json'),
        prior_local_costs=bind(BASE / 'class_mix_CPU_pilot_review_costs_01.json'), jobs={},
        held_outcomes_used=False, SNN_training=False, final_R10_confirmation=False,
        no_best_promotion=True, human_fit_accepted=False, goal_complete=False)
    jobs = []
    boot = BOOT.replace('behavioral.research.nmda_charge_image_gpu', 'behavioral.research.class_mix_image_gpu')
    boot = boot.replace("'brian2cuda==1.0b1'", "'brian2cuda==1.0b1','filelock==3.20.0'")
    for shard, account in enumerate(('ibrainbytes', 'barekati77')):
        plan = make_plan(cap, reference, owner, supports[shard], shard, 2)
        name = 'wang-mix-4c-s' + str(shard); directory = target / name; directory.mkdir()
        spec = dict(reference=reference, owner=owner, image_indices=supports[shard], shard_index=shard, shard_count=2)
        design['jobs'][name] = spec
        job = deepcopy(parent)
        for key in list(job):
            if key.startswith('current_'): job[key] = False
        for key in ('notebook_sha256','private_patch_input','private_patch_path','bundle_assembly',
                    'pilot_base_bundle_path','pilot_base_bundle_sha256','prior_gpu_attempts'):
            job.pop(key, None)
        digest = sha(bundle)
        job.update(job=name, account=account, profile=account, directory=str(directory),
            kernel_slug=account + '/' + name + '-' + stamp, run_id=run,
            stage='research_human_TRAIN_class_mix_native', family='Frozen SNN / human-TRAIN12parameter class mix / fixed full Wang',
            operation='paired_source0_TRAIN_R3_connector_control', native_plan=plan,
            current_class_mix_image_v29=True, current_trained_R10=False, native_execution=BACKEND,
            required_GPU_workers=2, recurrent_fitting=False, human_supervised_connector=True,
            snn_training=False, human_fitting=False, human_data_uploaded=False,
            class_mix_design=spec, circuit_variant='nmda_conductance_runtime_v29', changed_parameters=[],
            bundle_path=str(bundle), bundle_sha256=digest,
            bundle_input=dict(ref=account + '/wang-class-mix-source-' + digest[:12], file_name='class_mix_source.bin', version=1, sha256=digest, is_private=True),
            evidence_capsule=dict(relative_directory='class_mix_evidence', manifest_sha256=sha(capsule_path)),
            evidence_origin_manifest=str(portable / 'class_mix_evidence/manifest.json'), baseline_anchor=anchor,
            source_manifest_sha256=hashlib.sha256(json.dumps(source, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            source_publication_policy=dict(skip_only_wheelhouse=True, canonical_complete_source_retained_locally=True),
            nmda_CPU_reference=dict(relative_directory='validation_evidence/nmda_charge', manifest_sha256=sha(BASE / 'nmda_charge_CPU_reference_01/report.json')),
            prior_GPU_cost_ledger=design['prior_GPU_costs'], wall_seconds=43200,
            software_notebook_cap_seconds=None, no_automatic_retry=False, no_automatic_next_stage=True)
        job['expected_input_versions'] = {job['bundle_input']['ref'].split('/')[1]: dict(owner=account, version=1)}
        literal = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(',', ':')).encode())).decode()
        code = boot.replace('JOB_LITERAL', repr(literal)); ast.parse(code)
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# Human-TRAIN class mixing through fixed full Wang\nExplicit source0 TRAIN-only paired R3 pilot, not held validation or a final fit. No SNN training or human records uploaded.'),
            nbformat.v4.new_code_cell(code)], metadata={'kernelspec': dict(display_name='Python 3', language='python', name='python3')})
        path = directory / 'class_mix.ipynb'; nbformat.write(nb, path)
        job['notebook_sha256'] = sha(path); write_json(directory / 'job-spec.json', job)
        metadata = read(Path(parent['directory']) / 'kernel-metadata.json')
        metadata.update(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1], code_file=path.name,
                        dataset_sources=[job['bundle_input']['ref']], kernel_sources=[], competition_sources=[],
                        is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4')
        write_json(directory / 'kernel-metadata.json', metadata); jobs.append(job)
    scientific = ['bridge/class_mix_capsule.py', 'behavioral/research/class_mix_image_plan.py',
        'behavioral/research/class_mix_image_gpu.py', 'behavioral/research/class_mix_image_validation.py',
        'tools/class_mix_native_sources.py', 'tools/build_class_mix_image_jobs.py', 'tools/collect_class_mix_images.py']
    design['source_sha256'] = {name: sha(ROOT / name) for name in scientific}
    write_json(DESIGN, design)
    manifest = target / 'jobs_manifest.json'
    write_json(manifest, dict(schema='parallel_vision_jobs_v1', run_id=run, jobs=jobs))
    result = dict(status='prepared_not_submitted', jobs_manifest=bind(manifest), state=str(work / 'deployment.json'),
        registration=bind(DESIGN), native_paths_planned=600, canonical_batches=[len(j['native_plan']['batches']) for j in jobs],
        required_bytes=required, free_before_bytes=free, actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick, new_human_fits=0, goal_complete=False)
    write_json(work / 'preparation.json', result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stamp', default=datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%Sz'))
    print(json.dumps(build(p.parse_args().stamp)))
