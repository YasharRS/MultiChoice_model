"""Prepare three private K3 class-column notebooks; this never uploads or submits."""
from __future__ import annotations

import argparse
import ast
import base64
from copy import deepcopy
import json
import lzma
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.class_column_plan import BACKEND, reconstruct_plan
from behavioral.research.class_column_contract import SOURCE_CONTRACT
from bridge.class_column_capsule import CHECKPOINT_SHA256, ClassColumnEvidenceCapsule
from tools.build_nmda_charge_image_jobs import BOOT as ORIGINAL_BOOT
from tools.kaggle_parallel_vision import write_json
from tools.prepare_class_column_pilot import digest

WORK = ROOT.parent / 'work'
ACCOUNTS = ('yasharrs', 'yshahir', 'aahm18766')
BOOT = ORIGINAL_BOOT.replace('behavioral.research.nmda_charge_image_gpu',
    'behavioral.research.class_column_gpu').replace(
    'validation_evidence/nmda_charge', 'validation_evidence/protected_kinetics')


def build(stamp: str, parent_jobs: Path, sources: Path, plans: Path,
          capsule_root: Path, membership: Path, goal: Path, proposal: Path) -> dict:
    if not re.fullmatch(r'\d{8}t\d{6}z', stamp) or 'JOB_LITERAL' not in BOOT:
        raise ValueError('Fresh UTC stamp and explicit worker boot required')
    parent_jobs, sources, plans, capsule_root, membership, goal, proposal = map(Path.resolve,
        (parent_jobs, sources, plans, capsule_root, membership, goal, proposal))
    source_record = json.loads((sources / 'assembly.json').read_text('utf-8'))
    plan_record = json.loads((plans / 'preparation.json').read_text('utf-8'))
    if (source_record['status'] != 'assembled_not_uploaded_or_submitted'
            or plan_record['status'] != 'plans_verified_not_submitted'
            or source_record['capsule_manifest_sha256'] != plan_record['capsule_manifest']['sha256']):
        raise ValueError('Only the prepared and matching source/plan identities may be built')
    parent = json.loads(parent_jobs.read_text('utf-8'))
    templates = {j['account']: j for j in parent['jobs'] if j['tasks'] == ['3class'] and j['account'] in ACCOUNTS}
    if set(templates) != set(ACCOUNTS):
        raise ValueError('Exactly three account-owned prior K3 notebooks required')
    capsule_path = capsule_root / 'class_column_evidence' / 'manifest.json'
    capsule = ClassColumnEvidenceCapsule(capsule_path.parent, digest(capsule_path), '3class', CHECKPOINT_SHA256)
    membership_record = json.loads(membership.read_text('utf-8'))
    if (membership_record.get('status') != 'verified' or membership_record.get('human_outcome_files_opened')
            or membership_record.get('held_human_outcomes_read') or membership_record.get('ownTRAIN_images') != 420):
        raise ValueError('Independent metadata-only ownTRAIN membership review required')
    run = 'goal35-class-column-' + stamp
    target = ROOT / 'dist' / 'kaggle_parallel_vision' / run
    work = WORK / 'kaggle_parallel_vision' / run
    if target.exists() or work.exists():
        raise FileExistsError('A distinct immutable run already exists; reconcile before building')
    # Each source was copied from this account's already verified private parent.
    jobs = []
    for repeat, account in enumerate(ACCOUNTS):
        record = source_record['jobs'][account]
        if digest(Path(record['path'])) != record['sha256']:
            raise ValueError('Source ZIP changed: ' + account)
        p = plan_record['repeat_shards'][str(repeat)]
        if digest(Path(p['path'])) != p['sha256']:
            raise ValueError('Native repeat design changed')
        prepared = json.loads(Path(p['path']).read_text('utf-8'))
        spec, plan = prepared['spec'], prepared['native_plan']
        job = deepcopy(templates[account])
        for name in list(job):
            if (name.startswith(('Ax_', 'class_shared_')) or name in (
                    'input_transfer_parameters', 'controlled_coupling_design',
                    'controlled_coupling', 'native_plan', 'notebook_sha256',
                    'bundle_input', 'input_program_version', 'objective_registration_sha256')):
                job.pop(name, None)
        name = f'wang-g35cc-3c-r{repeat}'
        directory = target / name
        source_ref = account + '/g35-column-src-' + record['sha256'][:12]
        job.update(job=name, account=account, profile=templates[account]['profile'],
            directory=str(directory), run_id=run, kernel_slug=account+'/'+name+'-'+stamp,
            stage='goal35_K3_class_column_five_point_native_pilot_R3',
            operation='actual_full_Wang_class_shared_column_pilot',
            family='human-TRAIN class-shared column connector with fixed SNN and t11 Wang',
            circuit_variant='class_column_fixed_t11_pilot_v35',
            native_execution=BACKEND, native_plan=plan, class_column_design=spec,
            class_column_native_v35=True, coupling_fitting=True,
            connector_weights_changed=True, human_supervised_connector=True,
            recurrent_fitting=False, snn_training=False, human_data_uploaded=False,
            human_fitting=False, raw_human_records_included=False,
            bundle_path=record['path'], bundle_sha256=record['sha256'],
            bundle_input=dict(ref=source_ref, file_name='goal35_column_source.bin',
                sha256=record['sha256'], is_private=True, version=1),
            expected_input_versions={source_ref.split('/')[1]:dict(owner=account, version=1)},
            expected_checkpoint_sha256={'3class':CHECKPOINT_SHA256},
            evidence_capsule=dict(relative_directory='class_column_evidence',
                manifest_sha256=digest(capsule_path)),
            evidence_origin_manifest=str(capsule_path),
            evidence_origin_manifest_sha256=digest(capsule_path),
            parent_anchor=spec['parent_anchor'], native_seed=plan['neural_seed'],
            native_control_paths=0, native_anchor_paths=0,
            new_native_image_paths=750, changed_parameters=[],
            required_GPU_workers=2, requested_machine_shape='NvidiaTeslaT4',
            gpu_required=True, wall_seconds=43200,
            software_notebook_cap_seconds=None, software_gpu_account_cap_seconds=None,
            no_automatic_next_stage=True, expected_version_number=1)
        reconstruct_plan(job, capsule)
        jobs.append(job)
    target.mkdir(parents=True)
    work.mkdir(parents=True)
    for job in jobs:
        directory = Path(job['directory'])
        directory.mkdir()
        encoded_job = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True,
            separators=(',', ':')).encode('utf-8'))).decode('ascii')
        body = BOOT.replace('JOB_LITERAL', repr(encoded_job))
        ast.parse(body)
        notebook = directory / 'native_images.ipynb'
        write_json(notebook, dict(nbformat=4, nbformat_minor=5,
            metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
            cells=[dict(cell_type='markdown', metadata={},
                source='# Full Wang K3 class-column pilot\nFive fixed class-shared points; original SNN and t11 recurrent dynamics.'),
                dict(cell_type='code', metadata={}, source=body, execution_count=None, outputs=[])]))
        job['notebook_sha256'] = digest(notebook)
        parent_dir = Path(templates[job['account']]['directory'])
        metadata = json.loads((parent_dir / 'kernel-metadata.json').read_text('utf-8'))
        metadata.update(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1],
            code_file=notebook.name, is_private=True, enable_gpu=True, enable_tpu=False,
            enable_internet=True, dataset_sources=[job['bundle_input']['ref']],
            kernel_sources=[], competition_sources=[], machine_shape='NvidiaTeslaT4')
        write_json(directory / 'kernel-metadata.json', metadata)
        write_json(directory / 'job-spec.json', job)
    source_hashes = {name:digest(ROOT/name) for name in SOURCE_CONTRACT}
    design_path = work / 'native_measurement_design.json'
    design = dict(schema='goal35_class_column_native_design_v1', status='prepared_not_submitted',
        run_id=run, jobs={j['job']:j['class_column_design'] for j in jobs},
        bindings=dict(ownTRAIN_source_membership=dict(path=str(membership),sha256=digest(membership)),
            goal=dict(path=str(goal),sha256=digest(goal)), proposal=dict(path=str(proposal),sha256=digest(proposal)),
            objective_registration=dict(path=str(proposal),sha256=digest(proposal))),
        source_sha256=source_hashes, new_native_paths=2250, raw_human_upload=False,
        held_human_outcomes_read=False, final_R10=False, goal_complete=False)
    write_json(design_path, design)
    manifest = target / 'jobs_manifest.json'
    write_json(manifest, dict(schema='parallel_vision_jobs_v1', run_id=run,
        round_id='20261031t201300z', stage=jobs[0]['stage'],
        native_measurement_design=dict(path=str(design_path),sha256=digest(design_path)), jobs=jobs))
    state = work / 'deployment.json'
    write_json(state, dict(schema='parallel_vision_deployment_v1', run_id=run,
        jobs_manifest=str(manifest), native_measurement_design=dict(path=str(design_path),sha256=digest(design_path)), status='prepared_not_submitted',
        jobs={j['job']:dict(ref=j['kernel_slug'], account=j['account'],
            profile=j['profile'], status='PREPARED_NOT_SUBMITTED', version_number=None) for j in jobs}))
    receipt = dict(schema='goal35_K3_class_column_job_preparation_v1',
        status='prepared_not_uploaded_or_submitted', run_id=run,
        jobs_manifest=dict(path=str(manifest), sha256=digest(manifest)),
        native_design=dict(path=str(design_path),sha256=digest(design_path)),
        state=str(state), source_assembly=dict(path=str(sources/'assembly.json'), sha256=digest(sources/'assembly.json')),
        plan_preparation=dict(path=str(plans/'preparation.json'), sha256=digest(plans/'preparation.json')),
        jobs=[dict(name=j['job'], account=j['account'], repeat=j['class_column_design']['repeat'],
            batches=len(j['native_plan']['batches']), native_paths=j['new_native_image_paths']) for j in jobs],
        new_GPU_jobs=0, human_outcomes_uploaded=False, execution_ready=False)
    write_json(work / 'preparation.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stamp', required=True)
    for key in ('parent-jobs', 'sources', 'plans', 'capsule-root', 'membership', 'goal', 'proposal'):
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    value = build(args.stamp, args.parent_jobs, args.sources, args.plans, args.capsule_root,
        args.membership,args.goal,args.proposal)
    print(json.dumps(dict(status=value['status'], run_id=value['run_id'], jobs=value['jobs']), sort_keys=True))
