"""Build two immutable private native Wang pilots; no upload or submission."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import nbformat
from behavioral.pilot.common import read, sha
from behavioral.research.native_critic_wang_plan import make_plan, reconstruct_plan, BACKEND
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json
from tools.build_shared_variability_jobs import checked_reference, REFERENCE, PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_human_head_contrast_jobs import stored
from tools.wang_bo_adaptive_util import owned_base_spec, quote_required_seconds, INITIAL
from tools.native_code_payload import with_code_file, header
from tools.native_critic_wang_inventory import ADDITIONS
from tools.native_critic_wang_source import derive
from tools.native_critic_wang_collector_source import derive as derive_collector
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.native_source_storage import render, publication_policy

BASE = ROOT.parent/'work/pooled_human_fit_20261103_v29'
DESIGN = ROOT/'research/NATIVE_CRITIC_WANG_NATIVE_DESIGN_20261103_v29_repair01.json'
ALLOCATION = {'3class': ('yasharrs', 'yasharrs'), '4class': ('yasharrshahir', 'personal')}


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Immutable source/proposal input changed')
    return read(spec['path'])


def packages(parent, anchor):
    if sha(parent['bundle_path']) != parent['bundle_sha256']:
        raise ValueError('Original qualified native source changed')
    with zipfile.ZipFile(parent['bundle_path']) as archive:
        old = read_zip_manifest(archive)
        sizes = {i.filename: i.file_size for i in archive.infolist()}
    private = Path(parent['pilot_base_bundle_path'])
    if sha(private) != parent['pilot_base_bundle_sha256']:
        raise ValueError('Original account-owned private base changed')
    with zipfile.ZipFile(private) as archive:
        base = read_zip_manifest(archive)
    for kind in ('gpu', 'validation'):
        source = ROOT/('behavioral/research/wang_bo_adaptive_'+kind+'.py')
        actual = ROOT/('behavioral/research/native_critic_wang_'+kind+'.py')
        if derive(source.read_bytes()) != actual.read_bytes():
            raise ValueError('Protected native executor/validator function changed')
    if derive_collector(ROOT) != (ROOT/'tools/collect_native_critic_wang.py').read_bytes():
        raise ValueError('Independent native verifier math changed')
    extra = {n: (ROOT/n).read_bytes() for n in ADDITIONS}
    extra['input_anchor/activity.npz'] = Path(anchor['local_path']).read_bytes()
    if set(extra)&set(old['files']):
        raise ValueError('Do not replace original neuronal, fixture or sensory files')
    with zipfile.ZipFile(parent['bundle_path']) as archive:
        delta = {n: archive.read(n) for n, digest in old['files'].items() if base['files'].get(n) != digest}
    delta.update(extra)
    files = dict(old['files'], **{n: hashlib.sha256(v).hexdigest() for n, v in extra.items()})
    source = dict(old, files=files, retained_runtime_sha256=old['files'],
        retained_neuronal_sha256={n:d for n,d in old['files'].items() if n.startswith(('decision/', 'validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in old['files'].items() if n.startswith('evidence_inputs/')},
        verified_parent_bundle_sha256=parent['bundle_sha256'], overlay_base_sha256=sha(private),
        contains_human_data=False, human_outcomes_included=False, contains_vision_weights=False,
        raw_human_records_included=False, human_response_targets_included=False, human_supervision_used=False,
        source_supervision_flag_scope='Code/sensory-head source only; shared Wang parameters are selected on local behavioral TRAIN, disclosed separately in job.',
        source_overlay_changes_wang_equations=False, source_overlay_changes_evidence=False,
        runtime_circuit_parameter_search=True, local_behavioral_parameter_supervision=True,
        overlay_scope='One source_0/task parameter proposal. Same full-Wang numerical functions and frozen visual-TRAIN-only evidence; no human rows, targets, scores or emulator probabilities uploaded.')
    patch_manifest = dict(schema='qualified_private_code_head_patch_v1', package_role='native_parameter_search_code_overlay_v1',
        files={n:hashlib.sha256(v).hexdigest() for n,v in delta.items()}, contains_human_data=False,
        human_outcomes_included=False, contains_vision_weights=False, human_supervision_used=False,
        human_response_targets_included=False, raw_human_records_included=False,
        local_behavioral_parameter_supervision=True)
    patch = stored(dict(delta, **{'source_manifest.json': json.dumps(patch_manifest, sort_keys=True, separators=(',', ':')).encode()}))
    raw = json.dumps(source, sort_keys=True, separators=(',', ':')).encode()
    sizes.update({n:len(v) for n,v in extra.items()})
    sizes['source_manifest.json'] = len(raw)
    size = sum(v+76+2*len(n.encode()) for n,v in sizes.items())+22
    portable = sum(v for n,v in sizes.items() if not n.startswith('wheelhouse/'))
    return patch, dict(source_manifest=source, replacements_base64={}), private, size, portable, hashlib.sha256(raw).hexdigest()


def build(stamp, quota):
    cpu, tick = time.process_time(), time.monotonic()
    if len(stamp) != 16 or any(c not in '0123456789tz' for c in stamp):
        raise ValueError('Explicit fresh UTC stamp required')
    if DESIGN.exists():
        raise FileExistsError('Preserve every immutable native design')
    runtime = read(ROOT/'research/GOAL_EXECUTION_20261103_v29.json')
    sealed = bound(runtime['current_critic_assisted_Wang_proposals'])
    proposals = bound(sealed['proposals'])
    preflight = bound(sealed['independent_input_preflight'])
    if sealed['native_submitted'] or preflight['status'] != 'verified_not_submitted':
        raise ValueError('Only exact not-submitted owned points may prepare')
    goal = read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')
    quota = Path(quota).resolve()
    quotes = read(quota)
    plans, tasks, parents, packs = {}, {}, {}, {}
    initial = read(ROOT/'dist/kaggle_parallel_vision'/INITIAL/'jobs_manifest.json')
    for task, (account, profile) in ALLOCATION.items():
        parent, _, _, policy, anchor, _, lock = checked_reference(task)
        parents[task] = parent, policy, anchor, lock
        source = next(r for r in proposals['proposals'] if r['task'] == task)
        point = source['proposal']
        before = next(r for r in preflight['records'] if r['task'] == task)
        if (point is None or before['candidate'] != point['candidate']
                or before['context'] != source['context'] or source['context'] != 'source_0'):
            raise ValueError('Missing or unverified source-pilot point')
        owner = dict(context='source_0', logical_candidate_id=point['candidate']['id'],
                     original_ownTRAIN_signature=point['original_ownTRAIN_signature'], pilot_TRAIN_signature=point['pilot_TRAIN_signature'])
        capspec = goal['tasks'][task]['capsule_manifest']
        cap = FrozenCaseEvidenceCapsule(Path(capspec['path']).parent, capspec['sha256'], task, parent['expected_checkpoint_sha256'][task])
        plan = make_plan(cap, task, goal['tasks'][task]['reference_candidate'], point['candidate'], owner, before['required_native_image_indices'])
        spec = dict(task=task, account=account, profile=profile, canonical_batches=len(plan['batches']))
        quote = quote_required_seconds(spec)
        q = quotes[account]
        if (q['profile'] != profile or q['status'] != 'available' or q.get('remaining_hours') is None
                or q['remaining_hours']*3600 < 2*quote
                or not 0 <= (datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds() < 1800):
            raise ValueError('Fresh real quota must cover conservative two-device quote')
        sizes = {}
        for old in [j for j in initial['jobs'] if j['tasks'] == [task]]:
            inv = read(ROOT.parent/'work/kaggle_parallel_vision'/INITIAL/'artifact_inventory'/(old['job']+'.json'))
            for f in inv['files']:
                if f['name'].startswith('human_outputs/batches/batch_'):
                    name = old['job'], '/'.join(f['name'].split('/')[:3])
                    sizes[name] = sizes.get(name, 0)+f['downloaded_bytes']
        plans[task] = plan
        tasks[task] = dict(account=account, profile=profile, candidate=point['candidate'], owner=owner,
                           image_indices=before['required_native_image_indices'], capsule_manifest=capspec,
                           canonical_batches=len(plan['batches']), conservative_expected_run_seconds=quote,
                           publication_max_batch_bytes=max(sizes.values()))
        packs[task] = packages(parent, anchor)
    published = int(sum(3*1024**2+2.5*len(plans[t]['batches'])*tasks[t]['publication_max_batch_bytes'] for t in plans))
    prepared = sum(len(v[0])+v[3]+v[4] for v in packs.values())+8*1024**2
    collector = sum(v[4] for v in packs.values())+50*1024**2
    reserve, frozen_weights = 512*1024**2, 2*18*1024**2
    required = published+prepared+collector+reserve+frozen_weights
    free = shutil.disk_usage(ROOT.anchor).free
    if free < required:
        raise OSError('Full source/output/collector/checkpoint/save forecast exceeds actual free space')
    design = dict(schema='native_critic_guided_Wang_source_pilot_design_v29', status='registered_before_native_execution',
        recorded_at=datetime.now(timezone.utc).isoformat(), goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),
        proposals=sealed['proposals'], input_preflight=sealed['independent_input_preflight'],
        native_emulator_review=sealed['critic_TRAIN_review'], tasks=tasks,
        prior_GPU_costs=bind(BASE/'account_costs_after_background_variance_construction_01.json'),
        prior_local_costs=sealed['costs'], native_data_paths=sum(p['coverage']['native_data_paths'] for p in plans.values()),
        raw_human_records_included=False, human_supervised_connector=False, local_behavioral_parameter_supervision=True,
        actual_neural_measurement_required=True, original_J_and_choice_guards_unchanged=True,
        final_R10_confirmation=False, full_presented_stimulus_coverage=False, human_fit_accepted=False, goal_complete=False)
    source_names = ('tools/build_native_critic_wang_jobs.py','tools/native_critic_wang_source.py',
        'tools/native_critic_wang_collector_source.py','tools/collect_native_critic_wang.py',
        'tools/native_critic_wang_inventory.py','tools/windows_artifact_inventory.py',
        'behavioral/research/native_critic_wang_plan.py','behavioral/research/native_critic_wang_gpu.py',
        'behavioral/research/native_critic_wang_validation.py','bridge/wang_bo_capsule_v2.py',
        'tools/native_code_payload.py','tools/native_source_storage.py')
    design['source_sha256'] = {n:sha(ROOT/n) for n in source_names}
    design['technical_preparation_parent'] = bind(ROOT/'research/NATIVE_CRITIC_WANG_NATIVE_DESIGN_20261103_v29.json')
    design['cause_verified_preparation_repair'] = bind(BASE/'native_critic_native_build_failure_01/failure.json')
    write_json(DESIGN, design)
    cost_binding = design['prior_GPU_costs']
    ledger = bound(cost_binding)
    if ledger['account_cap_seconds'] is not None:
        raise ValueError('Contractual GPU caps are removed; all actual charges must persist')
    run = PHASE+'-wang-critic-'+stamp
    target, work = ROOT/'dist/kaggle_parallel_vision'/run, ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():
        raise FileExistsError('Preserve immutable preparation/submission identity')
    target.mkdir(parents=True)
    work.mkdir(parents=True)
    jobs, proofs = [], {}
    for task, plan in plans.items():
        account, profile = ALLOCATION[task]
        parent, policy, anchor, lock = parents[task]
        patch_bytes, overlay, private, size, _, manifest_sha = packs[task]
        patch, bundle = target/('patch_'+task+'.bin'), target/('source_'+task+'.zip')
        patch.write_bytes(patch_bytes)
        with_code_file(private, sha(private), overlay, patch, sha(patch), bundle)
        if bundle.stat().st_size != size:
            raise ValueError('Canonical source size differs from forecast')
        portable = work/('portable_'+task)
        portable.mkdir()
        with zipfile.ZipFile(bundle) as archive:
            for name in archive.namelist():
                if name.startswith('wheelhouse/'):
                    continue
                path = (portable/name).resolve()
                if not path.is_relative_to(portable.resolve()):
                    raise ValueError('Unsafe portable source member')
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024*1024)
                if name != 'source_manifest.json' and sha(path) != overlay['source_manifest']['files'][name]:
                    raise ValueError('Portable source bytes changed')
        code = "import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.native_critic_wang_gpu','behavioral.research.native_critic_wang_plan','behavioral.research.native_critic_wang_validation','bridge.wang_bo_capsule_v2')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('NATIVE_CRITIC_ISOLATED_PASS')"
        result = subprocess.run([sys.executable, '-I', '-c', code, str(portable)], cwd=portable, capture_output=True, text=True, timeout=60)
        (work/(task+'_isolated_import.log')).write_text(result.stdout+result.stderr, encoding='utf-8')
        if result.returncode or 'NATIVE_CRITIC_ISOLATED_PASS' not in result.stdout:
            raise RuntimeError('Assembled source imports failed: '+result.stderr)
        proofs[task] = dict(bundle=bind(bundle), manifest_sha256=manifest_sha, neuronal_and_sensory_bytes_preserved=True,
                            numerical_worker_and_validation_function_ASTs_identical=True, isolated_imports=True)
        name = 'wang-critic-'+task[0]+'c-source0'
        folder = target/name
        folder.mkdir()
        job = copy.deepcopy(parent)
        for key in ('notebook_sha256', 'evaluation_shard_index', 'evaluation_shard_count'):
            job.pop(key, None)
        base_spec, clone = owned_base_spec(dict(tasks[task], task=task), private)
        patch_spec = dict(ref=account+'/wang-bo-patch-'+task[0]+'c-'+sha(patch)[:12], file_name='wang_patch.bin',
                          version=1, sha256=sha(patch), is_private=True)
        history = ledger['accounts'][account]
        job.update(job=name, account=account, profile=profile, directory=str(folder), kernel_slug=account+'/'+name+'-'+stamp,
            run_id=run, stage='research_native_critic_Wang_source_pilot', comparison_stage=plan['stage'], pilot_stage=plan['stage'],
            family='Frozen R-STDP / visual-only connector / full2000-neuron Wang ownTRAIN parameter pilot',
            operation='native_critic_guided_Wang_R3', bundle_path=str(bundle), bundle_sha256=sha(bundle),
            bundle_input=base_spec, private_patch_path=str(patch), private_patch_input=patch_spec,
            bundle_assembly=dict(kind='private_base_plus_small_reviewed_patch_v1', base_sha256=sha(private), final_sha256=sha(bundle),
                patch_sha256=sha(patch), assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py'), patch_assembler_sha256=sha(ROOT/'tools/native_code_payload.py')),
            source_publication_policy=publication_policy(), source_manifest_sha256=manifest_sha,
            evidence_capsule=dict(relative_directory='evidence_inputs', manifest_sha256=tasks[task]['capsule_manifest']['sha256']),
            evidence_origin_manifest=tasks[task]['capsule_manifest']['path'], evidence_origin_manifest_sha256=tasks[task]['capsule_manifest']['sha256'],
            native_plan=plan, native_execution=BACKEND, required_GPU_workers=2, native_seed=2026110201, stimulus_envelope_ms=1050,
            reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
            baseline_anchor={k:v for k,v in anchor.items() if k != 'local_path'}, native_critic_registration=bind(DESIGN),
            native_critic_design=design, current_trained_R10=False, current_human_bridge_R1=False,
            current_drive_time_connector_TRAIN_pilot=False, current_drive_matched_input_control=False,
            current_native_precision_R3=False, current_Wang_BO_initial_v29=False, current_Wang_BO_adaptive_v29=False,
            current_native_critic_Wang_GP_v29=True, base_input_clone_required=clone, recurrent_fitting=True,
            snn_training=False, human_data_uploaded=False, human_fitting=False, human_supervised_connector=False,
            raw_human_records_included=False, wall_seconds=43200, software_notebook_cap_seconds=None,
            prior_gpu_wall_seconds=history['used_seconds'], prior_gpu_attempts=copy.deepcopy(history['attempts']),
            retained_cost_snapshot=cost_binding, input_program_version=2, behavioral_parameter_supervision=True,
            no_automatic_retry=False, no_automatic_next_stage=True,
            expected_input_versions={s['ref'].split('/')[1]:dict(owner=s['ref'].split('/')[0], version=1) for s in (base_spec,patch_spec)},
            decision_readout=policy, deployment_lock=str(lock), deployment_lock_sha256=sha(lock), evaluation_lock_sha256=sha(lock),
            hardware_quota=bind(quota), conservative_expected_run_seconds=tasks[task]['conservative_expected_run_seconds'],
            changed_parameters=['gain', 'contrast', 'w_plus', 'inhibition_scale'], varied_intrinsic_dimensions=['w_plus', 'inhibition_scale'],
            varied_sensory_dimensions=['gain', 'contrast'], new_unique_intrinsic_parameter_points=1)
        cap = FrozenCaseEvidenceCapsule(Path(tasks[task]['capsule_manifest']['path']).parent,
            tasks[task]['capsule_manifest']['sha256'], task, parent['expected_checkpoint_sha256'][task])
        if reconstruct_plan(job, cap) != plan:
            raise ValueError('Actual private plan reconstruction differs')
        boot, execute = render(*notebook_code())
        execute = offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage',
            'from behavioral.research.native_critic_wang_gpu import run_stage').replace('"validation_evidence/timed"', '"validation_evidence/tunable"'))
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Actual full-Wang ownTRAIN parameter pilot\nFrozen visual-only SNN/connector. One source_0 parameter proposal, actual pairedR3, 2000neurons/circuit and20circuits/device. No rawhuman records, emulator probabilities, observer calibration or acceptedfit claim.'),
            nbformat.v4.new_code_cell(header(job, overlay, private, patch)+boot), nbformat.v4.new_code_cell(execute)],
            metadata={'kernelspec':dict(display_name='Python 3', language='python', name='python3')})
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                ast.parse(cell.source)
        path = folder/'native_critic_wang.ipynb'
        nbformat.write(notebook, path)
        if path.stat().st_size >= 950000:
            raise ValueError('Notebook source size limit exceeded')
        job['notebook_sha256'] = sha(path)
        write_json(folder/'job-spec.json', job)
        write_json(folder/'kernel-metadata.json', dict(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1],
            code_file=path.name, language='python', kernel_type='notebook', is_private=True, enable_gpu=True,
            enable_tpu=False, enable_internet=True, dataset_sources=[base_spec['ref'], patch_spec['ref']],
            kernel_sources=[], competition_sources=[], machine_shape='NvidiaTeslaT4', docker_image=GPU_IMAGE,
            docker_image_pinning_type='original'))
        jobs.append(job)
    manifest = target/'jobs_manifest.json'
    write_json(manifest, dict(schema='parallel_vision_jobs_v1', run_id=run, round_id=PHASE,
        stage='research_native_critic_Wang_source_pilot', jobs=jobs))
    result = dict(status='prepared_not_submitted', run_id=run, jobs=str(manifest), state=str(work/'deployment.json'),
        registration=bind(DESIGN), native_data_paths=design['native_data_paths'], source_proofs=proofs,
        canonical_batches={t:len(p['batches']) for t,p in plans.items()}, required_bytes=required, free_before_bytes=free,
        prepared_forecast_bytes=prepared, published_forecast_bytes=published, collector_forecast_bytes=collector,
        weights_forecast_bytes=frozen_weights, save_reserve_bytes=reserve, process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick, new_native_jobs=0, new_human_fits=0, goal_complete=False)
    write_json(work/'preparation.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stamp', required=True)
    p.add_argument('--quota', type=Path, required=True)
    a = p.parse_args()
    r = build(a.stamp, a.quota)
    print(json.dumps({n:r[n] for n in ('status', 'run_id', 'jobs', 'state', 'native_data_paths', 'required_bytes')}))
