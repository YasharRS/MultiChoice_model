"""Prepare five private input-compression controls; never submit or retry.

Reuse the full current R10 source, private source dependency and actual-spike
anchor. Neuronal source, fixtures, SNN evidence and mappings stay byte-identical.
Actual CUDA/CPU and old native-spike gates remain mandatory on each worker.
"""
from __future__ import annotations
import argparse, ast, base64, copy, hashlib, inspect, json, lzma, math, shutil, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import nbformat
from behavioral.pilot.common import read, write, sha
from behavioral.research.input_compression_plan import SETTINGS, make_plan, reconstruct_plan, NATIVE_SEED, BACKEND
from bridge.input_compression_capsule import batch_input
from decision.config import WangConfig
from tools.build_shared_variability_jobs import checked_reference, REFERENCE, PHASE
from tools.build_current_noisy_r10 import read_zip_manifest
from tools.build_locked_full_pilot import isolated_check
from tools.build_human_pilot import notebook_code
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble
from tools.input_compression_source import derive

ADDITIONS = ('behavioral/research/input_compression_plan.py', 'behavioral/research/input_compression_gpu.py',
             'bridge/input_compression_capsule.py')
ASSIGNMENTS = (('3class', (0, 1), 'yasharrs', 'yasharrs'), ('3class', (2,), 'yshahir', 'yshahir'),
    ('4class', (0,), 'yasharrshahir', 'personal'), ('4class', (1,), 'aahm18766', 'aahm18766'),
    ('4class', (2,), 'ibrainbytes', 'ibrainbytes'))


def source_overlay(parent, anchor):
    if sha(parent['bundle_path']) != parent['bundle_sha256']:
        raise ValueError('Qualified current reference source changed')
    with zipfile.ZipFile(parent['bundle_path']) as z:
        original = read_zip_manifest(z); files = {n: z.read(n) for n in original['files']}
    for name in ADDITIONS:
        if name in files:
            raise ValueError('Do not replace a retained runtime helper')
        files[name] = (ROOT/name).read_bytes()
    if files['behavioral/research/input_compression_gpu.py'] != derive((ROOT/'behavioral/research/shared_variability_gpu.py').read_bytes(), 'gpu'):
        raise ValueError('New native executor changes more than the declared sensory hooks')
    files['input_anchor/activity.npz'] = Path(anchor['local_path']).read_bytes()
    if hashlib.sha256(files['input_anchor/activity.npz']).hexdigest() != anchor['sha256']:
        raise ValueError('Actual reference spike anchor differs')
    private = Path(parent['pilot_base_bundle_path'])
    if sha(private) != parent['pilot_base_bundle_sha256']:
        raise ValueError('Private original dependency changed')
    with zipfile.ZipFile(private) as z:
        base = read_zip_manifest(z); original_files = {n: z.read(n) for n in base['files']}
    final = copy.deepcopy(original)
    final.update(files={n: hashlib.sha256(raw).hexdigest() for n, raw in files.items()},
        retained_runtime_sha256=original['files'],
        retained_neuronal_sha256={n: d for n, d in original['files'].items() if n.startswith(('decision/', 'validation_evidence/'))},
        retained_evidence_sha256={n: d for n, d in original['files'].items() if n.startswith('evidence_inputs/')},
        contains_human_data=False, human_outcomes_included=False, source_overlay_changes_wang_equations=False,
        source_overlay_changes_evidence=False, overlay_base_sha256=sha(private), verified_parent_bundle_sha256=parent['bundle_sha256'],
        overlay_scope='Explicit deterministic class-symmetric sensory contrast/gain compression only; frozen source evidence, SNN, connector, neurons and readout.')
    return dict(source_manifest=final, replacements_base64={n: base64.b64encode(raw).decode()
                for n, raw in files.items() if n not in original_files or raw != original_files[n]})


def checked_registration():
    base = ROOT.parent/'work/pooled_human_fit_20261101'
    path = ROOT/'research/INPUT_COMPRESSION_20261102.json'; registration = read(path)
    if registration['candidate_specifications'] != SETTINGS or registration['automatic_retry'] or registration['SNN_retraining']:
        raise ValueError('Registered input-only candidate scope differs')
    preflight = registration['CPU_input_preflight']
    if sha(preflight['path']) != preflight['sha256']:
        raise ValueError('Actual frozen-input preflight changed')
    checks = read(preflight['path'])
    if checks['status'] != 'verified_CPU_inputs_only' or checks['GPU_qualified']:
        raise ValueError('CPU checks must not claim GPU qualification')
    for name, digest in checks['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Actual source input interpretation changed')
    prior_path = base/'shared_variability_adaptive_comparison_01/comparison.json'; prior = read(prior_path)
    if prior['status'] != 'complete' or prior['independent_arithmetic_review']['status'] != 'verified':
        raise ValueError('Completed carried fitting budget proof required')
    remaining = prior['retained_local_fit_seconds']; reservation = registration['local_fit']
    if remaining != reservation['retained_before'] or any(remaining[t] < reservation['reservation_total_seconds'] for t in remaining):
        raise ValueError('Retained CPU budget cannot fund the registered next candidate screen')
    cost_path = base/'account_costs_after_input_variability_adaptive_01.json'; cost = read(cost_path)
    auth_path = ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json'; auth = read(auth_path)
    if cost['account_cap_seconds'] is not None or auth['software_gpu_account_cap_seconds'] is not None:
        raise ValueError('Latest user removal of old GPU caps must be retained')
    # Collector can reconstruct rates independently and preserves the original
    # full-native spike/gate checks; no producer-only self-certification.
    if (ROOT/'tools/collect_input_compression.py').read_bytes() != derive((ROOT/'tools/collect_shared_variability.py').read_bytes(), 'collector'):
        raise ValueError('Independent collector differs from scoped source derivation')
    if (ROOT/'behavioral/research/input_compression_validation.py').read_bytes() != derive((ROOT/'behavioral/research/shared_variability_validation.py').read_bytes(), 'validation'):
        raise ValueError('Independent native verifier differs from scoped source derivation')
    return path, registration, prior_path, cost_path, cost, auth_path


def literal_header(job, overlay, private):
    encoded = lambda v: base64.b64encode(lzma.compress(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode(), preset=6)).decode()
    header = 'import base64,hashlib,io,json,lzma,zipfile\nfrom pathlib import Path\n'
    header += 'JOB=json.loads(lzma.decompress(base64.b64decode(' + repr(encoded(job)) + ')))\n'
    header += 'OVERLAY=json.loads(lzma.decompress(base64.b64decode(' + repr(encoded(overlay)) + ')))\n' + inspect.getsource(assemble) + '\n'
    literals = {}; exec(compile(header, 'exact_compression_literals', 'exec'), literals)
    if literals['JOB'] != job or literals['OVERLAY'] != overlay:
        raise ValueError('Actual notebook input/overlay literal differs')
    actual = literals['assemble'](Path(private).read_bytes(), job['bundle_assembly']['base_sha256'], literals['OVERLAY'])
    if hashlib.sha256(actual).hexdigest() != job['bundle_sha256']:
        raise ValueError('Actual notebook assembly differs from the verified portable ZIP')
    header += "_inputs=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\nif len(_inputs)!=1:raise ValueError('Exactly one authorized private source v1 required')\n_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source hash differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
    return header


def build(stamp, quota_path):
    if len(stamp) != 16 or any(c not in '0123456789tz' for c in stamp):
        raise ValueError('Explicit UTC preparation identity required')
    registration_path, registration, prior_path, cost_path, cost, auth_path = checked_registration()
    quota_path = Path(quota_path).resolve(); quota = read(quota_path)
    if (datetime.now(timezone.utc) - datetime.fromisoformat(quota['measured_at'])).total_seconds() > 1800:
        raise ValueError('Fresh isolated official-account GPU allowance required')
    for _, _, account, _ in ASSIGNMENTS:
        q = next(q for q in quota['accounts'] if q['account'] == account)
        if q['status'] != 'available' or q['remaining_hours'] < 1:
            raise ValueError('Actual GPU allowance is insufficient or unavailable')
    run = PHASE + '-input-cmp-' + stamp
    target = ROOT/'dist/kaggle_parallel_vision'/run; work = ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():
        raise FileExistsError('Never overwrite a preparation or create an implicit retry')
    parents = {t: checked_reference(t) for t in ('3class', '4class')}; plans = []; domains = []
    for task, indices, account, _ in ASSIGNMENTS:
        parent, capsule, candidate, _, _, _, _ = parents[task]
        plan = make_plan(capsule, task, candidate, [SETTINGS[task][i] for i in indices]); plans.append(plan)
        cfg = WangConfig(int(task[0]), batch_size=20, seed=NATIVE_SEED, stim_on_ms=50, stim_off_ms=1050)
        maximum = 0.
        for batch in plan['batches']:
            *_, schedule, audit = batch_input(capsule, batch, cfg)
            maximum = max(maximum, float(schedule.max()))
        domains.append(dict(task=task, account=account, actual_planned_schedules_checked=len(plan['batches']), maximum_rate_hz=maximum))
    published = sum(parents[t][5]['fixed'] + math.ceil(2.5 * len(p['batches']) * parents[t][5]['max_batch']) + 10 * 1024**2
                    for (t, *_), p in zip(ASSIGNMENTS, plans))
    preparation = sum(Path(p[0]['bundle_path']).stat().st_size + 32 * 1024**2 for p in parents.values())
    reserve = 512 * 1024**2; free = shutil.disk_usage(ROOT.anchor).free; needed = published + preparation + reserve
    if free < needed:
        raise OSError(f'All-output forecast needs{needed}bytes; available{free}; retain existing unique data')
    target.mkdir(parents=True); work.mkdir(parents=True); jobs = []; proofs = {}
    design = copy.deepcopy(registration); design.update(run_id=run, input_domain_preflight=domains,
        native_seed=NATIVE_SEED, no_raw_human_data=True, all_output_disk_forecast_bytes=published)
    write(work/'design.json', design); write(work/'cpu_fitting_reservation.json', dict(registration['local_fit'],
        budget_source=str(prior_path), budget_source_sha256=sha(prior_path)))
    (work/'registration.json').write_bytes(registration_path.read_bytes())
    for task, (parent, cap, _, policy, anchor, _, lock) in parents.items():
        overlay = source_overlay(parent, anchor); private = Path(parent['pilot_base_bundle_path'])
        raw = assemble(private.read_bytes(), sha(private), overlay); bundle = target/f'source_{task}.zip'; bundle.write_bytes(raw)
        portable = work/(task + '_portable'); manifest = isolated_check(raw, portable)
        script = "import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('behavioral.research.input_compression_gpu','behavioral.research.input_compression_plan','bridge.input_compression_capsule')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None));print('INPUT_COMPRESSION_PORTABLE_PASS')"
        check = subprocess.run([sys.executable, '-I', '-c', script, str(portable)], cwd=portable, capture_output=True, text=True, timeout=60)
        (portable/'input_compression_import.log').write_text(check.stdout + check.stderr, encoding='utf-8')
        if check.returncode or 'INPUT_COMPRESSION_PORTABLE_PASS' not in check.stdout:
            raise ValueError('Independent portable import failed: ' + check.stderr)
        proofs[task] = dict(source_sha256=sha(bundle), isolated_imports=True,
            retained_neuronal_files=len(manifest['retained_neuronal_sha256']), retained_evidence_files=len(manifest['retained_evidence_sha256']))
        for n, ((t, indices, account, profile), plan) in enumerate(zip(ASSIGNMENTS, plans)):
            if t != task:
                continue
            name = f'wang-cmp-{task[0]}c-{n}'; folder = target/name; folder.mkdir()
            job = copy.deepcopy(parent); job.pop('notebook_sha256', None)
            job.update(job=name, account=account, profile=profile, kernel_slug=f'{account}/{name}-{stamp}', directory=str(folder),
                run_id=run, round_id=PHASE, stage='research_input_compression_R1', operation='deterministic_input_compression',
                family='Deterministic input compression / full Wang / paired R1', native_plan=plan, native_seed=NATIVE_SEED,
                native_execution=BACKEND, required_GPU_workers=2, current_trained_R10=False, full_pilot=False, current_compression_R1=True,
                decision_readout=policy, recurrent_fitting=False, snn_training=False, human_fitting=False, human_data_uploaded=False,
                input_search=True, joint_search=False, varied_intrinsic_dimensions=[], varied_sensory_dimensions=['contrast_fraction', 'gain_fraction'],
                baseline_anchor={k: v for k, v in anchor.items() if k != 'local_path'}, bundle_path=str(bundle), bundle_sha256=sha(bundle),
                bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1', base_sha256=sha(private), final_sha256=sha(bundle),
                    overlay_sha256=hashlib.sha256(json.dumps(overlay, sort_keys=True).encode()).hexdigest(), assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
                compression_design=dict(path=str(work/'design.json'), sha256=sha(work/'design.json')),
                compression_registration=dict(path=str(work/'registration.json'), sha256=sha(work/'registration.json')),
                reference_R10_jobs=str(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
                reference_R10_jobs_sha256=sha(ROOT/'dist/kaggle_parallel_vision'/REFERENCE/'jobs_manifest.json'),
                no_automatic_retry=True, no_automatic_next_stage=True, wall_seconds=43200, platform_notebook_limit_seconds=43200,
                prior_gpu_wall_seconds=cost['accounts'][account]['used_seconds'], prior_gpu_attempts=cost['accounts'][account]['attempts'],
                retained_cost_snapshot=dict(path=str(cost_path), sha256=sha(cost_path)), requested_machine_shape='NvidiaTeslaT4',
                scientific_preflight=dict(eligible=True, meaning='CPU input/source checks only; actual per-device fixtures and old-image serial/concurrent spike gates remain mandatory'),
                execution_time_authorization=dict(path=str(auth_path), sha256=sha(auth_path)),
                new_round_reason='Registered small deterministic contrast/gain compression control after the weak/rejected shared-input-variability branch')
            if reconstruct_plan(job, cap) != plan:
                raise ValueError('Actual packaged native plan differs')
            header = literal_header(job, overlay, private); boot, execute = notebook_code()
            execute = offline_execute(execute.replace('from behavioral.pilot.gpu import run_stage', 'from behavioral.research.input_compression_gpu import run_stage').replace('"validation_evidence/timed"', '"validation_evidence/tunable"'))
            nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Deterministic input-contrast control\nFrozen SNN, evidence, full2000-neuron Wang and readout. Private paired R1 comparison on every presented noisy image. No human data or SNN training. Runtime CPU/CUDA, old spike and concurrent GPU checks are mandatory.'),
                nbformat.v4.new_code_cell(header + boot), nbformat.v4.new_code_cell(execute)],
                metadata={'kernelspec': dict(display_name='Python 3', language='python', name='python3')})
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    ast.parse(cell.source)
            notebook = folder/'input_compression.ipynb'; nbformat.write(nb, notebook)
            if notebook.stat().st_size >= 950000:
                raise ValueError('Actual notebook exceeds the safe source size')
            job['notebook_sha256'] = sha(notebook); write(folder/'job-spec.json', job)
            write(folder/'kernel-metadata.json', dict(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1], code_file=notebook.name,
                language='python', kernel_type='notebook', is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                dataset_sources=[parent['bundle_input']['ref']], kernel_sources=[], competition_sources=[], machine_shape='NvidiaTeslaT4',
                docker_image=GPU_IMAGE, docker_image_pinning_type='original'))
            jobs.append(job)
    jobs_path = target/'jobs_manifest.json'; write(jobs_path, dict(schema='parallel_vision_jobs_v1', run_id=run, round_id=PHASE,
        stage='research_input_compression_R1', jobs=jobs, source_manifests=proofs))
    result = dict(status='prepared_not_submitted', run_id=run, jobs=str(jobs_path), state=str(work/'deployment.json'),
        scientific_conditions=6, new_native_image_paths=sum(p['coverage']['native_data_paths'] for p in plans),
        new_human_fits=0, new_snn_training=False, new_source_uploads=0, raw_human_uploaded=False, source_proofs=proofs,
        disk_free_before_bytes=free, forecast_all_published_bytes=published, preparation_bytes=preparation,
        disk_reserve_bytes=reserve, required_bytes=needed, no_automatic_retry=True, goal_complete=False)
    write(work/'preparation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--stamp', required=True); parser.add_argument('--quota', type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(build(args.stamp, args.quota)))
