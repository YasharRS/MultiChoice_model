"""Independently verify every new raw schedule, cached stream and private byte."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile

import nbformat
import numpy as np

from tools.build_class_mix_step_jobs import ROOT, DESIGN, read, sha, bind
from tools.class_mix_step_sources import worker, validation, collector, controller
from tools.preflight_nmda_charge_images import endpoint_streams
from bridge.class_mix_step_capsule import EvidenceCapsule, NAME
from behavioral.research.class_mix_step_plan import reconstruct_plan, DATA_PHASE
from bridge.class_mix_step_capsule import batch_input
from decision.config import WangConfig
from decision.nmda_charge import ExtendedCircuit
from tools.kaggle_parallel_vision import write_json


def preflight(jobs, output):
    jobs, output = Path(jobs).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent input preflight')
    cpu, tick = time.process_time(), time.monotonic()
    manifest = read(jobs); design = read(DESIGN); protocol = read(design['protocol']['path'])
    if bind(design['protocol']['path']) != design['protocol']:
        raise ValueError('Original human protocol changed')
    if (len(manifest['jobs']) != 3 or {j['account'] for j in manifest['jobs']} != {'yasharrshahir', 'ibrainbytes', 'barekati77'}
            or any(j['n_choices'] != 4 for j in manifest['jobs'])):
        raise ValueError('Three declared K4 native points/accounts required')
    for name, digest in design['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Registered producer changed: ' + name)
    for fn, name in ((worker, 'behavioral/research/class_mix_step_gpu.py'),
                     (validation, 'behavioral/research/class_mix_step_validation.py'),
                     (collector, 'tools/collect_class_mix_step_images.py'),
                     (controller, 'tools/monitor_class_mix_step_images.py')):
        if (ROOT / name).read_bytes() != fn(ROOT):
            raise ValueError('Physical execution/check derivation changed')
    streams = endpoint_streams(design, '4class'); checked = []; seen = set(); seen_sources = set()
    for job in manifest['jobs']:
        if (job['class_mix_step_design'] != design['jobs'][job['job']] or job['recurrent_fitting']
                or not job['human_supervised_connector'] or job['snn_training'] or job['human_data_uploaded']):
            raise ValueError('Misleading new model/training scope')
        caproot = Path(job['evidence_origin_manifest']).parent; portable = caproot.parent
        capsule = EvidenceCapsule(caproot, job['evidence_capsule']['manifest_sha256'], '4class', job['expected_checkpoint_sha256']['4class'])
        if job['bundle_sha256'] not in seen_sources:
            if sha(job['bundle_path']) != job['bundle_sha256']:
                raise ValueError('Source ZIP changed')
            with zipfile.ZipFile(job['bundle_path']) as z:
                source = json.loads(z.read('source_manifest.json'))
                if set(z.namelist()) != set(source['files']) | {'source_manifest.json'} or len(z.namelist()) != len(set(z.namelist())):
                    raise ValueError('Uninventoried or duplicate source member')
                if any(source[k] for k in ('contains_human_data', 'human_outcomes_included', 'contains_vision_weights', 'human_response_targets_included')):
                    raise ValueError('Forbidden human/weight payload')
                if not source['contains_human_TRAIN_learned_connector']:
                    raise ValueError('Human supervision omitted from source contract')
                for name, digest in source['files'].items():
                    with z.open(name) as stream:
                        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                            raise ValueError('Source member hash changed')
                    if not name.startswith('wheelhouse/') and sha(portable / name) != digest:
                        raise ValueError('Actual portable source differs')
                    if name.endswith('.py') and re.search(rb'KGAT_[a-fA-F0-9]{24,}', z.read(name)):
                        raise ValueError('Credential-shaped bytes in source')
                reference = json.loads(z.read('validation_evidence/nmda_charge/report.json'))
                if not reference['passed']:
                    raise ValueError('Full-neuron CPU proof required')
                for name, digest in reference['source_hashes'].items():
                    if source['files']['decision/' + name] != digest:
                        raise ValueError('CPU-validated physics source changed')
            code = "import sys,pathlib,importlib;p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));[importlib.import_module(n) for n in ('bridge.class_mix_step_capsule','behavioral.research.class_mix_step_gpu','decision.nmda_charge_validation')];assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in list(sys.modules.items()) if n.split('.')[0] in ('bridge','behavioral','decision') and getattr(m,'__file__',None));print('CLASS_MIX_STEP_ISOLATED_IMPORT_PASS')"
            answer = subprocess.run([sys.executable, '-I', '-c', code, str(portable)], cwd=portable,
                                    capture_output=True, text=True, timeout=60)
            (output.parent / 'class_mix_isolated_import.log').write_text(answer.stdout + answer.stderr, encoding='utf-8')
            if answer.returncode or 'CLASS_MIX_STEP_ISOLATED_IMPORT_PASS' not in answer.stdout:
                raise ValueError('Isolated native import failed')
            seen_sources.add(job['bundle_sha256'])
        directory = Path(job['directory']); metadata = read(directory / 'kernel-metadata.json')
        if (not metadata['is_private'] or not metadata['enable_gpu'] or metadata['machine_shape'] != 'NvidiaTeslaT4'
                or metadata['dataset_sources'] != [job['bundle_input']['ref']]
                or job['bundle_input']['ref'].split('/')[0] != job['account'] or job['bundle_input']['version'] != 1):
            raise ValueError('Private exact owned GPU source required')
        notebook = directory / metadata['code_file']
        if sha(notebook) != job['notebook_sha256']:
            raise ValueError('Notebook source changed')
        cells = nbformat.read(notebook, as_version=4).cells
        for cell in cells:
            if cell.cell_type == 'code': compile(cell.source, str(notebook), 'exec')
        ns = {}; exec(compile(cells[1].source.split("root=Path('/kaggle/working')")[0], 'job_literal', 'exec'), ns)
        if ns['JOB'] != {k: v for k, v in job.items() if k != 'notebook_sha256'}:
            raise ValueError('Embedded scientific job differs')
        plan = reconstruct_plan(job, capsule)
        fold = next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold'] == 0)
        if plan['owner']['original_ownTRAIN_signature'] != fold['train_signature']:
            raise ValueError('Wrong ownTRAIN context')
        cfg = WangConfig(4, seed=job['native_seed'], stim_off_ms=1050.)
        programs = []; paths = set(); maximum = 0.
        for batch in plan['batches']:
            e, gain, slots, physical, schedule, audit = batch_input(capsule, batch, cfg)
            if physical.to_dict() != ExtendedCircuit().to_dict() or not np.isfinite(schedule).all() or schedule.max() * .0001 > 1:
                raise ValueError('Physical identity/rate domain changed')
            if np.any(schedule[:500]) or np.any(schedule[10500:]) or np.any(schedule < 0):
                raise ValueError('Input units/window invalid')
            if batch['index'] == 2:
                with np.load(portable / job['baseline_anchor']['relative_path'], allow_pickle=False) as z:
                    if not np.array_equal(z['input_evidence'], e) or float(z['gain_hz']) != gain:
                        raise ValueError('Unchanged old native anchor input differs')
            if batch['phase'] == DATA_PHASE:
                for slot in slots:
                    item = batch['items'][slot]; stream_key = item['index'], item['repeat']; key = (job['job'], *stream_key)
                    if item['source_id'] not in set(fold['train_ids']) or key in paths or key in seen:
                        raise ValueError('Held/duplicate stimulus in candidate pilot')
                    if (slot, item['source_id'], item['label'], item['noise_level'], job['native_seed']) != streams[stream_key]:
                        raise ValueError('Cached paired native seed/slot/image differs')
                    original = capsule.base.evidence('causal-kernel', item)
                    mixed = np.einsum('ti,ij->tj', original, capsule.matrix)
                    contrast = batch['setting']['contrast']
                    expected = contrast*mixed+(1.-contrast)*mixed.mean(axis=1,keepdims=True)
                    np.testing.assert_allclose(e[slot], expected, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(e[slot].sum(1), original.sum(1), rtol=1e-12, atol=1e-8)
                    if audit['human_supervision_used'] is not True or not audit['trials'][slots.index(slot)]['matrix_applied']:
                        raise ValueError('Actual training scope missing')
                    paths.add(key)
            if any(np.any(e[s]) or np.any(schedule[:, s, :]) for s in range(20) if s not in slots):
                raise ValueError('Padded replica created sensory activity')
            maximum = max(maximum, float(schedule.max()))
            programs.append(dict(batch=batch['index'], evidence_sha256=hashlib.sha256(e.tobytes()).hexdigest(),
                                 schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(), slots=slots))
        if len(paths) != 600:
            raise ValueError('Complete paired R3 shard required')
        seen.update(paths)
        checked.append(dict(job=job['job'], native_paths=600, max_Hz=maximum,
                            raw_nonnegative_matrix_evidence_verified=True, programs=programs))
    if len(seen) != 1800:
        raise ValueError('All1800distinct actual proposal paths required')
    result = dict(status='verified_not_submitted', jobs_manifest=bind(jobs), registration=bind(DESIGN),
        jobs=checked, native_data_paths_planned=1800, human_outcomes_used=False,
        actual_GPU_access_verified=False, actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick, human_fit_accepted=False, goal_complete=False)
    write_json(output, result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); print(json.dumps(preflight(a.jobs, a.output)))
