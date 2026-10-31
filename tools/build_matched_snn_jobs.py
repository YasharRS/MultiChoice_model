"""Prepare five private, bounded jobs for the human-fit-directed SNN comparison.

Preparation is local only. It never authenticates, submits or changes previous
notebooks. The existing isolated official-API launcher performs those steps.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import write, sha
from tools.build_parallel_vision_jobs import vendor_bundle, DEFAULT_VENDOR_ROOT, INPUTS, EXPECTED_CHECKPOINTS
from tools.build_research_vision_jobs import SMOKE, supervised_body
from tools.prepare_t4_vision_retry import GPU_IMAGE

ASSIGNMENTS = (
    ('yasharrs', 'yasharrs', '3class', 'stdp'),
    ('yshahir', 'yshahir', '3class', 'rstdp'),
    ('yasharrshahir', 'personal', '4class', 'stdp'),
    ('aahm18766', 'aahm18766', '4class', 'rstdp'),
    ('ibrainbytes', 'ibrainbytes', 'both', 'layer_audit'),
)


def execution(family):
    function = 'layer_audit' if family == 'layer_audit' else 'run'
    body = supervised_body('train').replace('from vision.research_training import run',
        'from vision.balanced_retraining import '+function+' as run')
    body = body.replace("('complete','partial')", "('complete','partial','partial_budget')")
    start = SMOKE.index('    data,weights=resolve_roots()')
    end = SMOKE.index('\nexcept Exception as exc:', start)
    source = SMOKE[:start]+body+SMOKE[end:]
    source = source.replace("if report['status']!='complete':", "if report['status'] not in ('complete','partial','partial_budget'):")
    # The worker may publish a budget-limited result with a clean notebook exit;
    # training_result.status remains explicit, never implies a successful fit.
    return source


def build(round_id, root=ROOT):
    root = Path(root)
    if not re.fullmatch(r'\d{8}t\d{6}z', round_id):
        raise ValueError('UTC round identifier required')
    run_id = round_id+'-matched-snn'
    prepared = root/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():
        raise FileExistsError(prepared)
    vendor, provenance = vendor_bundle(DEFAULT_VENDOR_ROOT)
    source = io.BytesIO()
    files = {}
    with zipfile.ZipFile(source, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root/'vision').glob('*.py')):
            name = 'vision/'+path.name
            raw = path.read_bytes()
            files[name] = hashlib.sha256(raw).hexdigest()
            archive.writestr(name, raw)
        archive.writestr('source_manifest.json', json.dumps(dict(files=files,
            human_data_included=False, snn_training='explicit assigned training jobs only')))
    bundle = source.getvalue()
    prepared.mkdir(parents=True)
    bundle_path = prepared/'source.zip'
    bundle_path.write_bytes(bundle)
    (prepared/'vendor.zip').write_bytes(vendor)
    jobs = []
    for account, profile, task, family in ASSIGNMENTS:
        tasks = ['3class', '4class'] if task == 'both' else [task]
        name = ('snn-layer-audit' if task == 'both' else f'snn-{task[0]}c-{family}')
        slug = account+'/'+name+'-'+round_id
        directory = prepared/name
        directory.mkdir()
        train = family != 'layer_audit'
        job = dict(job=name, account=account, profile=profile, tasks=tasks,
            profiles=['gray_background'], round_id=round_id, run_id=run_id,
            stage='research_matched_snn', role=family, family=family,
            directory=str(directory.resolve()), kernel_slug=slug, expected_version_number=1,
            expected_input_versions=INPUTS,
            expected_checkpoint_sha256={t: EXPECTED_CHECKPOINTS[t] for t in tasks},
            bundle_path=str(bundle_path.resolve()), bundle_sha256=hashlib.sha256(bundle).hexdigest(),
            vendor_sha256=hashlib.sha256(vendor).hexdigest(),
            requested_machine_shape='NvidiaTeslaP100', gpu_required=True,
            wall_seconds=3600, save_reserve_seconds=300, round_account_budget_seconds=14400,
            operation='train' if train else 'layer_audit', snn_training=train,
            seed=0, preprocessing='gray_background', max_epochs=12, learning_rate=.0004,
            human_data_uploaded=False, human_fit_accepted=False,
            human_objective='Pooled choice,DT,RT,confidence; visual scores nominate weights only',
            comparison_design='matched_activation_lower_layers_and_noise_v1',
            model_entrypoint='vision.balanced_retraining.'+('run' if train else 'layer_audit'))
        if train:
            job['training_initial_model_settings'] = dict(conv1_t=5., conv2_t=5., conv3_t=10. if task=='3class' else 2.)
        header = 'JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(bundle).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
        code = header+execution(family)
        ast.parse(code)
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# Human-fit-directed SNN trial\nTRAIN-only weight learning/nomination. Separate full-Wang and human validation required. No raw human data.'),
            nbformat.v4.new_code_cell(code)], metadata={'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'}})
        path = directory/'research.ipynb'
        nbformat.write(notebook, path)
        nbformat.validate(notebook)
        if path.stat().st_size > 950000:
            raise ValueError('Embedded notebook exceeds source size limit')
        job['notebook_sha256'] = sha(path)
        write(directory/'job-spec.json', job)
        write(directory/'kernel-metadata.json', dict(id=slug, title=slug.split('/')[1], code_file=path.name,
            language='python', kernel_type='notebook', is_private=True, enable_gpu=True, enable_tpu=False,
            enable_internet=True, machine_shape='NvidiaTeslaP100',
            dataset_sources=[f"{p['owner']}/{name}" for name,p in INPUTS.items()],
            kernel_sources=[], competition_sources=[], docker_image=GPU_IMAGE, docker_image_pinning_type='original'))
        jobs.append(job)
    manifest = prepared/'jobs_manifest.json'
    write(manifest, dict(schema='parallel_vision_jobs_v1', stage='research_matched_snn', run_id=run_id,
        round_id=round_id, jobs=jobs, vendor_provenance=provenance,
        human_fit_accepted=False, selection='Visual validation nominates only; later full-Wang human comparison decides'))
    return dict(jobs=str(manifest.resolve()), state=str((root.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-id', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.round_id)))
