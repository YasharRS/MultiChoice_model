"""Prepare six private actual-gain component pilots without submitting them."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
import zipfile
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.population_gain_api import read, sha, bind, BASE, DESIGN, PARENT
from tools.build_v30_native_image_jobs import pack_source, WEIGHTS
from tools.build_nmda_charge_image_jobs import BOOT, GPU_IMAGE
from tools.kaggle_parallel_vision import write_json
from tools.population_gain_sources import materialize
from behavioral.research.population_gain_plan import make_plan, load_capsule

ROLES = [('yasharrs', 'yasharrs', '3class', .25), ('yshahir', 'yshahir', '3class', .5),
         ('aahm18766', 'aahm18766', '3class', 2.), ('yasharrshahir', 'personal', '4class', .25),
         ('ibrainbytes', 'ibrainbytes', '4class', .5), ('barekati77', 'barekati77', '4class', 2.)]


def pack(spec, task, target, work):
    """Reuse the streaming guarded packer; change only the new source declaration."""
    portable = work / (task + '_portable')
    original = target / ('assembled_' + task + '.zip')
    value = pack_source(spec, original, portable)
    metadata = deepcopy(value['source_manifest'])
    metadata.update(schema='private_persistent_population_common_gain_components_v30',
                    explicit_circuit_extension='No circuit/event-size changes; fixed task head, static cleanTRAIN scale, global common sensory gain only.',
                    contains_participant_targets=False, contains_participant_identifiers=False,
                    population_weights_in_source=False, persistent_person_gain_is_population_hypothesis=True)
    literal = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
    destination = target / ('source_' + task + '.zip')
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as new:
        for info in old.infolist():
            if info.filename == 'source_manifest.json':
                new.writestr(info.filename, literal)
                continue
            with old.open(info) as source, new.open(info.filename, 'w') as dest:
                shutil.copyfileobj(source, dest, 1024 ** 2)
    (portable / 'source_manifest.json').write_bytes(literal)
    value.update(bundle=destination, source_manifest=metadata)
    return value


def build(stamp, quota):
    tick, cpu = time.monotonic(), time.process_time()
    if DESIGN.exists():
        raise FileExistsError('Preserve every prospective scientific registration')
    materialize(ROOT)
    sensitivity = read(ROOT / 'research/STABLE_SUBJECT_SENSITIVITY_REVIEW_20261104_v30.json')
    if not all(sensitivity['tasks'][t]['eligible_for_registered_person_heterogeneity_control'] for t in ('3class', '4class')):
        raise ValueError('Independent TRAIN participant-consistency evidence required')
    quotas = read(quota)
    for account, profile, task, fraction in ROLES:
        q = quotas[account]
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['profile'] != profile or q['status'] != 'available' or q['remaining_hours'] < 1.5 or not 0 <= age < 600:
            raise ValueError('Fresh actual account quota and 90minute operational allowance required')
    parent_manifest = read(PARENT)
    parents = {t: next(j for j in parent_manifest['jobs'] if j['tasks'] == [t] and j['current_synaptic_image_v30']) for t in ('3class', '4class')}
    prep = read(BASE / 'recurrence_image_inputs_02/preparation.json')
    specs = {t: prep['tasks'][t] for t in parents}
    run = 'goal30-population-gain-' + stamp
    target, work = ROOT / 'dist/kaggle_parallel_vision' / run, ROOT.parent / 'work/kaggle_parallel_vision' / run
    if target.exists() or work.exists():
        raise FileExistsError('Never overwrite a prior preparation or ambiguous run')
    # Source ZIPs/portable mirrors, six full raw-output banks and save reserve.
    batches = sum(len(parents[t]['native_plan']['batches']) for _, _, t, _ in ROLES)
    source_bound = sum(Path(specs[t]['parent_job']['bundle_path']).stat().st_size for t in parents)
    required = source_bound * 5 + batches * 3 * 1024 ** 2 + 150 * 1024 ** 2 + 512 * 1024 ** 2
    free = shutil.disk_usage(ROOT.anchor).free
    if free < required:
        raise OSError('All raw outputs/source/cache and save reserve exceed free storage')
    target.mkdir(parents=True)
    work.mkdir(parents=True)
    packs = {t: pack(specs[t], t, target, work) for t in parents}
    design = dict(schema='prospective_persistent_population_common_gain_native_control_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(), status='registered_before_native_component_measurements',
        goal=bind(ROOT / 'research/HUMAN_FIT_GOAL_20261104_v30.json'),
        motivation=bind(ROOT / 'research/STABLE_SUBJECT_SENSITIVITY_REVIEW_20261104_v30.json'),
        protocol=prep['protocol'], parent_manifest=bind(PARENT), jobs={},
        hypothesis='One latent gain per virtual person, shared across classes/images/noises; population distribution is independently fitted per task. Stable person differences motivate, but do not prove, gain as their cause.',
        fractions=[.25, .5, 1., 2.], cached_fraction=1.,
        families={'moderate': {'low': .5, 'low_weight_per_lambda': 2/3, 'high': 2., 'high_weight_per_lambda': 1/3},
                  'wide': {'low': .25, 'low_weight_per_lambda': 4/7, 'high': 2., 'high_weight_per_lambda': 3/7}},
        distribution='reference weight1-lambda,0<=lambda<=1;both families E[gain_fraction]=1;one gain sampled once per virtual person, not per image/bin/class.',
        fitted_parameters='One lambda/task; two predeclared distribution families, inner source-group selection, reference favored on ties. No individual human outcome fitted separately.',
        component_semantics='Every conditional prediction must use actual native full2000-neuron R3 component trajectories. Analytic finite mixtures are marginal population probabilities, not extra neural trials or finalR10.',
        ownTRAIN_only='Same source0 class-balanced ten sources/class and all5noises. Five inner-source folds for lambda/family; lock before any original outer-held evaluation.',
        evidence_unchanged='Frozen current SNN/head/causalregionalRFF/q95/contrast/window; raw nonnegative evidence, no class probabilities or image/noise-dependent normalization.',
        synthetic_controls='The original rotating40Hz controls have an explicit fixed-rate input and stay40Hz at every gain. This tests the unchanged circuit, not performance at weak image evidence.',
        physical='Same full2000neurons/20replicas/device,dt.1ms,Euler,float64,all recurrent/synaptic parameters default; complete CPU-CUDA/default-old-image/concurrent/Hz/readback proofs required.',
        readout='Unchanged protected task readout20Hz/50mscausal/50msdwell/gate.25K3,0K4. Omissions/ties remain errors and are not assigned confidence or time.',
        objective='Original choice JSD/accuracy human-human scales; five separate choice/bias/omission/tie guards. No time/confidence calibration can rescue failed choice guards. Original200margins unchanged.',
        screening='Evaluate lambda0 reference and continuous bounded lambda with deterministic scalar minimization of ownTRAIN joint-choice loss; family selection only innerTRAIN/CV. All attempted weights retained. Do not optimize raw pooled accuracy.',
        promotion='Only if complete native proofs, no-worse original five choice guards and >=5% original normalized choice-loss improvement on inner validation. Then confirm remaining source0TRAIN before original outerfolds. No final identity/subject fit claimed.',
        prior_noise_distinction='Old additive Gaussian noises varied by class pool/bin/trial. This is positive gain common to every class and persistent across all images for a virtual person; not a renamed rerun of those controls.',
        prior_costs=bind(BASE / 'account_costs_after_sensory_fulltrain_01.json'),
        no_raw_human_upload=True, no_human_targets_upload=True, new_SNN_training=False,
        new_connector_training=False, new_observer_fits=0, human_fit_accepted=False, goal_complete=False)
    jobs = []
    for account, profile, task, fraction in ROLES:
        parent, spec, bundle = parents[task], specs[task], packs[task]
        old_spec = parent['synaptic_image_design']
        capsule = load_capsule(Path(bundle['portable']) / parent['evidence_capsule']['relative_directory'],
                               parent['evidence_capsule']['manifest_sha256'], task, parent['expected_checkpoint_sha256'][task])
        plan = make_plan(capsule, task, old_spec['reference'], old_spec['base'], old_spec['owner'], old_spec['image_indices'], fraction)
        name = f"wang-pgain{str(fraction).replace('.', 'p')}-{task[0]}c"
        directory = target / name
        directory.mkdir()
        job = deepcopy(parent)
        for key in list(job):
            if key.startswith('current_') or key in ('synaptic_image_design', 'notebook_sha256'):
                job.pop(key, None)
        program = dict(task=task, account=account, profile=profile, gain_fraction=fraction,
                       reference=old_spec['reference'], base=old_spec['base'], owner=old_spec['owner'], image_indices=old_spec['image_indices'])
        digest = sha(bundle['bundle'])
        job.update(job=name, account=account, profile=profile, directory=str(directory), kernel_slug=account+'/'+name+'-'+stamp,
            run_id=run, stage='research_Goal30_population_gain_components',
            family=f'{task} persistent class-common population-gain component{fraction:g}; actual full2000-neuron R3 ownTRAIN',
            operation='population_common_gain_native_component', bundle_path=str(bundle['bundle']), bundle_sha256=digest,
            bundle_input=dict(ref=account+'/wang-pgain-source-'+task[0]+'c-'+digest[:12], file_name='wang_population_gain.bin',version=1,sha256=digest,is_private=True),
            source_manifest_sha256=sha(bundle['portable']/'source_manifest.json'),
            evidence_origin_manifest=str(bundle['portable']/parent['evidence_capsule']['relative_directory']/'manifest.json'),
            native_plan=plan, native_execution=plan['native_execution'], required_GPU_workers=2,
            current_population_gain_v30=True, population_gain_design=program,
            changed_parameters=['common_sensory_gain_fraction'], circuit_variant='population_gain_default_circuit_v30',
            baseline_anchor=bundle['anchor'], human_supervised_connector=task=='3class',
            recurrent_fitting=True, snn_training=False, human_data_uploaded=False, human_fitting=False,
            wall_seconds=43200, software_notebook_cap_seconds=None, expected_version_number=1,
            no_automatic_retry=False, no_automatic_next_stage=True)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        code = BOOT.replace('behavioral.research.nmda_charge_image_gpu', 'behavioral.research.population_gain_gpu').replace('validation_evidence/nmda_charge', 'validation_evidence/synaptic_precision')
        literal = base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code = code.replace('JOB_LITERAL', repr(literal))
        ast.parse(code)
        import nbformat
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Persistent population-gain control\nFull2000-neuron native Wang; fixed SNN/head/circuit; R3 components, no raw humans/targets; not an accepted fit.'),nbformat.v4.new_code_cell(code)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'population_gain.ipynb'
        nbformat.write(notebook,path)
        job['notebook_sha256']=sha(path)
        write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
            language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
        design['jobs'][name]=program
    source_names=['behavioral/research/population_gain_plan.py','behavioral/research/population_gain_gpu.py',
                  'behavioral/research/population_gain_validation.py','tools/population_gain_sources.py',
                  'tools/population_gain_api.py','tools/build_population_gain_jobs.py']
    design['source_sha256']={name:sha(ROOT/name) for name in source_names}
    design['planned_new_native_paths']=sum(j['native_plan']['coverage']['native_data_paths'] for j in jobs)
    write_json(DESIGN,design)
    manifest=target/'jobs_manifest.json'
    write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_Goal30_population_gain_components',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),
        input_weight_backup_root=str(WEIGHTS),quota_at_preparation=bind(quota),canonical_batches={j['job']:len(j['native_plan']['batches']) for j in jobs},
        planned_new_native_paths=design['planned_new_native_paths'],source_bundles={t:bind(p['bundle']) for t,p in packs.items()},
        storage_required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_GPU_submissions=0,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',required=True)
    parser.add_argument('--quota',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.stamp,args.quota)))
