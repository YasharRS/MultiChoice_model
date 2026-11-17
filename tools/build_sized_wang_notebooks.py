"""Build complete sized Wang fit notebooks against the verified v3 sensory capsules."""

from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import nbformat

from behavioral.research.final_wang_native import incumbent
from tools import build_final_wang_kaggle_notebooks as original
from tools import final_wang_kaggle_objective as objective
from tools.final_wang_kaggle_gpu import coverage, digest
from tools.propose_final_wang_fit import bind, checked, circuit, require, save
from tools.watch_continuous_wang_hosted import validate_handoff


ROOT = Path(__file__).resolve().parents[1]
MODELS = {'3class': ('t11', 3000), '4class': ('W0', 4000)}
SIZED_MODULES = ('decision/config.py', 'decision/synaptic_precision_graph.py',
                 'decision/sized_kinetic_validation.py', 'tools/final_wang_kaggle_gpu.py',
                 'tools/sized_wang_hosted_entry.py')
LEGACY_MEASUREMENTS = ('reference_arms', 'reference_repeats', 'reference_neural_intervals_R10',
                       'repeat_variability_guide', 'warm_start_measurements')


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def origin(task, finalizer, handoff, item, recovery):
    selected = finalizer['tasks'][task]
    review = checked(selected['independent'])
    extension = checked(selected['continuation'])
    parent = checked(extension['child_exact'])
    receipt = checked(recovery)
    require(selected['status'] == 'independently_verified' and review['task'] == task
            and review['whole_version_preserved'] is True and review['kaggle_version'] == 3
            and review['input_capsule'] == item['input_capsule']
            and review['local_objective_registration'] == checked(handoff)['objective']
            and extension['child_review'] == selected['independent'] and extension['child_version'] == 3
            and extension['status'] == 'verified_append_only_optimizer_and_native_evidence'
            and parent['task'] == task and parent['version'] == 3 and parent['handoff'] == handoff
            and receipt['task'] == task and receipt['exact_run'] == extension['child_exact']
            and receipt['handoff'] == handoff and receipt['source_review'] == selected['independent']
            and receipt['input_capsule'] == item['input_capsule'],
            'The size study requires the two independently verified v3 recoveries')
    if task == '3class':
        scored = [row for row in review['measured_reports'] if row['repeat_ids'] == [0, 1, 2]
                  and row['actual_native_objective'] and row['complete_coverage'] and row['native_controls_eligible']]
        require(scored, 'No eligible exact v3 t11 R3 setting exists')
        center = circuit(min(scored, key=lambda row: row['J'])['parameters']).to_dict()
        choice = 'minimum_v3_R3_cost_start_location'
    else:
        center = incumbent(task).to_dict()
        choice = 'W0_frozen_reference_start_location'
    return center, dict(saved_ref=parent['ref'], saved_version=3, selection=choice,
                         review_sha256=selected['independent']['sha256'],
                         prior_checkpoint_sha256=receipt['checkpoint_files_sha256']['optimization/checkpoint.json'])


def overlays(task, size, center, provenance, capsule, registration):
    with ZipFile(capsule['path']) as archive:
        manifest = json.loads(archive.read('hosted_manifest.json'))
        files = manifest['files']
        entries = archive.namelist()
        require(manifest['task'] == task and manifest['raw_human_records_included'] is False
                and manifest['image_level_human_outcomes_included'] is False
                and manifest['aggregate_human_targets_included'] is True
                and len(entries) == len(set(entries)) and set(entries) == set(files) | {'hosted_manifest.json'},
                'Only the unchanged aggregate-only input capsule is allowed')

        def load(name):
            data = archive.read(name)
            require(sha256(data).hexdigest() == files[name], 'Archived member differs: ' + name)
            return json.loads(data)

        job = load('base_job.json')
        target = load('objective_summary.json')
        original_study = load('hosted_study.json')
        coverage(load('paired_plan.json')['repeats'], task)
    require(job['tasks'] == [task] and target['task'] == original_study['task'] == task
            and target['registration_sha256'] == original_study['registration_sha256'] == registration['sha256'],
            'Objective or task changed between frozen archives')
    objective.checked_target(target)
    target = {key: value for key, value in target.items() if key not in LEGACY_MEASUREMENTS}
    require(set(original_study['search']) == {'reservations', 'nominal_observations', 'archived_R3_resolved'},
            'Reviewed continuous fitting policy changed')
    study = dict(original_study, search={name: [] for name in original_study['search']})
    geometry = dict(schema='sized_wang_native_geometry_v1', task=task, total_neurons=size, center=center)
    geometry['geometry_sha256'] = digest(geometry)
    job['geometry'] = geometry
    sized = dict(schema='sized_wang_fit_v1', task=task, total_neurons=size, center=center, origin=provenance)
    overlay = {'base_job.json': encoded(job), 'objective_summary.json': encoded(target),
               'hosted_study.json': encoded(study), 'sized_fit.json': encoded(sized)}
    for name in SIZED_MODULES:
        data = (ROOT / name).read_bytes()
        compile(data, name, 'exec')
        overlay[name] = data
    return overlay, geometry


INSTALL_OVERLAY = '''
from base64 import b64decode
observed_overlay = {}
for name, payload in OVERLAY.items():
    decoded = b64decode(payload, validate=True)
    observed_overlay[name] = hashlib.sha256(decoded).hexdigest()
if observed_overlay != OVERLAY_SHA256:
    raise RuntimeError("Sized study source overlay does not match its sealed file hashes")
identity = dict(base_sha256=PAYLOAD_SHA256, overlay_sha256=observed_overlay)
if hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest() != PACKAGE_SHA256:
    raise RuntimeError("Sized study incarnation differs from its verified sources")
for name, payload in OVERLAY.items():
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\\\" in name:
        raise RuntimeError("Unsafe sized source path")
    destination = code / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b64decode(payload, validate=True))
'''


def write_notebook(path, task, model, size, item, geometry, overlay, package, file_hashes, dataset):
    capsule = item['input_capsule']
    body = original.BOOT
    marker = 'nvcc = subprocess.run(["nvcc", "--version"]'
    require(body.count(marker) == 1, 'Original CUDA bootstrap marker changed')
    body = body.replace(marker, INSTALL_OVERLAY + '\n' + marker, 1)
    body = body.replace('"wang-source-" + PAYLOAD_SHA256[:16]', '"wang-sized-source-" + PACKAGE_SHA256[:16]', 1)
    body = body.replace('from tools import final_wang_kaggle_entry as hosted',
                        'from tools import sized_wang_hosted_entry as hosted', 1)
    body = body.replace('package_sha256=PAYLOAD_SHA256)', 'package_sha256=PACKAGE_SHA256)', 1)

    marker = '    copytree(old, output)'
    require(body.count(marker) == 1, 'Original resume mount check changed')
    body = body.replace(marker, '''    recovered = json.loads((old / "source_identity.json").read_text())
    expected = dict(task=TASK, total_neurons=TOTAL_NEURONS, package_sha256=PACKAGE_SHA256,
                    geometry_sha256=GEOMETRY_SHA256)
    if any(recovered.get(key) != value for key, value in expected.items()):
        raise ValueError("Select a checkpoint from this exact enlarged notebook. Start the first enlarged run with RESUME_FROM empty.")
''' + marker)

    source = (f'PAYLOAD = {Path(capsule["path"]).name!r}\nPAYLOAD_SHA256 = {capsule["sha256"]!r}\n'
              f'RESUME_FROM = ""\nTASK = {task!r}\nTOTAL_NEURONS = {size}\n'
              f'GEOMETRY_SHA256 = {geometry["geometry_sha256"]!r}\nPACKAGE_SHA256 = {package!r}\n'
              f'OVERLAY_SHA256 = {file_hashes!r}\n'
              f'OVERLAY = { {name: b64encode(data).decode() for name, data in overlay.items()}!r}\n'
              + original.with_cuda_setup(body))
    compile(source, path.name, 'exec')
    instructions = f'''# {model} · Full Wang fit · {size:,} neurons

Attach the original private dataset `{dataset}` version 1 containing `{Path(capsule['path']).name}`.
Select **GPU T4 ×2** and **Internet On**. To start this enlarged study, leave `RESUME_FROM` empty,
then choose **Save Version → Save & Run All**. The original v3 verified inputs and starting
parameters are already bound to this notebook. All reference and candidate costs are measured anew
on the enlarged geometry, on every original stimulus, using the locked objective and observers.

Final outputs and recoverable checkpoints appear under `/kaggle/working/wang_fit`. After a pause,
attach the saved output of this exact enlarged notebook, set `RESUME_FROM` to its mounted `wang_fit`
folder, and choose **Save & Run All** in a new session. A saved size-2,000 optimizer does not belong
to this study. Only the exact enlarged identity can resume it.
'''
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(instructions),
                                         nbformat.v4.new_code_cell(source)],
                                 metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')))
    nbformat.validate(nb)
    with path.open('x', encoding='utf-8') as stream:
        nbformat.write(nb, stream)
    return bind(path)


def build(finalizer, recovery_root, output):
    source = bind(finalizer)
    frozen = checked(source)
    handoff, tasks = validate_handoff(frozen['inputs']['handoff']['path'])
    require(handoff == frozen['inputs']['handoff'] and frozen['inputs']['version'] == 3,
            'Use the sealed v3 finalizer')
    registration = checked(handoff)['objective']
    checked(registration)
    output.mkdir(exist_ok=False)
    records = {}
    for task, (model, size) in MODELS.items():
        item = tasks[task]
        recovery = bind(recovery_root/task/'resume.json')
        center, custody = origin(task, frozen, handoff, item, recovery)
        overlay, geometry = overlays(task, size, center, custody, item['input_capsule'], registration)
        hashes = {name: sha256(data).hexdigest() for name, data in overlay.items()}
        package = digest(dict(base_sha256=item['input_capsule']['sha256'], overlay_sha256=hashes))
        dataset = checked(recovery)['required_input_dataset']
        require(dataset['is_private'] is True and dataset['version'] == 1, 'Expected the sealed private input')
        launch = write_notebook(output/f'{model}_Wang_{size}_full_fit.ipynb', task, model, size, item, geometry,
                                overlay, package, hashes, dataset['ref'])
        records[task] = dict(notebook=launch, input_capsule=item['input_capsule'], input_dataset=dataset,
                             incarnation=package, geometry=geometry, origin=custody, source_overlay_sha256=hashes,
                             images=objective.TASKS[task][1], observations=objective.TASKS[task][2])
    return save(output/'handoff.json', dict(schema='sized_wang_full_fit_handoff_v1', objective=registration,
        finalizer=source, original_input_handoff=handoff, tasks=records, old_costs_imported=0,
        verified_on_remote_GPU=False, remote_submissions=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('finalizer', 'recovery-root', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    print(build(**vars(cli.parse_args())))
