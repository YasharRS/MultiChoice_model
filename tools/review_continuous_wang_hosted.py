"""Independently audit continuous Wang notebook results using the local human corpus."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

from tools import continuous_wang_hosted_loop as search
from tools import final_wang_kaggle_objective as objective
from tools import review_final_wang_hosted as native
from tools.propose_final_wang_fit import bind, circuit, coordinates, INITIAL, save


SCHEMA = 'continuous_wang_hosted_independent_review_v1'
R1, R3, R10 = search.R1, search.R3, search.R10
read, require = native.read, native.require


def compare_values(a, b):
    """Compare independently reconstructed aggregate values at the registered tolerance."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compare_values(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compare_values(x, y) for x, y in zip(a, b, strict=True))
    if type(a) is not bool and type(b) is not bool and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0., abs_tol=1e-12)
    return type(a) is type(b) and a == b


def verify_specification(state, inputs):
    """Verify the worker digest while keeping the independent scorer unchanged."""
    if state['specification'] == search.prior.digest(inputs):
        return 'exact_local_recomputation'
    baseline = inputs['baseline_R10']
    r1 = [record for wave in state['waves'] for record in wave['records']]
    scores = [row['score'] for row in (*r1, *state['R3'], *state['R10_attempts'])
              if row['score'].get('actual_native_objective') is True]
    arms = [score['arms']['no_image'] for score in scores]
    require(arms and all(arm == arms[0] and score['no_image_J'] == arm['objective']['J']
                         for score, arm in zip(scores, arms, strict=True)),
            'Checkpoint search inputs changed')
    # The constant no-image arm can differ by one floating-point bit across
    # platforms. Use the unanimous worker value only for the exact hash check.
    worker = dict(baseline, arms=dict(baseline['arms'], no_image=arms[0]),
                  no_image_J=arms[0]['objective']['J'])
    require(compare_values(worker, baseline)
            and state['specification'] == search.prior.digest(dict(inputs, baseline_R10=worker)),
            'Checkpoint search inputs changed')
    return 'exact_worker_digest_with_equivalent_no_image_arm'


def verify_order(state, center, protocol, guide, baseline, rebuild):
    """Walk the committed action sequence; R3/R10 must follow their own measured starter."""
    nominal = protocol['nominal_observations']
    archived = {search.prior.digest(p) for p in protocol['archived_R3_resolved']}
    forbidden = {search.prior.digest(p) for p in protocol['reservations']}
    forbidden.update(search.prior.digest(row['parameters']) for row in nominal)
    forbidden.update(search.prior.digest(row['parameters']) for row in protocol['initial_measurements'])
    pending = None
    final = None
    paired = iter(state['R3'])
    confirmed = iter(state['R10_attempts'])
    next_r3, next_r10 = next(paired, None), next(confirmed, None)
    measured = []
    for i, wave in enumerate(state['waves']):
        last = i == len(state['waves']) - 1
        require(wave['number'] == i + 1 and wave['expanded'] is False and len(wave['proposals']) == 1
                and len(wave['records']) <= 1 and pending is None and final is None,
                'Continuous search must reserve one candidate before the next evaluation')
        parameters, = wave['proposals']
        physical = circuit(parameters).to_dict()
        key = search.prior.digest(physical)
        require(key not in forbidden and coordinates(physical, center, INITIAL) is not None,
                'Proposal reused an archived/attempted circuit or changed its frozen four-parameter slice')
        forbidden.add(key)
        if not wave['records']:
            pending = dict(parameters=physical, repeat_ids=list(R1))
            continue
        row, = wave['records']
        require(row['parameters'] == physical, 'An R1 record belongs to another proposal')
        r1 = rebuild(row, R1)
        measured.append(r1)
        if not search.choose_repeat(dict(parameters=physical, score=r1), guide, archived):
            continue
        if next_r3 is None and last:
            pending = dict(parameters=physical, repeat_ids=list(R3))
            continue
        require(next_r3 is not None and next_r3['parameters'] == physical, 'R3 is missing or out of sequence')
        r3 = rebuild(next_r3, R3)
        measured.append(r3)
        wins = sum(value is not None and value < -search.GUARD_TOLERANCE for value in r3.get('per_repeat_J_delta', []))
        ready = wins >= 2 and search.accepted_r10(r3)
        require(next_r3['improved_pairs'] == wins and next_r3['eligible_to_lock'] is ready,
                'The observed paired R3 gates do not support its recorded disposition')
        next_r3 = next(paired, None)
        archived.add(key)
        if not ready:
            continue
        if next_r10 is None and last:
            pending = dict(parameters=physical, repeat_ids=list(R10))
            continue
        require(next_r10 is not None and next_r10['parameters'] == physical, 'R10 is missing or out of sequence')
        r10 = rebuild(next_r10, R10)
        measured.append(r10)
        passes = search.accepted_r10(r10)
        require(next_r10['accepted'] is passes, 'R10 margin and choice safeguards disagree with the stored outcome')
        if passes:
            final = (physical, r10)
        next_r10 = next(confirmed, None)
    require(state['pending'] == pending and next_r3 is None and next_r10 is None,
            'The checkpoint contains unbound repeat records or a different pending candidate')

    stored = state['final']
    require((stored is None) == (final is None), 'Checkpoint ran past its accepted R10 or missed a required report')
    if final is None:
        return measured, pending, None
    parameters, accepted = final
    require(stored['status'] == 'accepted' and stored['accepted'] is True
            and stored['recommended'] == 'locked_candidate'
            and stored['selection'] == dict(kind='paired_R3_candidate', parameters=parameters)
            and stored['R1_waves'] == state['waves'] and stored['R3'] == state['R3']
            and stored['R10_attempts'] == state['R10_attempts']
            and stored['archived_R1_count'] == len(protocol['initial_measurements'])
            and stored['archived_R1_sha256'] == search.prior.digest(protocol['initial_measurements']),
            'The released checkpoint changed its accepted identity or actual optimization evidence')
    native.compare_score(stored['locked_R10_report'], accepted)
    native.compare_score(stored['reference_R10_report'], baseline)
    return measured, pending, dict(status='accepted', accepted=True, recommended='locked_candidate',
                                   selection=stored['selection'], J=accepted['J'])


def unpack_capsule(package, code):
    with ZipFile(package) as archive:
        manifest = json.loads(archive.read('hosted_manifest.json'))
        files = manifest['files']
        require(manifest['raw_human_records_included'] is False
                and manifest['image_level_human_outcomes_included'] is False
                and manifest['aggregate_human_targets_included'] is True
                and len(archive.namelist()) == len(set(archive.namelist()))
                and set(archive.namelist()) == {*files, 'hosted_manifest.json'},
                'Use an exact aggregate-only private capsule')
        for name, expected in files.items():
            path = (code / name).resolve()
            require(path.is_relative_to(code) and '\\' not in name and all(
                p not in ('..', '.') for p in PurePosixPath(name).parts), 'Invalid packaged source path')
            contents = archive.read(name)
            require(sha256(contents).hexdigest() == expected, 'Hosted capsule member hash differs')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
    return manifest


def verify_release(root, state, measured, baseline, expected_sha256):
    release = root/'release_sha256.json'
    if not release.is_file():
        return dict(verified_release_files=0, final_release_complete=False)
    require(state['final'] is not None, 'Final files cannot be released before acceptance')
    listing = read(release)
    require({'final_result.json', 'optimized_wang_parameters.json'} <= set(listing),
            'The release is missing the final score or parameter file')
    for name, expected in listing.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and native.sha(path) == expected, 'Released artifact hash changed')
    report = read(root/'final_result.json')
    parameters = state['final']['selection']['parameters']
    require(all(report.get(key) == value for key, value in state['final'].items())
            and report['package_sha256'] == expected_sha256
            and report['selected_wang_parameters'] == report['recommended_wang_parameters'] == parameters
            and read(root/'optimized_wang_parameters.json') == parameters,
            'Final report differs from the approved R10 evidence')
    native.compare_score(report['recommended_R10_report'], measured[-1])
    native.compare_score(report['reference_R10_report'], baseline)
    return dict(verified_release_files=len(listing), final_release_complete=True)


def audit(package, expected_sha256, root, *, registration, t11_reference=None):
    package, root = Path(package).resolve(strict=True), Path(root).resolve(strict=True)
    review_source = bind(__file__)
    package_ref = bind(package)
    require(package_ref['sha256'] == expected_sha256, 'Unexpected private notebook input capsule')
    identity = read(root/'source_identity.json')
    registration_ref = bind(registration)
    require(identity['package_sha256'] == expected_sha256 and identity['objective'] == registration_ref['sha256'],
            'Output does not bind the original capsule and locally locked objective')
    task = identity['task']
    local_target = objective.export_target(Path(registration_ref['path']), task, t11_reference=t11_reference)
    with TemporaryDirectory(prefix='wang_audit_') as tmp:
        code = Path(tmp).resolve()
        manifest = unpack_capsule(package, code)
        job = read(code/'base_job.json')
        packaged = read(code/'objective_summary.json')
        study = read(code/'hosted_study.json')
        paired_plan = read(code/'paired_plan.json')
        require(study['schema'] == 'continuous_wang_hosted_study_v1' and
                study['task'] == packaged['task'] == manifest['task'] == task and
                study['registration_sha256'] == packaged['registration_sha256'] == registration_ref['sha256'],
                'The frozen task, objective and packaged protocol differ')
        objective.checked_target(packaged)
        require(set(packaged) == {*local_target, 'warm_start_measurements'}
                and all(compare_values(packaged[field], value) for field, value in local_target.items()),
                'Hosted aggregate target does not reproduce from the local human corpus and paired reference')

        plan = paired_plan['repeats']
        native.coverage(plan, task)
        capsule = native.load_capsule(job, code)
        center = native.incumbent(task).to_dict()
        baseline = native.scoring_record(local_target, center, R10, None, reference=True)
        packaged_baseline = native.scoring_record(packaged, center, R10, None, reference=True)
        native.compare_score(packaged_baseline, baseline)
        state = read(root/'optimization'/'checkpoint.json')
        require(state['schema'] == search.SCHEMA and state['task'] == task
                and state['incarnation'] == expected_sha256, 'The hosted checkpoint belongs to another task or capsule')
        protocol = dict(study['search'], initial_measurements=packaged['warm_start_measurements'])
        inputs = dict(task=task, incarnation=expected_sha256, center=center,
            initial=protocol['initial_measurements'], baseline_R10=packaged_baseline,
            guide=packaged['repeat_variability_guide'], **study['search'])
        search.verify_checkpoint(state, root/'optimization', task)
        specification_proof = verify_specification(state, inputs)

        replayed_repeats, seed_sessions = {}, {}

        def repeat_rows(parameters, repeat):
            seed = plan[repeat]['seed']
            if seed not in seed_sessions:
                seed_sessions[seed] = native.audit_seed_replay(root, seed, paired_plan['anchors'][str(seed)],
                                                               code, capsule, job)
            key = (native.digest(parameters), repeat)
            if key not in replayed_repeats:
                replayed_repeats[key] = native.audit_repeat(root, plan, parameters, repeat, capsule, job,
                                                            seed_sessions[seed])
            return replayed_repeats[key]

        def rebuild(row, tier):
            supplied = row['score']
            parameters = row['parameters']
            rows = []
            for repeat in tier:
                reconstructed = repeat_rows(parameters, repeat)
                if reconstructed is None:
                    rows = None
                    break
                rows.extend(reconstructed)
            score = native.scoring_record(local_target, parameters, tier, rows)
            native.compare_score(supplied, score)
            return score

        measured, pending, disposition = verify_order(state, center, protocol, packaged['repeat_variability_guide'],
                                                       baseline, rebuild)
        pending_repeats = []
        if pending:
            for repeat in pending['repeat_ids']:
                p = root/'native'/'trials'/native.digest(pending['parameters'])/f'repeat-{repeat:02d}'/'complete.json'
                if not p.is_file():
                    break
                result = repeat_rows(pending['parameters'], repeat)
                pending_repeats.append(dict(repeat=repeat, native_controls_eligible=result is not None,
                                            native_paths=len(result) if result is not None else 0))
                if result is None:
                    break
        release = verify_release(root, state, measured, baseline, expected_sha256)

    require(bind(package) == package_ref, 'The original input changed during independent replay')
    require(bind(__file__) == review_source, 'The reviewer changed during independent replay')
    return dict(identity, schema=SCHEMA, source=review_source, input_capsule=package_ref,
                local_objective_registration=registration_ref, measured_reports=measured,
                checkpoint_specification_validation=specification_proof,
                verified_new_measurements=sum(len(r['repeat_ids']) == 1 and r['actual_native_objective'] for r in measured),
                verified_dual_replay_seeds=sorted(seed_sessions), pending=pending,
                independently_verified_pending_repeats=pending_repeats,
                verified_disposition=disposition, **release)


def audit_zip(package, expected_sha256, path, *, registration, t11_reference=None):
    from tools.backup_zip_transport import validate_archive

    source = bind(path)
    free = disk_usage(gettempdir()).free
    with ZipFile(path) as archive:
        files = validate_archive(archive, free, free)
        paths = {PurePosixPath(name) for name in files}
        directories = {parent for p in paths for parent in p.parents if parent.parts}
        names = {p.as_posix().casefold() for p in paths | directories}
        require(len(paths) == len(files) and not paths & directories and len(names) == len(paths | directories),
                'Ambiguous hosted result archive paths')
        require(all(p.parts and p.parts[0] == 'wang_fit' and p.as_posix() in files and
                    all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', part) and not part.endswith('.') and
                        not re.fullmatch(r'(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])', part.split('.')[0])
                        for part in p.parts) for p in paths), 'Use the single safe wang_fit output tree')
        with TemporaryDirectory(prefix='wang_review_') as tmp:
            stage = Path(tmp)
            for p in sorted(paths):
                destination = stage.joinpath(*p.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(files[p.as_posix()]) as stream, destination.open('xb') as out:
                    copyfileobj(stream, out)
            result = audit(package, expected_sha256, stage/'wang_fit', registration=registration,
                           t11_reference=t11_reference)
    require(bind(path) == source, 'The source ZIP changed during independent replay')
    return dict(result, recovery_transport='interactive_editor_zip', source_zip=source, snapshot_files=len(files))


def audit_inventory(package, expected_sha256, path, ref, version, *, registration, t11_reference=None):
    from tools.vision_artifacts import _io_path
    from tools.windows_artifact_inventory import WindowsArtifactInventory

    path = Path(path).resolve(strict=True)
    source = bind(path)
    job_name = read(path)['job']
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', job_name) and path.parent.name == 'artifact_inventory'
            and path.name in (job_name + '.json', job_name + '--' + source['sha256'] + '.json')
            and type(version) is int and version > 0
            and re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', ref),
            'Use an exact saved notebook version and its backup inventory')
    job = dict(job=job_name, account=ref.split('/')[0], kernel_slug=ref)
    inventory = WindowsArtifactInventory(path, job, dict(version_number=version), path.parent.parent)
    scratch = path.parent.parent
    if os.name == 'nt':
        # Keep the hard-link projection on the same volume and short enough
        # for the native readers and cleanup to open nested activity paths.
        system_temp = Path(gettempdir()).resolve()
        if system_temp.drive.casefold() == scratch.drive.casefold():
            scratch = min((scratch, system_temp), key=lambda directory: len(str(directory)))
    with TemporaryDirectory(dir=scratch, prefix='wang_review_') as temp:
        root = Path(temp)/'wang_fit'
        for name, local in inventory.verified.items():
            if name.startswith('wang_fit/'):
                destination = _io_path(root / name.removeprefix('wang_fit/'))
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(local, destination)
        result = audit(package, expected_sha256, root, registration=registration, t11_reference=t11_reference)
    require(bind(path) == source, 'The inventory changed during independent replay')
    return dict(result, kaggle_ref=ref, kaggle_version=version, inventory=source,
                whole_version_preserved=inventory.value['backup_complete'])


def main():
    parser = ArgumentParser(description=__doc__)
    for argument in ('package', 'registration', 't11-reference', 'output'):
        parser.add_argument('--' + argument, type=Path, required=argument in ('package', 'registration'))
    parser.add_argument('--expected-sha256', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    for argument in ('results', 'results-zip', 'inventory'):
        source.add_argument('--' + argument, type=Path)
    parser.add_argument('--ref')
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    base = (args.package, args.expected_sha256)
    options = dict(registration=args.registration, t11_reference=args.t11_reference)
    if args.inventory:
        require(args.ref, 'An exact notebook ref is required with its artifact inventory')
        result = audit_inventory(*base, args.inventory, args.ref, args.version, **options)
    elif args.results_zip:
        result = audit_zip(*base, args.results_zip, **options)
    else:
        result = audit(*base, args.results, **options)
    print(json.dumps(save(args.output, result) if args.output else result, ensure_ascii=False))


if __name__ == '__main__':
    main()
