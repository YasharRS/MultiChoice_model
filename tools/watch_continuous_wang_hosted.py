"""Observe and preserve the two exact, independently launched Wang notebooks."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlsplit

from tools.kaggle_parallel_vision import (
    TERMINAL, account_client, error_info, get_existing, normalize_kernel_ref, notebook_fingerprint,
    safe_message, state_lock, write_json,
)
from tools.kaggle_portal_cli import read_recent_runs
from tools.private_artifact_archive import download, remote_inventory, sdk_types


SCHEMA = 'continuous_wang_hosted_watch_v1'
HANDOFF = 'continuous_wang_independent_notebooks_handoff_v1'
RESUME_PREPARATION = 'continuous_wang_hosted_resume_preparation_v1'
OWNERS = {'3class': 'yasharrs', '4class': 'hmohammadi03'}
W0_YSHAHIR_REF = 'yshahir/notebook7535f4c07b'
REF = re.compile(r'([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)')
GPU = re.compile(r'(\d+),\s*(?:Tesla T4|NVIDIA T4),\s*(\d+),\s*(\d+)')
BELOW_MIN_VERSION = object()
INVENTORY_KEYS = ('session_status', 'status', 'available_files', 'downloaded_files', 'downloaded_bytes',
                  'backup_complete', 'listing_stale')


def one(job, saved, output):
    from tools.backup_vision_outputs import one as backup

    return backup(job, saved, output)


def now():
    return datetime.now(timezone.utc)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bind(path):
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        return dict(path=str(path), sha256=file_digest(stream, 'sha256').hexdigest())


def validate_handoff(path):
    receipt = bind(path)
    data = read(receipt['path'])
    expected = {row['task']: row for row in data['tasks']}
    require(data['schema'] == HANDOFF and len(data['tasks']) == 2 and set(expected) == set(OWNERS),
            'Use the sealed two-notebook handoff')
    root = Path(receipt['path']).parent
    for row in expected.values():
        require(row['raw_human_records_included'] is False and row['image_level_human_outcomes_included'] is False
                and row['aggregate_class_noise_human_targets_included'] is True,
                'Only aggregate-only packed behavioral inputs are allowed')
        for field in ('notebook', 'input_capsule'):
            ref = row[field]
            require(Path(ref['path']).resolve().parent == root and bind(ref['path']) == ref,
                    'The local notebook or paired payload differs from the sealed handoff')
    return receipt, expected


def parse_ref(value, owner, version=None, *, min_version=None):
    if version is not None:
        require(type(version) is int and version > 0, 'The saved version must be a positive ordinal')
    if min_version is not None:
        require(type(min_version) is int and min_version > 0 and version is None,
                'A minimum saved version must be positive and cannot also select an exact ordinal')
    if value is None:
        require(version is None and min_version is None, 'A saved version needs an explicit notebook ref')
        return None
    session = None
    if '://' in value:
        url = urlsplit(value)
        require(url.scheme == 'https' and url.netloc.lower() in ('kaggle.com', 'www.kaggle.com') and not url.fragment,
                'Use an official Kaggle notebook or run link')
        match = re.fullmatch(r'/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)(?:/edit(?:/run/([1-9][0-9]*))?|/output)?/?',
                             url.path)
        require(match is not None, 'Use a saved Kaggle notebook or run link')
        value, path_id = match.groups()
        query = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
        require(set(query) <= {'scriptVersionId'} and len(query.get('scriptVersionId', [])) <= 1,
                'Run link contains ambiguous session identifiers')
        query_id = query.get('scriptVersionId', [None])[0]
        require(not query_id or re.fullmatch(r'[1-9][0-9]*', query_id), 'Unexpected Kaggle session identifier')
        require(not (path_id and query_id and path_id != query_id), 'Run and view identify different sessions')
        session = path_id or query_id
    match = REF.fullmatch(value)
    require(match is not None and match[1].casefold() == owner.casefold(),
            f'Only the assigned owner {owner} may supply this task')
    result = dict(ref=owner + '/' + match[2], version=version, session_link_id=session)
    if min_version is not None:
        require(session is None, 'A minimum version needs the notebook ref, without a session ID')
        result['min_version'] = min_version
    return result


def w0_selection(value, version, min_version, *, use_yshahir=False):
    owner = 'yshahir' if use_yshahir else OWNERS['4class']
    selected = parse_ref(value, owner, version, min_version=min_version)
    if use_yshahir:
        require(selected is not None and selected['ref'].casefold() == W0_YSHAHIR_REF,
                'The alternate owner is limited to the specific saved W0 notebook')
        selected['ref'] = W0_YSHAHIR_REF
    return selected


def owner_for(task, ref=None):
    return 'yshahir' if task == '4class' and ref == W0_YSHAHIR_REF else OWNERS[task]


def matches_selection(ref, version, selection):
    if selection is None:
        return True
    return (ref == selection['ref'] and selection['version'] in (None, version)
            and (selection.get('min_version') is None or
                 (type(version) is int and version >= selection['min_version'])))


def resume_selection(task, item, handoff, selection, path):
    """Bind the prepared source without loading numerical dependencies in the API process."""
    if path is None:
        return selection
    require(selection is not None and type(selection['version']) is int and selection['version'] > 0,
            'Prepared resume monitoring requires an explicit notebook ref and exact saved version')
    receipt = bind(path)
    prepared = read(receipt['path'])
    parent = prepared['required_checkpoint_attachment']
    dataset = prepared['required_input_dataset']
    ref, version = selection['ref'], selection['version']
    owner = owner_for(task, ref)
    require(prepared['schema'] == RESUME_PREPARATION and prepared['status'] == 'prepared_offline'
            and prepared['task'] == task and prepared['handoff'] == handoff
            and prepared['target_owner'] == parent['owner'] == owner == owner_for(task, parent['ref'])
            and REF.fullmatch(parent['ref']) and parent['ref'].split('/')[0] == ref.split('/')[0] == owner
            and parent['is_private'] is True and type(parent['version']) is int and parent['version'] > 0
            and (ref != parent['ref'] or version > parent['version'])
            and prepared['original_notebook'] == item['notebook'] and prepared['input_capsule'] == item['input_capsule']
            and dataset['is_private'] is True and dataset['version'] == 1 and REF.fullmatch(dataset['ref']),
            'Prepared resume does not match the exact task, owner, newer saved identity or private input')
    custody = []
    for role in ('exact_run', 'source_review', 'source_inventory'):
        source = prepared[role]
        require(bind(source['path']) == source, 'Prepared resume checkpoint custody changed')
        custody.append(read(source['path']))
    exact, review, inventory = custody
    require(exact['handoff'] == handoff and exact['task'] == review['task'] == task
            and exact['ref'] == review['kaggle_ref'] == inventory['ref'] == parent['ref']
            and exact['version'] == review['kaggle_version'] == inventory['version_number'] == parent['version']
            and exact['owner'] == inventory['account'] == owner and exact['dataset'] == dataset['ref']
            and exact['private_gpu'] is True and review['input_capsule'] == item['input_capsule']
            and review['inventory'] == prepared['source_inventory'] and review['whole_version_preserved'] is True
            and review['verified_disposition'] is None and review['final_release_complete'] is False
            and inventory['backup_complete'] is True and inventory['listing_stale'] is False
            and inventory['session_status'] in ('COMPLETE', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'),
            'Prepared resume lacks matching exact private checkpoint custody')
    slug = parent['ref'].split('/')[1]
    mount = prepared['resume_from']
    require(mount in (f'/kaggle/input/{slug}/wang_fit', f'/kaggle/input/notebooks/{parent["ref"]}/wang_fit'),
            'Prepared resume mount does not address the exact parent notebook')
    original = Path(item['notebook']['path']).read_bytes()
    notebook = Path(prepared['notebook']['path'])
    empty, replacement = (json.dumps(line)[1:-1].encode() for line in
                          ('RESUME_FROM = ""', f'RESUME_FROM = "{mount}"'))
    require(original.count(empty) == 1 and bind(notebook) == prepared['notebook']
            and notebook.read_bytes() == original.replace(empty, replacement, 1)
            and notebook_fingerprint(notebook.read_text(encoding='utf-8')) == prepared['notebook_fingerprint']
            and bind(path) == receipt,
            'Prepared resume source differs from the exact single-line notebook change')
    return dict(selection, resume_preparation=receipt, resume_fingerprint=prepared['notebook_fingerprint'],
                required_parent=parent, required_dataset=dataset['ref'])


def parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return stamp if stamp.tzinfo is not None else None
    except ValueError:
        return None


def expected_job(task, ref):
    owner = owner_for(task, ref)
    require(ref.split('/')[0] == owner, 'The notebook belongs to another isolated account')
    return dict(job=f'hosted-{task}', task=task, account=owner, profile=owner, kernel_slug=ref)


def exact_source(client, task, selection, fingerprint):
    ref, version = selection['ref'], selection['version']
    if version is None:
        response = get_existing(client, expected_job(task, ref))
    else:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        request = ApiGetKernelRequest()
        request.user_name, request.kernel_slug = ref.split('/')
        request.version_label = f'v{version}'
        response = client.kernels.kernels_api_client.get_kernel(request)
    if response is None:
        return None
    meta = response.metadata
    normalize_kernel_ref(meta.ref, ref)
    current = meta.current_version_number
    minimum = selection.get('min_version')
    if type(current) is int and minimum is not None and current < minimum:
        return BELOW_MIN_VERSION
    if (meta.is_private is not True or meta.enable_gpu is not True or meta.enable_tpu is True
            or meta.machine_shape != 'NvidiaTeslaT4'
            or notebook_fingerprint(response.blob.source) != fingerprint):
        return None
    if type(current) is not int or current < 1 or not matches_selection(ref, current, selection):
        return None
    if selection['session_link_id'] and version is None and current != 1:
        raise ValueError('A link to a session on a notebook with several saved versions needs an explicit version')
    datasets = list(meta.dataset_data_sources or ())
    parent = selection.get('required_parent')
    require(len(datasets) == 1 and (parent or not meta.kernel_data_sources)
            and not meta.competition_data_sources and not meta.model_data_sources,
            'The exact hosted notebook must attach only its registered private sources')
    ref_parts = re.fullmatch(r'([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)(?:/(?:versions/)?1)?', datasets[0])
    require(ref_parts is not None, 'Unexpected dataset version in the matching source')
    match = dict(ref=ref, version=current, dataset=ref_parts[1], source_fingerprint=fingerprint,
                 private_gpu=True, supplied_session_link_id=selection['session_link_id'])
    if parent:
        attached = list(meta.kernel_data_sources or ())
        require(match['dataset'] == selection['required_dataset'] and len(attached) == 1,
                'Prepared resume must attach only the same private input and the one exact parent notebook')
        checkpoint = re.fullmatch(fr'{re.escape(parent["ref"])}(?:/(?:versions/)?v?([1-9][0-9]*))?', attached[0])
        require(checkpoint is not None and (checkpoint[1] is None or int(checkpoint[1]) == parent['version']),
                'Prepared resume attached a different parent notebook or saved version')
        match.update(resume_preparation=selection['resume_preparation'], resume_lineage_verified=False,
                     parent_kernel_attachment=dict(ref=parent['ref'],
                                                   version=int(checkpoint[1]) if checkpoint[1] else None))
    return match


def verify_payload(client, candidate, item):
    from requests import get

    source = Path(item['input_capsule']['path'])
    file = dict(remote_name=source.name, bytes=source.stat().st_size, sha256=item['input_capsule']['sha256'])
    api, dataset, types = client.datasets.dataset_api_client, {'dataset': candidate['dataset']}, sdk_types()
    inventory = remote_inventory(api, dataset, [file], types)
    payload = download(api, dataset, file, types, get)
    require(remote_inventory(api, dataset, [file], types) == inventory,
            'Private input metadata changed during readback')
    return dict(inventory, payload=payload)


def find_saved(task, item, selected, handoff_time):
    fingerprint = (selected or {}).get('resume_fingerprint')
    if fingerprint is None:
        fingerprint = notebook_fingerprint(Path(item['notebook']['path']).read_text(encoding='utf-8'))
    owner = owner_for(task, selected['ref'] if selected else None)
    if selected is not None:
        candidates = [selected]
    else:
        listing = read_recent_runs(owner, owner)
        if listing['status'] != 'available':
            return None, 'recent_owned_notebooks_unavailable'
        candidates = [parse_ref(row['ref'], owner) for row in listing['runs']
                      if (at := parse_time(row['last_run_at'])) is not None and at >= handoff_time]
        if len(candidates) > 8:
            return None, 'several_recent_runs_require_exact_saved_link'
    if not candidates:
        return None, 'awaiting_saved_link'
    matches = []
    with account_client(dict(account=owner, profile=owner), timeout=(5, 12)) as client:
        for selection in candidates:
            match = exact_source(client, task, selection, fingerprint)
            if match is BELOW_MIN_VERSION:
                return None, 'awaiting_new_saved_version'
            if match is not None:
                matches.append(match)
        if len(matches) == 1:
            match, = matches
            match['input_readback'] = verify_payload(client, match, item)
            return match, 'exact_private_saved_source_verified'
    return None, ('several_matching_runs_require_exact_saved_link' if matches else 'exact_private_saved_source_not_found')


def read_log_signals(inventory, root, task, ref, version):
    entry = inventory.get('live_log_backup', {})
    path = Path(entry.get('manifest_path') or root).resolve()
    if not path.is_file() or not path.is_relative_to(root):
        return [], []
    result = read(path)
    if (result.get('schema') != 'vision_live_log_backup_v1' or result.get('source') != 'kaggle_exact_version_log_stream'
            or result.get('ref') != ref or result.get('version_number') != version
            or len(result['events']) != entry.get('events')):
        return [], []
    samples, scores = [], []
    for event in result['events']:
        stamp = next((stamp for key in ('timestamp', 'created_at', 'time')
                      if (stamp := parse_time(event.get(key))) is not None), None)
        for line in event['data'].splitlines():
            if line.startswith('GPU progress:'):
                devices = [dict(index=int(idx), name='Tesla T4', utilization_percent=int(util),
                                memory_used_bytes=int(memory) * 2**20)
                           for idx, util, memory in GPU.findall(line)]
                if (len(devices) == 2 and {d['index'] for d in devices} == {0, 1}
                        and all(d['utilization_percent'] <= 100 for d in devices)):
                    samples.append(dict(measured_at=stamp.isoformat() if stamp else None, devices=devices))
            if not line.startswith('{'):
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if not isinstance(value, dict) or value.get('task') != task:
                continue
            tier, cost, parameters, state = (value.get(k) for k in ('repeat_ids', 'J', 'parameters', 'status'))
            if (not isinstance(tier, list) or not tier or any(type(n) is not int for n in tier)
                    or tier not in ([0], list(range(3)), list(range(10))) or not isinstance(parameters, dict)
                    or not isinstance(state, str) or 'J' not in value or not parameters
                    or not all(re.fullmatch(r'[a-z][a-z0-9_]{0,48}', key) and type(number) in (int, float)
                               and math.isfinite(number) for key, number in parameters.items())):
                continue
            if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
                continue
            item = dict(repeat_ids=tier, J=cost, parameters=parameters, status=safe_message(state, 100))
            if item not in scores:
                scores.append(item)
    return samples[-10:], scores[-40:]


def observe_task(task, item, handoff, output, selected=None):
    owner = owner_for(task, selected['ref'] if selected else None)
    preparation = (selected or {}).get('resume_preparation')
    output.mkdir(exist_ok=True)
    pinned = output / 'exact_saved_run.json'
    if pinned.is_file():
        exact = read(pinned)
        require(exact['handoff'] == handoff and exact['task'] == task and exact['owner'] == owner,
                'Saved observation belongs to another notebook/task')
        require(matches_selection(exact['ref'], exact['version'], selected)
                and exact.get('resume_preparation') == preparation,
                'Saved observer already points at a different exact version or resume. Use a fresh watch folder.')
    else:
        stamp = datetime.fromtimestamp(Path(handoff['path']).stat().st_mtime, timezone.utc)
        match, status = find_saved(task, item, selected, stamp)
        if match is None:
            empty = dict(status=status, discovery_checked_at=now().isoformat())
            if status == 'awaiting_new_saved_version':
                empty.update(requested_ref=selected['ref'], requested_min_version=selected['min_version'])
            return empty
        exact = dict(match, handoff=handoff, task=task, owner=owner, checked_at=now().isoformat())
        write_json(pinned, exact)
    ref, version = exact['ref'], exact['version']
    observed = one(expected_job(task, ref), dict(ref=ref, version_number=version), output)
    require(observed['ref'] == ref and observed['version_number'] == version, 'Inventory identity differs')
    gpu, scores = read_log_signals(observed, output, task, ref, version)
    stamp = parse_time(gpu[-1]['measured_at']) if gpu else None
    status = 'READ_ERROR' if observed['status'] == 'read_error' else observed['session_status']
    resume_fields = ({key: exact[key] for key in ('resume_preparation', 'parent_kernel_attachment', 'resume_lineage_verified')}
                     if preparation else {})
    return dict(task=task, owner=owner, profile=owner, status=status, ref=ref, version=version,
                checked_at=observed['checked_at'], exact_saved_run=bind(pinned),
                gpu_samples=gpu, gpu_fresh=bool(status == 'RUNNING' and stamp and
                    0 <= (now() - stamp).total_seconds() <= 90), provisional_scores=scores,
                artifact_inventory={key: observed[key] for key in INVENTORY_KEYS if key in observed},
                observation_error=observed.get('error'), scientific_acceptance_verified=False,
                retry_not_before=(now() + timedelta(seconds=(observed.get('error') or {}).get('retry_after_seconds', 180))).isoformat()
                if (observed.get('error') or {}).get('http') == 429 else None, **resume_fields)


def complete(row):
    inv = row.get('artifact_inventory', {})
    return (row['status'] in TERMINAL and inv.get('backup_complete') is True
            or row['status'] == 'CANCEL_ACKNOWLEDGED' and inv.get('status') == 'no_outputs'
            and inv.get('listing_stale') is False)


def tick(handoff, items, output, selected):
    path = output / 'status.json'
    old = read(path) if path.is_file() else {}
    require(not old or old.get('schema') == SCHEMA and old['handoff'] == handoff,
            'Use a fresh watch folder for a different notebook handoff')
    status = dict(schema=SCHEMA, handoff=handoff, checked_at=now().isoformat(), tasks={})
    for task in OWNERS:
        selection = selected.get(task)
        owner = owner_for(task, selection['ref'] if selection else None)
        prior = old.get('tasks', {}).get(task, {})
        retry_at = parse_time(prior.get('retry_not_before'))
        discovery_checked = parse_time(prior.get('discovery_checked_at'))
        deferred = bool(prior.get('owner') == owner and retry_at and now() < retry_at)
        discovery_recent = bool(not prior.get('ref') and selection is None and discovery_checked
                                and 0 <= (now() - discovery_checked).total_seconds() < 120)
        finished = bool(prior and complete(prior))
        require(not finished or (prior['owner'] == owner and matches_selection(prior['ref'], prior['version'], selection)
                and prior.get('resume_preparation') == (selection or {}).get('resume_preparation')),
                'Saved observer already points at a different exact version or resume. Use a fresh watch folder.')
        if finished or deferred or discovery_recent:
            value = prior
        else:
            try:
                value = observe_task(task, items[task], handoff, output / task, selection)
            except Exception as error:
                detail = error_info(error)
                delay = detail.get('retry_after_seconds', 180) if detail['http'] == 429 else None
                value = dict(prior, status='observation_blocked', checked_at=now().isoformat(), gpu_fresh=False,
                             observation_error=detail, retry_not_before=(now() + timedelta(seconds=delay)).isoformat()
                             if delay is not None else None)
        row = dict(task=task, owner=owner, profile=owner, ref=None, version=None,
                   gpu_samples=[], gpu_fresh=False, provisional_scores=[], checked_at=status['checked_at'])
        status['tasks'][task] = row | value
    write_json(path, status)
    return status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handoff', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    for name in ('t11', 'w0'):
        p.add_argument('--' + name + '-ref', help='Exact saved Kaggle owner/notebook reference or HTTPS link')
        p.add_argument('--' + name + '-resume', type=Path, help='Exact local prepared resume receipt')
        versions = p.add_mutually_exclusive_group()
        versions.add_argument('--' + name + '-version', type=int)
        versions.add_argument('--' + name + '-min-version', type=int,
                              help='Wait for this saved ordinal or newer on the explicit notebook ref')
    p.add_argument('--w0-yshahir', action='store_true',
                   help='Observe the operator-started exact W0 notebook on its alternate account')
    p.add_argument('--watch', action='store_true')
    args = p.parse_args(argv)
    chosen = {'3class': parse_ref(args.t11_ref, OWNERS['3class'], args.t11_version, min_version=args.t11_min_version),
              '4class': w0_selection(args.w0_ref, args.w0_version, args.w0_min_version,
                                     use_yshahir=args.w0_yshahir)}
    handoff, items = validate_handoff(args.handoff)
    for task, path in (('3class', args.t11_resume), ('4class', args.w0_resume)):
        chosen[task] = resume_selection(task, items[task], handoff, chosen[task], path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with state_lock(Path(handoff['path']).parent / 'hosted_observer'), state_lock(output / 'status.json'):
        prior = None
        while True:
            snapshot = tick(handoff, items, output, chosen)
            rows = snapshot['tasks']
            visible = [(r['status'], r['ref'], r['version'], r.get('artifact_inventory'), r['gpu_samples'],
                        r['provisional_scores']) for r in rows.values()]
            if prior != visible:
                print(json.dumps(snapshot), flush=True)
            if not args.watch or all(complete(row) for row in rows.values()):
                return
            prior = visible
            time.sleep(45)


if __name__ == '__main__':
    main()
