"""Publish only the two sealed v50 Wang inputs as private immutable datasets."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

from tools.kaggle_parallel_vision import account_client, error_info, http_code, now, state_lock, write_json
from tools.private_artifact_archive import download, remote_inventory, request, sdk_types
from tools.upload_private_wang_bundles import transfer_source
from tools.watch_continuous_wang_hosted import bind, read, require, validate_handoff


HANDOFF_SHA256 = '54affe250622f0f12a745a7a8e5f45ef53549fd057939792bb6b288aa3bb6416'
SCHEMA = 'continuous_wang_hosted_input_stage_v1'
ASSIGNMENTS = {
    '3class': ('yasharrs', 't11', 'ea1d9ea97b32b33866ea390dacff4f4c0f91a06eaf71982e968cae21e5836b7d'),
    '4class': ('hmohammadi03', 'W0', '4cb272f465253c6ecc6d3bb7f6c6d269cb7aa165aa72f16ab895daff664892f3'),
}


def verify_capsule(path, task, objective):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('hosted_manifest.json'))
        names = archive.namelist()
        require(manifest['task'] == task and manifest['raw_human_records_included'] is False
                and manifest['image_level_human_outcomes_included'] is False
                and manifest['aggregate_human_targets_included'] is True
                and len(names) == len(set(names)) and set(names) == {*manifest['files'], 'hosted_manifest.json'}
                and archive.testzip() is None, 'Expected the closed aggregate-only Wang payload')
        for name, digest in manifest['files'].items():
            member = PurePosixPath(name)
            require(not member.is_absolute() and '..' not in member.parts and chr(92) not in name
                    and sha256(archive.read(name)).hexdigest() == digest,
                    'The approved payload bytes or member path differ')
        for name in ('objective_summary.json', 'hosted_study.json'):
            report = json.loads(archive.read(name))
            require(report['task'] == task and report['registration_sha256'] == objective,
                    'Hosted task or fixed behavioral objective differs')
        require(report['schema'] == 'continuous_wang_hosted_study_v1', 'Expected the continuous hosted optimizer')


def books(handoff_path):
    handoff, items = validate_handoff(handoff_path)
    require(handoff['sha256'] == HANDOFF_SHA256, 'Only the approved exact v50 handoff may be staged')
    registration = read(handoff['path'])['objective']
    require(bind(registration['path']) == registration, 'Fixed local objective registration changed')
    plans = []
    for task, (owner, name, digest) in ASSIGNMENTS.items():
        payload = items[task]['input_capsule']
        path = Path(payload['path'])
        require(payload['sha256'] == digest and path.name == f'{name}_wang_fit_v50_input.bin',
                'Task-specific payload identity or required filename changed')
        verify_capsule(path, task, registration['sha256'])
        dataset = f'{owner}/{name.lower()}-wang-v50-{digest[:12]}'
        file = dict(remote_name=path.name, bytes=path.stat().st_size, sha256=digest)
        plans.append(dict(task=task, account=owner, profile=owner, dataset=dataset, file=file, handoff=handoff,
                          source=payload, private=True, expected_version=1))
    return plans


def verify_readback(api, plan, types):
    from requests import get

    file = plan['file']
    exact = remote_inventory(api, plan, [file], types)
    verified = download(api, plan, file, types, get)
    require(remote_inventory(api, plan, [file], types) == exact, 'The verified private v1 identity changed')
    return dict(remote=exact, readback=verified)


def absent_from_owner_list(api, plan, types):
    from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup

    listing = request(types, 'ApiListDatasetsRequest', group=DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY,
                      page_size=100)
    seen = set()
    while True:
        result = api.list_datasets(listing)
        if any(row.ref == plan['dataset'] for row in result.datasets):
            return False
        token = result.next_page_token
        if not token:
            return True
        require(token not in seen, 'Repeated authenticated owner-list page')
        seen.add(token)
        listing.page_token = token


def upload_file(client, path, file):
    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest

    spec = ApiStartBlobUploadRequest()
    spec.type = ApiBlobType.DATASET
    spec.name, spec.content_type = file['remote_name'], 'application/octet-stream'
    spec.content_length, spec.last_modified_epoch_seconds = file['bytes'], int(path.stat().st_mtime)
    blob = client.blobs.blob_api_client.start_blob_upload(spec)
    url = urlsplit(blob.create_url)
    require(url.scheme == 'https' and url.hostname and not url.username and not url.password,
            'An HTTPS upload endpoint is required')
    transfer_source(blob.create_url, path)
    return blob.token


def stage_one(plan, journal, *, monotonic=time.monotonic, sleep=time.sleep):
    path = Path(plan['source']['path'])
    types = sdk_types()
    with state_lock(journal):
        record = read(journal) if journal.is_file() else {}
        require(not record or (record['schema'] == SCHEMA and record['plan'] == plan),
                'The durable publication intent belongs to another payload or account')

        def stamp(status, **data):
            if status == 'verified_private_v1' and 'error' in record:
                record['previous_reconciliation_error'] = record.pop('error')
            record.update(schema=SCHEMA, plan=plan, status=status, checked_at=now(), notebook_submissions=0, **data)
            write_json(journal, record)
            return record

        try:
            with account_client(plan, timeout=(5, 15)) as connected:
                api = connected.datasets.dataset_api_client
                try:
                    verified = verify_readback(api, plan, types)
                except Exception as error:
                    if http_code(error) not in (403, 404):
                        raise
                else:
                    return stamp('verified_private_v1', **verified)
                require(not record.get('creation_requested'),
                        'Prior create was attempted and the immutable dataset is not visible yet. Reconcile only.')
                require(absent_from_owner_list(api, plan, types),
                        'The dataset appears in its own account but cannot be verified. Preserve that identity.')
                require(bind(path) == plan['source'], 'The approved payload changed before transfer')
                stamp('uploading_approved_private_input')
                token = upload_file(connected, path, plan['file'])
            owner, slug = plan['dataset'].split('/')
            item = types['ApiDatasetNewFile']()
            item.token = token
            command = request(types, 'ApiCreateDatasetRequest', owner_slug=owner, slug=slug,
                              title='Private Wang v50 input ' + plan['file']['sha256'][:12],
                              description='Sealed aggregate-only Wang task input. SHA256 ' + plan['file']['sha256'],
                              license_name='other', is_private=True, files=[item])
            stamp('private_create_attempted', creation_requested=True, attempted_at=now())
            with account_client(plan, timeout=(5, 15)) as connected:
                response = connected.datasets.dataset_api_client.create_dataset(command)
                require(not response.error, 'Kaggle did not confirm dataset creation')
            stamp('awaiting_private_publication')
            with account_client(plan, timeout=(5, 15)) as connected:
                api = connected.datasets.dataset_api_client
                deadline = monotonic() + 40
                while True:
                    try:
                        return stamp('verified_private_v1', **verify_readback(api, plan, types))
                    except Exception as error:
                        if http_code(error) not in (403, 404) or monotonic() >= deadline:
                            raise
                    sleep(3)
        except Exception as error:
            return stamp('requires_reconciliation', error=error_info(error))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', required=True, type=Path)
    parser.add_argument('--stage', action='store_true', help='Publish the two approved private data inputs only')
    args = parser.parse_args(argv)
    plans = books(args.handoff)
    if not args.stage:
        print(json.dumps(dict(status='verified_local_only', plans=plans, notebook_submissions=0)), flush=True)
        return 0
    output = Path(plans[0]['handoff']['path']).parent.parent / 'hosted_input_publication_01'
    output.mkdir(exist_ok=True)
    with state_lock(output / 'status.json'), ThreadPoolExecutor(max_workers=2) as pool:
        tasks = list(pool.map(lambda plan: stage_one(plan, output / (plan['task'] + '.json')), plans))
        verified = all(record['status'] == 'verified_private_v1' for record in tasks)
        report = dict(schema=SCHEMA, status='verified_private_v1' if verified else 'requires_reconciliation',
                      checked_at=now(), tasks=tasks, notebook_submissions=0)
        write_json(output / 'status.json', report)
        print(json.dumps(report), flush=True)
    return 0 if verified else 2


if __name__ == '__main__':
    raise SystemExit(main())
