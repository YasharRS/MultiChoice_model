"""Prepare private, immutable K3 native source archives; never submit jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.class_column_contract import SOURCE_CONTRACT
from bridge.class_column_capsule import PARENT_MANIFEST_SHA256
from tools.prepare_class_column_pilot import digest, encoded

OLD_RUN = 'goal33-coupling-native-20261105t060000z'
PARENT_FIXTURE = 'validation_evidence/shared_coupling/3class_parent.npz'
NEW_FIXTURE = 'validation_evidence/class_column/3class_t11_parent.npz'
FIXTURE_SHA256 = 'd9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914'
ACCOUNTS = ('yasharrs', 'yshahir', 'aahm18766')


def byte_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def safe(name: str) -> bool:
    return bool(name) and not name.startswith('/') and '\\' not in name and ':' not in name and all(
        part not in ('', '.', '..') for part in name.split('/'))


def assemble(parent_jobs: Path, prepared: Path, output: Path) -> dict:
    parent_jobs, prepared, output = map(Path.resolve, (parent_jobs, prepared, output))
    if output.exists():
        raise FileExistsError('Source assembly must have a fresh output directory')
    jobs = json.loads(parent_jobs.read_text('utf-8'))['jobs']
    parents = {j['account']: j for j in jobs if j['tasks'] == ['3class'] and j['account'] in ACCOUNTS}
    if set(parents) != set(ACCOUNTS):
        raise ValueError('Three account-owned K3 parent sources required')
    prep = json.loads((prepared / 'preparation.json').read_text('utf-8'))
    if prep['status'] != 'prepared_not_submitted' or prep['human_outcomes_read']:
        raise ValueError('Prepared input scope changed')
    capsule = prepared / 'class_column_evidence' / 'manifest.json'
    if digest(capsule) != prep['capsule_manifest']['sha256']:
        raise ValueError('Class-column identity changed')
    human_manifest = prepared / 'human_evidence' / 'manifest.json'
    if digest(human_manifest) != PARENT_MANIFEST_SHA256:
        raise ValueError('Human-TRAIN parent manifest changed')
    override = {name: (ROOT / name).read_bytes() for name in SOURCE_CONTRACT}
    override['class_column_evidence/manifest.json'] = capsule.read_bytes()
    fixture_paths = set()
    result = dict(schema='goal35_K3_class_column_private_source_assembly_v1',
        status='assembled_not_uploaded_or_submitted', parent_jobs=dict(path=str(parent_jobs), sha256=digest(parent_jobs)),
        capsule_manifest_sha256=digest(capsule), jobs={}, human_outcomes_included=False,
        raw_human_records_included=False, new_GPU_jobs=0)
    output.mkdir(parents=True)
    for account in ACCOUNTS:
        parent = parents[account]
        source = Path(parent['bundle_path'])
        if digest(source) != parent['bundle_sha256']:
            raise ValueError('Preserved source ZIP differs: ' + account)
        with zipfile.ZipFile(source) as old:
            prior = json.loads(old.read('source_manifest.json'))
            if (set(old.namelist()) != set(prior['files']) | {'source_manifest.json'}
                    or any(prior.get(n, False) for n in ('contains_human_data', 'human_outcomes_included',
                        'human_response_targets_included', 'raw_human_records_included'))):
                raise ValueError('Old private source inventory or scope differs')
            if byte_hash(old.read('human_evidence/manifest.json')) != PARENT_MANIFEST_SHA256:
                raise ValueError('Account source has different human-TRAIN parent')
            fixture = old.read(PARENT_FIXTURE)
            if byte_hash(fixture) != FIXTURE_SHA256:
                raise ValueError('Original actual native parent fixture changed')
            override[NEW_FIXTURE] = fixture
            fixture_paths.add(byte_hash(fixture))
            # The old private source remains complete on disk. Wheel archives are
            # unused by the pinned Brian install and were already absent here.
            members = {n: old.read(n) for n in prior['files']}
            for n, raw in members.items():
                if not safe(n) or byte_hash(raw) != prior['files'][n]:
                    raise ValueError('Unsafe or corrupt old source member')
            for folder in ('evidence_inputs', 'human_evidence'):
                for path in (prepared / folder).rglob('*'):
                    if path.is_file():
                        rel = path.relative_to(prepared).as_posix()
                        if rel not in members or byte_hash(members[rel]) != digest(path):
                            raise ValueError('Frozen evidence differs from original source: ' + rel)
            members.update(override)
            inventory = dict(schema='complete_class_column_source_v35',
                files={n: byte_hash(raw) for n, raw in sorted(members.items())},
                parent_source_zip_sha256=parent['bundle_sha256'],
                contains_vision_weights=False,
                contains_human_data=False, human_outcomes_included=False,
                human_response_targets_included=False, raw_human_records_included=False,
                human_TRAIN_supervised_connector=True, SNN_training=False)
            target = output / (account + '-class-column-source.zip')
            with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as new:
                for n, raw in sorted(members.items()):
                    new.writestr(n, raw)
                new.writestr('source_manifest.json', encoded(inventory))
            with zipfile.ZipFile(target) as check:
                if (set(check.namelist()) != set(inventory['files']) | {'source_manifest.json'}
                        or any(byte_hash(check.read(n)) != d for n, d in inventory['files'].items())
                        or json.loads(check.read('source_manifest.json')) != inventory):
                    raise ValueError('New source archive failed byte verification')
            result['jobs'][account] = dict(path=str(target), sha256=digest(target), bytes=target.stat().st_size,
                source_member_count=len(members), fixture_sha256=FIXTURE_SHA256)
    if fixture_paths != {FIXTURE_SHA256}:
        raise ValueError('Account source fixtures are not identical')
    (output / 'assembly.json').write_bytes(encoded(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent-jobs', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = assemble(args.parent_jobs, args.prepared, args.output)
    print(json.dumps(dict(status=value['status'], jobs=value['jobs']), sort_keys=True))
