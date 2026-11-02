"""Stage immutable runtime inputs outside published scientific outputs.

Only notebook IO changes. All native worker functions, equations, fixtures and
scientific output folders remain unchanged. A new collector must explicitly
verify the private input source and these receipts; they are not remote copies
of every source file. Existing collectors/published artifacts stay unchanged.
"""
from __future__ import annotations
import ast
import inspect


def publication_policy():
    return dict(schema='immutable_private_source_ephemeral_runtime_v1',
                code_root='/kaggle/temp/wang_code',
                receipt='runtime_source_receipt.json',
                source_preserved_as='SHA-bound private input base/patch and exact local source',
                published_scientific_outputs='all existing working outputs and their archive',
                changes_neuronal_source=False, deletes_scientific_outputs=False)


def runtime_source_receipt(code, manifest, job, phase):
    """Self-contained stdlib function also inserted into immutable notebooks."""
    from pathlib import Path, PurePosixPath
    import hashlib
    import json
    from datetime import datetime, timezone
    if job.get('source_publication_policy') != publication_policy():
        raise ValueError('Explicit immutable-input publication policy required')
    if phase not in ('extracted', 'worker_finished'):
        raise ValueError('Unknown source-integrity phase')
    root = Path(code).resolve()
    expected_root = Path(job['source_publication_policy']['code_root']) / job['bundle_sha256'][:16]
    if root != expected_root.resolve():
        raise ValueError('Runtime source root differs from declared temporary root')
    actual, errors, total = {}, [], 0
    for name, digest in manifest['files'].items():
        pure = PurePosixPath(name)
        if (not name or pure.is_absolute() or any(p in ('', '.', '..') for p in name.split('/'))
                or '\\' in name or ':' in name):
            raise ValueError('Unsafe declared source member')
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Runtime source member escaped source root')
        try:
            with path.open('rb') as stream:
                value = hashlib.file_digest(stream, 'sha256').hexdigest()
            total += path.stat().st_size
            actual[name] = value
            if value != digest:
                errors.append(name)
        except OSError:
            errors.append(name)
    manifest_path = root / 'source_manifest.json'
    with manifest_path.open('rb') as stream:
        manifest_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if manifest_sha != job['source_manifest_sha256']:
        errors.append('source_manifest.json')
    if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        errors.append('source_manifest_interpretation')
    return dict(schema='ephemeral_native_runtime_source_receipt_v1',
                measured_at=datetime.now(timezone.utc).isoformat(), phase=phase,
                ref=job['kernel_slug'], version=1, bundle_sha256=job['bundle_sha256'],
                source_manifest_sha256=manifest_sha, actual_member_sha256=actual,
                expected_member_count=len(manifest['files']), actual_member_count=len(actual),
                source_payload_bytes=total, code_root=root.as_posix(),
                source_publication_policy=publication_policy(),
                passed=not errors, errors=errors,
                private_input_not_republished=True, neuronal_source_changed=False)


def render(bootstrap, execute):
    """Change source location and add initial/final byte receipts only."""
    old = 'CODE = WORKING / "wang_code" / JOB["bundle_sha256"][:16]'
    if bootstrap.count(old) != 1:
        raise ValueError('Unknown source-bootstrap assignment')
    if 'OUTPUT = WORKING / "human_outputs"' not in bootstrap:
        raise ValueError('Scientific output root must remain published')
    bootstrap = bootstrap.replace(old, 'CODE = Path("/kaggle/temp/wang_code") / JOB["bundle_sha256"][:16]')
    manifest = '    source_manifest = json.loads(archive.read("source_manifest.json"))'
    if bootstrap.count(manifest) != 1:
        raise ValueError('Unknown immutable source manifest reader')
    bootstrap = bootstrap.replace(manifest, manifest + '''
    if len(archive.namelist()) != len(set(archive.namelist())) or set(archive.namelist()) != set(source_manifest['files']) | {'source_manifest.json'}:
        raise ValueError('Uninventoried or duplicate immutable source member')''')
    hook = 'job_manifest["source_manifest"] = source_manifest'
    if bootstrap.count(hook) != 1:
        raise ValueError('Unknown source-manifest publication hook')
    functions = inspect.getsource(publication_policy) + '\n' + inspect.getsource(runtime_source_receipt)
    initial = '''
def publish_runtime_source_receipt(phase):
    value = runtime_source_receipt(CODE, source_manifest, JOB, phase)
    receipt_path = WORKING / JOB['source_publication_policy']['receipt']
    temporary = receipt_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(receipt_path)
    job_manifest['source_publication_policy'] = JOB['source_publication_policy']
    job_manifest['source_integrity'] = dict(passed=value['passed'],phase=phase,
        receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest())
    return value
if not publish_runtime_source_receipt('extracted')['passed']:
    raise RuntimeError('Extracted immutable source differs from registered input')
'''
    bootstrap = bootstrap.replace(hook, hook + '\n' + functions + '\n' + initial)
    end = '    save_manifest()\n    destination = WORKING / "human_pilot_outputs.zip"'
    if execute.count(end) != 1:
        raise ValueError('Unknown existing scientific-output archive boundary')
    execute = execute.replace(end, '''    if not publish_runtime_source_receipt('worker_finished')['passed']:
        job_manifest['status'] = 'source_integrity_failed'
    save_manifest()
    destination = WORKING / "human_pilot_outputs.zip"''')
    archive = '        archive.write(MANIFEST, MANIFEST.name)'
    if execute.count(archive) != 1:
        raise ValueError('Unknown complete-output archive writer')
    execute = execute.replace(archive, archive + '''
        archive.write(WORKING / JOB['source_publication_policy']['receipt'], JOB['source_publication_policy']['receipt'])''')
    for text in (bootstrap, execute):
        ast.parse(text)
    return bootstrap, execute


def verify_receipt(receipt, job, manifest):
    """Collector guard; source inputs are not presented as downloaded outputs."""
    from pathlib import PurePosixPath
    expected = PurePosixPath(publication_policy()['code_root']) / job['bundle_sha256'][:16]
    if (receipt.get('schema') != 'ephemeral_native_runtime_source_receipt_v1'
            or receipt.get('phase') != 'worker_finished' or receipt.get('passed') is not True
            or receipt.get('errors') or receipt.get('ref') != job['kernel_slug']
            or receipt.get('version') != 1 or receipt.get('bundle_sha256') != job['bundle_sha256']
            or receipt.get('source_manifest_sha256') != job['source_manifest_sha256']
            or receipt.get('actual_member_sha256') != manifest['files']
            or receipt.get('actual_member_count') != len(manifest['files'])
            or receipt.get('expected_member_count') != len(manifest['files'])
            or receipt.get('source_publication_policy') != publication_policy()
            or receipt.get('code_root') != str(expected)
            or receipt.get('private_input_not_republished') is not True
            or receipt.get('neuronal_source_changed') is not False):
        raise ValueError('No complete exact-version temporary-source integrity proof')
    return dict(status='verified', source_files=len(manifest['files']),
                source_payload_bytes=receipt['source_payload_bytes'],
                source_is_private_input_not_remote_output=True,
                all_scientific_outputs_still_required=True)
