"""Share storage of hash-bound immutable source/evidence copies, keep all paths."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid


def io(path):
    text = str(path)
    return Path('\\\\?\\'+text) if os.name == 'nt' and not text.startswith('\\\\?\\') else Path(text)


def sha(path):
    with io(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(workspace, receipt, target_free, apply=False):
    workspace, receipt = Path(workspace).resolve(), Path(receipt).resolve()
    if not receipt.is_relative_to(workspace) or receipt.exists():
        raise ValueError('New in-workspace receipt required')
    groups = defaultdict(set); bound = {}
    found = subprocess.run(['rg', '--files', str(workspace/'work'), '-g', 'source_manifest.json'], capture_output=True, text=True, check=True)
    for name in found.stdout.splitlines():
        manifest = Path(name).resolve()
        if not manifest.is_relative_to(workspace/'work'):
            continue
        try:
            data = json.loads(io(manifest).read_text(encoding='utf-8-sig'))
            for relative, digest in data.get('files', {}).items():
                if not isinstance(digest, str) or len(digest) != 64:
                    continue
                path = (manifest.parent/relative).resolve()
                if not path.is_relative_to(manifest.parent) or path.suffix not in ('.npz', '.npy', '.net', '.pt'):
                    continue
                if io(path).is_file() and io(path).stat().st_size >= 1024**2:
                    groups[digest, io(path).stat().st_size].add(path); bound[path] = manifest
        except (OSError, ValueError, TypeError):
            continue
    before = shutil.disk_usage(workspace).free; records = []
    for (digest, size), paths in sorted(groups.items(), key=lambda x: x[0][1]*(len(x[1])-1), reverse=True):
        if len(paths) < 2:
            continue
        ordered = sorted(paths, key=lambda p: (-io(p).stat().st_nlink, str(p)))
        canonical = ordered[0]
        if sha(canonical) != digest:
            continue
        for path in ordered[1:]:
            if os.path.samefile(io(path), io(canonical)):
                continue
            if sha(path) != digest:
                continue
            row = dict(path=str(path), canonical=str(canonical), bytes=size, sha256=digest,
                source_manifest=str(bound[path]), manifest_sha256=sha(bound[path]), status='proposed')
            if apply:
                temp = path.with_name('.preserved-source-link-'+uuid.uuid4().hex)
                try:
                    os.link(io(canonical), io(temp))
                    if sha(temp) != digest:
                        raise ValueError('Intermediate immutable bytes changed')
                    os.replace(io(temp), io(path))
                    if not os.path.samefile(io(path), io(canonical)) or sha(path) != digest:
                        raise ValueError('Final immutable hash/link differs')
                    row['status'] = 'linked_and_verified'
                finally:
                    if io(temp).exists():
                        io(temp).unlink()
            records.append(row)
            if apply and shutil.disk_usage(workspace).free >= target_free:
                break
        if apply and shutil.disk_usage(workspace).free >= target_free:
            break
    result = dict(schema='immutable_source_capsule_storage_v1', mode='applied' if apply else 'preview',
        free_bytes_before=before, free_bytes_after=shutil.disk_usage(workspace).free, records=records,
        logical_paths_removed=0, unique_bytes_removed=0, source_code_sha256=sha(__file__),
        scope='Only immutable npz/npy/net/pt source members bound by existing source_manifest hashes. Every path and content hash is retained; new edits must use new files.')
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True); parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--target-free', type=int, default=1800*1024**2); parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(); r = run(args.workspace, args.receipt, args.target_free, args.apply)
    print(json.dumps({k: r[k] for k in ('mode', 'free_bytes_before', 'free_bytes_after', 'logical_paths_removed', 'unique_bytes_removed')}))
