"""Relocate frozen input receipts without trusting the drive or the basename."""
import os
from pathlib import Path
W = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('MADM_ROOT', W.parents[1])).expanduser().resolve()
P = Path(os.environ.get('MADM_PAPER', ROOT.parent / 'Multi Alternative Decision-Making' / 'paper')).expanduser().resolve()
OUT = Path(os.environ.get('MADM_OUT', ROOT / 'output' / 'extensions_replay')).expanduser().resolve()
BASE_SHA256 = 'ba6900e0bb6198f42e3017be816c834b7e62f12fea2dfa38d0f03efe280a1df2'

def font_path(name):
    folder = os.environ.get('MADM_FONT_DIR')
    if not folder and 'WINDIR' in os.environ:
        folder = Path(os.environ['WINDIR']) / 'Fonts'
    if not folder or not (Path(folder) / name).is_file():
        raise FileNotFoundError(f'Set MADM_FONT_DIR to a directory containing {name}')
    return str(Path(folder) / name)

def frozen_sources(records):
    result = {}
    for key, info in records.items():
        parts = key.replace(chr(92), '/').split('/')
        if '..' in parts:
            raise ValueError(f'Unsafe receipt: {key}')
        if parts[-3:-1] == ['Windows', 'Fonts']:
            path = Path(font_path(parts[-1]))
        else:
            for marker, root in [('Multi alternative decision making project', ROOT),
                                 ('project', ROOT), ('paper', P)]:
                if marker in parts:
                    path = root.joinpath(*parts[parts.index(marker)+1:])
                    break
            else:
                raise ValueError(f'Unmapped receipt: {key}')
        path = path.resolve()
        digest = info['sha256']
        if result.setdefault(path, digest) != digest:
            raise ValueError(f'Conflicting hashes for {path}')
    return result
