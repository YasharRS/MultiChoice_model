"""Standard-library-only bindings for the isolated Kagitch API interpreter."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
DESIGN=ROOT/'research/NMDA_CHARGE_IMAGE_DESIGN_20261103_v29.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))
