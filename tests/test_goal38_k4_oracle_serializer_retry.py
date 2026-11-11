from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import pytest

from tools import build_goal38_k4_image_oracle as parent
from tools.build_goal38_k4_oracle_serializer_retry import MANIFEST, replace_worker


def make_archive(member_change=None, privacy=False):
    original_worker = b"def child():\n    return 'old'\n"
    data = {name: name.encode() for name in parent.MEMBERS}
    data[parent.MODULE] = original_worker
    data["tools/frozen_worker_dependency.py"] = b"# untouched dependency"
    manifest = dict(schema=parent.SOURCE_SCHEMA, task=parent.TASK, derived_coarse_behavior_conditioned_rates=True,
                    files={k: sha256(v).hexdigest() for k, v in data.items()},
                    **dict.fromkeys(parent.SOURCE_FLAGS, False))
    manifest["contains_human_data"] = privacy
    if member_change:
        data.update(member_change)
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, content in data.items():
            parent.put(archive, name, content)
        parent.put(archive, MANIFEST, json.dumps(manifest).encode())
    return stream.getvalue(), sha256(original_worker).hexdigest()


def test_only_worker_and_manifest_change():
    prior, old_worker = make_archive()
    corrected_worker = b"def child():\n    return 'corrected'\n"
    repair_hashes = {"proof_sha256": "a" * 64}

    new, manifest_sha, inputs = replace_worker(prior, corrected_worker, old_worker, repair_hashes)

    with ZipFile(BytesIO(prior)) as original, ZipFile(BytesIO(new)) as derivative:
        assert set(original.namelist()) == set(derivative.namelist())
        assert all(original.read(name) == derivative.read(name)
                   for name in original.namelist() if name not in (MANIFEST, parent.MODULE))
        assert derivative.read(parent.MODULE) == corrected_worker
        assert inputs == {name: original.read(name) for name in parent.MEMBERS}
        raw = derivative.read(MANIFEST)
        assert sha256(raw).hexdigest() == manifest_sha
        manifest = json.loads(raw)
        assert manifest["serializer_repair_sha256"] == repair_hashes["proof_sha256"]
        assert manifest["files"][parent.MODULE] == sha256(corrected_worker).hexdigest()


@pytest.mark.parametrize("change", ["hash", "privacy", "worker"])
def test_reject_unsealed_sources(change):
    prior, old_worker = make_archive(
        {"oracle_input/schedules.npz": b"modified"} if change == "hash" else None,
        privacy=change == "privacy",
    )
    if change == "worker":
        old_worker = "0" * 64
    with pytest.raises(ValueError):
        replace_worker(prior, b"def child():\n    return 'corrected'\n", old_worker,
                       {"proof_sha256": "a" * 64})
