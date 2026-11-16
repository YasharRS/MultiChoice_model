from types import SimpleNamespace

import pytest

from tools import collect_goal47_regional_timing_native as collector


def test_fresh_checkpoint_backup_is_rehashed_before_collection(tmp_path, monkeypatch):
    checkpoint = tmp_path / "input_weights" / "4class" / "checkpoint.net"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"example frozen checkpoint")
    digest = collector.sha(checkpoint)
    task = "4class"
    monkeypatch.setitem(collector.contract.PROTECTED[task], "checkpoint", digest)
    expected = {task: digest}
    item = dict(role="frozen_input", generated=False, task=task, sha256=digest,
                backup_status="downloaded", local_path=str(checkpoint), size_bytes=checkpoint.stat().st_size)
    inventory = SimpleNamespace(value=dict(input_weights=dict(
        role="frozen_input", generated=False, backup_complete=True, checkpoint_sha256=expected, files=[item])))
    assert collector.frozen_checkpoint(inventory, {"expected_checkpoint_sha256": expected}, task, tmp_path)["sha256"] == digest

    checkpoint.write_bytes(b"example frozen checkp0int")
    with pytest.raises(ValueError, match="Preserved frozen SNN checkpoint differs"):
        collector.frozen_checkpoint(inventory, {"expected_checkpoint_sha256": expected}, task, tmp_path)
