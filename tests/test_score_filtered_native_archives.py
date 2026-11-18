"""Partial source R10 must not masquerade as an intact reusable R0 bank."""
from pathlib import Path

import pytest

from tools import score_filtered_native_archives as archive


@pytest.mark.parametrize("damage", ("missing", "duplicate"))
def test_checks_all_source_repeats_before_selecting_R0(monkeypatch, tmp_path, damage):
    def receipt(name):
        return dict(path=str(Path(name)), sha256=name)

    rows = [dict(index=i, repeat=r) for i in range(2) for r in range(10)]
    rows.pop()
    if damage == "duplicate":
        rows.append(dict(index=1, repeat=8))
    bank = dict(task="3class", status="independently_verified_native_bank", phase="all",
                native_controls_eligible=True, repeat_ids=list(range(10)), threshold_hz=25.,
                image_ids=[0, 1], geometry_sha256="geometry", protocol_sha256="protocol",
                inventory=receipt("inventory"), registration=receipt("registration"),
                paired_plan=receipt("plan"), endpoints=receipt("endpoints"),
                remote=dict(ref="owner/job", version=1))
    documents = {
        "prepared": dict(tasks={"3class": dict(target=receipt("target"), reference_lock=receipt("lock"))}),
        "target": dict(images=2, image_ids=[0, 1]),
        "lock": dict(native_bank=receipt("reference")),
        "bank.json": bank,
        "reference": dict(geometry_sha256="geometry", protocol_sha256="protocol",
                          registration=receipt("registration"), paired_plan=receipt("plan"),
                          endpoints=receipt("reference_endpoints")),
        "review.json": dict(schema="wang_accuracy_dt_native_review_v1", task="3class",
                            banks=[receipt("bank.json")], inventory=receipt("inventory")),
        "inventory": dict(status="backed_up", backup_complete=True, session_status="COMPLETE",
                          ref="owner/job", version_number=1),
        "registration": dict(tasks={"3class": dict(capsule=receipt("capsule"))}),
        "plan": dict(paired=True), "endpoints": rows,
        "reference_endpoints": [dict(index=i, repeat=0) for i in range(2)],
    }
    monkeypatch.setattr(archive, "pin", lambda name: receipt(str(name)))
    monkeypatch.setattr(archive, "checked", lambda item: documents[item["path"]])
    monkeypatch.setattr(archive, "score_native", lambda *args, **kwargs: pytest.fail("Partial source was scored"))
    with pytest.raises(ValueError, match="All actual source repeats"):
        archive.score_archived("prepared", [Path("bank.json")], tmp_path)
