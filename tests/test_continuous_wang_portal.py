from datetime import datetime, timezone
import json

from tools.continuous_wang_portal import local_fit_rows


def test_distinguishes_archive_pending_and_measured_current_runs(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    status = tmp_path / "work" / "continuous_wang_20261116_v50" / "controller" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({
        "schema": "continuous_wang_controller_v1",
        "tasks": {
            "3class": dict(measured_R1_count=14, pending_R1_count=3, best_measured_R1_J=1.0824,
                           jobs=[dict(kaggle="QUEUED")] * 3),
            "4class": dict(measured_R1_count=16, pending_R1_count=1, best_measured_R1_J=1.21,
                           latest_R1_J=1.23, jobs=[dict(status="R1_cost_received"), dict(kaggle="RUNNING")]),
        },
    }), encoding="utf-8")
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert t11["attempts_complete"] == 0 and "14 آرشیوی" in t11["stage"] and "3 در صف GPU" in t11["stage"]
    assert w0["attempts_complete"] == 1 and "15 آرشیوی" in w0["stage"] and "1.2300" in w0["stage"]
    assert t11["status"] == w0["status"] == "pending"
