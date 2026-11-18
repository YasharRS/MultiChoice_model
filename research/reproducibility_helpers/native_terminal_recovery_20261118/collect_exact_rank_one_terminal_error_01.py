"""Offline recovery for one attested rank-one job's post-measurement print failure.

This preserves the authoritative ERROR status, the original collector, and every
raw native/scoring check. It cannot submit, retry, download, or reset costs.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import importlib
import inspect
import json
from pathlib import Path
import sys

EXPECTED_REF = "amiralikoohpayeh/t11-rank-one-1e3d102d058d"
EXPECTED_REMOTE = dict(ref=EXPECTED_REF, version=1, owner="amiralikoohpayeh", job="t11-rank-one-1e3d102d058d")
EXPECTED_SOURCE_FP = "0ace7b3bb1a0323bdd5585cabcb62ebe04a1e7f43cfd0eb3f7a5dfdfa7f43fa1"
EXPECTED_DEPLOYMENT_SHA = "719dc5e0c35bee46fb32dbd7e7a9d3c56c0b7daf270f1fb489559a8907cfb436"
EXPECTED_NOTEBOOK_SHA = "63fdcbfec32bc86042f2360903c95e76cfa952efc03245d8485676307f3e6b6c"
EXPECTED_LOG_SHA = "f1a96199911608685a1ad0914d51a34158672f9d6671699084a30fad59ff872a"
EXPECTED_STAGE_SHA = "d145e8692925ab2347e8fa4ba31fde44a57106156bf0c77ec930ca395cb7dba5"
EXPECTED_MEASUREMENTS_SHA = "0f6cf0e6e8ac3e7befecdbfb1d81a121e2c57fb5b1450cc8f62e4a8e3a4948a4"
EXPECTED_COLLECTOR_SHA = "e8344fe63b55cea55d8ccfba938aa08f18299260a4c95b5fc530b5589fc12404"
EXPECTED_CORE_SHA = "f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c"
EXPECTED_AUDIT_SHA = "2a80f11558a87ae59e74517a69a91a6f9b795b7e716d55a9ff02452d46e624a5"
EXPECTED_HOSTED_ENTRY_SHA = "e8c826435247d803a971dfa2b4c703c4e7b13ada439c54d42aab931a24d75b87"
TERMINAL_BEFORE = 'inventory["session_status"] == "COMPLETE"'
TERMINAL_AFTER = 'inventory["session_status"] == "ERROR"'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())


def checked_file(path, expected):
    receipt = pin(path)
    require(receipt["sha256"] == expected, "Pinned recovery evidence/source changed: " + Path(path).name)
    return receipt


def exact_deployment(sealed):
    require(sealed["source_fingerprint"] == sealed["submission"]["source_fingerprint"] == EXPECTED_SOURCE_FP
            and sealed["job"]["kernel_slug"] == sealed["submission"]["ref"] == sealed["request"]["ref"] == EXPECTED_REF
            and sealed["status"] == "exact_private_v1"
            and sealed["job"]["expected_version_number"] == sealed["submission"]["version_number"] == 1
            and sealed["request"]["version_number"] == 1 and sealed["parents"] == [],
            "Recovery is restricted to the exact attested private v1 source")


def adapt_inventory_source(source):
    """Change the pinned approved function's terminal predicate, and nothing else."""
    require(source.count(TERMINAL_BEFORE) == 1 and TERMINAL_AFTER not in source,
            "Approved inventory terminal predicate boundary changed")
    adapted = source.replace(TERMINAL_BEFORE, TERMINAL_AFTER, 1)
    require(adapted.replace(TERMINAL_AFTER, TERMINAL_BEFORE, 1) == source,
            "Inventory adaptation changed a nonterminal check")
    return adapted


def stage_and_log_proof(stage, identity, measurements, technical, events, sealed, source):
    """Recognize this reporting failure; producer summaries remain provisional."""
    exact_deployment(sealed)
    expected_identity = dict(schema="shared_K3_connector_native_stage_identity_v1", task="3class",
        package_sha256=sealed["package_sha256"], request_sha256=sealed["request_content_sha256"], phase="all", full_images=540,
        input_identity_sha256=sealed["request"]["input_identity_sha256"], geometry_sha256=sealed["request"]["geometry_sha256"],
        protocol_sha256=sealed["request"]["protocol_sha256"])
    require(stage["schema"] == "shared_K3_connector_native_stage_v1" and stage["status"] == "native_stage_measured"
            and stage["identity"] == identity == expected_identity and stage["trials"] == ["reference", "candidate"]
            and stage["accepted"] is False and stage["raw_human_outcomes_uploaded"] is False
            and stage["measurements_sha256"] == EXPECTED_MEASUREMENTS_SHA,
            "The native producer did not finish the exact two-arm stage")
    require(technical == dict(status="technical_failure", detail="'recommended'"),
            "Terminal failure is not the exact post-measurement reporting KeyError")
    require(set(measurements) == {"reference", "candidate"}, "Both producer arms required")
    counts = {}
    for role, result in measurements.items():
        arm = result["readouts"]["25.0"]
        controls = arm["controls"]["0"]
        require(result["head_role"] == role and result["repeat_ids"] == [0]
                and result["image_ids"] == list(range(540)) and result["batch_count_per_repeat"] == 27
                and result["head_input_identity_sha256"] == sealed["request"]["input_identity_sha256"]
                and arm["phase"] == "all" and arm["repeat_ids"] == [0] and len(arm["rows"]) == 540
                and arm["native_controls_eligible"] is True and controls["eligible"] is True
                and controls["background_crossings"] <= 1 and controls["preferred"]["eligible"] is True,
                "Producer arm coverage/nominal controls are incomplete")
        counts[role] = dict(DATA_batches=27, producer_rows=540, nominal_controls=2)
    lines = source.splitlines()
    require(len(lines) >= 278 and '"recommended": report["recommended"]' in lines[277]
            and "report = hosted.run(" in lines[275], "Exact notebook reporting boundary changed")
    require(isinstance(events, list) and all(isinstance(event, dict) for event in events), "Published log format changed")
    progress = []
    for index, event in enumerate(events):
        data = event.get("data", "")
        if event.get("stream_name") == "stdout" and data.startswith("WANG_PROGRESS "):
            progress.append((index, json.loads(data.removeprefix("WANG_PROGRESS "))))
    complete = [(i, p) for i, p in progress if p.get("ref") == EXPECTED_REF and p.get("version_number") == 1
                and p.get("phase") == "native_stage_measured" and p.get("batches_done") == p.get("batches_total") == 54
                and p.get("fresh_data_batches_done") == 54 and p.get("cached_data_batches") == 0]
    errors = [(i, e.get("data", "")) for i, e in enumerate(events) if e.get("stream_name") == "stderr"]
    text = "".join(data for _, data in errors)
    traceback = [i for i, data in errors if "Traceback (most recent call last):" in data]
    require(len(complete) == 1 and traceback and complete[0][0] < min(traceback)
            and '--> 278' in text and '"recommended": report["recommended"]' in text
            and "KeyError: 'recommended'" in text,
            "Published log does not prove the reporting KeyError followed all 54 measured DATA batches")
    return dict(producer_stage="native_stage_measured", reported_DATA_batches=54,
                final_progress_before_traceback=True, failure="KeyError: 'recommended'", notebook_cell_line=278,
                producer_coverage=counts, raw_independent_audits_required=True)


def error_evidence(archive, sealed, inventory_path, archive_root):
    inventory = archive.value
    require(inventory["session_status"] == "ERROR", "Authoritative terminal ERROR must be retained")
    notebook = checked_file(sealed["notebook"]["path"], EXPECTED_NOTEBOOK_SHA)
    book = read(notebook["path"])
    cells = [cell["source"] for cell in book["cells"] if cell["cell_type"] == "code"]
    require(len(cells) == 1, "One attested notebook source cell required")
    source = "".join(cells[0])
    constants = {}
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            name = statement.targets[0].id
            if name in ("OVERLAY_SHA256", "PACKAGE_SHA256"):
                constants[name] = ast.literal_eval(statement.value)
    require(constants["OVERLAY_SHA256"]["tools/shared_rank_one_wang_hosted_entry.py"] == EXPECTED_HOSTED_ENTRY_SHA
            and constants["PACKAGE_SHA256"] == sealed["package_sha256"], "Pinned producer package changed")
    log_meta = inventory["log_backup"]
    log_path = Path(log_meta["local_path"]).resolve()
    require(log_path.is_relative_to(Path(archive_root).resolve()) and log_meta["source"] == "published_log"
            and log_meta["sha256"] == EXPECTED_LOG_SHA, "Require exact published terminal log inside this archive")
    log = checked_file(log_path, EXPECTED_LOG_SHA)
    names = ("wang_fit/stage_result.json", "wang_fit/source_identity.json",
             "wang_fit/native_stage_measurements.json", "wang_fit/technical_failure.json")
    require(all(name in archive.verified for name in names), "Completed stage/failure files are missing")
    stage_pin = checked_file(archive.verified[names[0]], EXPECTED_STAGE_SHA)
    measurements_pin = checked_file(archive.verified[names[2]], EXPECTED_MEASUREMENTS_SHA)
    summary = stage_and_log_proof(*(read(archive.verified[name]) for name in names), read(log_path), sealed, source)
    # Presence is checked here; the unmodified collector independently verifies
    # all proof hashes, raw activity, equations, replay, clocks, controls and rows.
    measurements = read(archive.verified[names[2]])
    for role, result in measurements.items():
        physical = result["physical_identity"]
        prefix = "wang_fit/native/trials/" + physical + "/repeat-00/"
        required = {prefix + f"batch-{index:04d}/verified.json" for index in range(27)}
        required.update(prefix + f"control-{index}/verified.json" for index in range(2))
        require(required <= set(archive.verified), "All 27 DATA and both nominal raw proof paths must be present: " + role)
    return dict(schema="exact_rank_one_post_measurement_ERROR_admission_v1", authoritative_terminal_status="ERROR",
                remote=EXPECTED_REMOTE, source_fingerprint=EXPECTED_SOURCE_FP, notebook=notebook, published_log=log,
                stage_result=stage_pin, measurements=measurements_pin, technical_failure=pin(archive.verified[names[3]]),
                inventory=pin(inventory_path), proof=summary, accepted=False, new_native_runs=0, new_submissions=0)


@contextmanager
def installed_error_admission(collector, deployment, admission):
    original_intake = collector.intake
    restorations = []

    def intake(base_repo, path):
        require(Path(path).resolve() == Path(deployment).resolve(), "Foreign deployment path")
        checked_file(path, EXPECTED_DEPLOYMENT_SHA)
        context = original_intake(base_repo, path)
        exact_deployment(context["sealed"])
        audit = context["audit"]
        checked_file(audit.__file__, EXPECTED_AUDIT_SHA)
        original = audit.complete_inventory
        namespace = dict(audit.__dict__)
        source = adapt_inventory_source(inspect.getsource(original))
        exec(compile(source, str(Path(__file__).resolve()) + ":terminal_predicate_only", "exec"), namespace)
        error_reader = namespace["complete_inventory"]

        def complete(inventory_path, archive_root, remote):
            require(remote == EXPECTED_REMOTE and not admission, "Foreign/repeated terminal recovery admission")
            archive, inventory_pin = error_reader(inventory_path, archive_root, remote)
            admission.update(error_evidence(archive, context["sealed"], inventory_path, archive_root))
            return archive, inventory_pin

        restorations.append((audit, original))
        audit.complete_inventory = complete
        return context

    collector.intake = intake
    try:
        yield
    finally:
        collector.intake = original_intake
        for audit, original in reversed(restorations):
            audit.complete_inventory = original


def collect(restart_repo, base_repo, deployment, inventory, output):
    restart_repo = Path(restart_repo).resolve()
    base_repo = Path(base_repo).resolve()
    sources = {
        "collector": checked_file(restart_repo / "tools/collect_shared_rank_one_wang.py", EXPECTED_COLLECTOR_SHA),
        "raw_core": checked_file(restart_repo / "tools/review_shared_rank_one_wang_native.py", EXPECTED_CORE_SHA),
        "approved_audit": checked_file(base_repo / "tools/review_wang_accuracy_dt_native.py", EXPECTED_AUDIT_SHA),
    }
    deployment_pin = checked_file(deployment, EXPECTED_DEPLOYMENT_SHA)
    exact_deployment(read(deployment))
    sys.path.insert(0, str(restart_repo))
    collector = importlib.import_module("tools.collect_shared_rank_one_wang")
    require(Path(collector.__file__).resolve() == Path(sources["collector"]["path"]), "Wrong original collector import")
    admission = {}
    with installed_error_admission(collector, deployment, admission):
        bank = collector.collect(base_repo, Path(deployment), Path(inventory), Path(output))
    require(admission and read(bank["path"])["accepted"] is False, "Unchanged collector did not emit its verified bank")
    # The bank is emitted only after every unchanged independent raw audit and
    # score reconstruction succeeds. Preserve it byte for byte and bind it here.
    admission.update(recorded_at=datetime.now(timezone.utc).isoformat(), adapter=pin(__file__), original_sources=sources,
        deployment=deployment_pin, independently_verified_bank=bank, all_original_collector_checks_completed=True,
        changed_precondition_only=dict(before=TERMINAL_BEFORE, after=TERMINAL_AFTER),
        scientific_source_changes=0, scoring_changes=0, native_cost_ledger_preserved=True,
        authoritative_job_wall_seconds=None, wall_seconds_status="pending_authoritative_remote_runtime")
    receipt = collector.save(Path(output) / "terminal_ERROR_recovery_admission.json", admission)
    return dict(verified_bank=bank, terminal_ERROR_recovery_admission=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("restart-repo", "base-repo", "deployment", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.restart_repo, args.base_repo, args.deployment, args.inventory, args.output)))


if __name__ == "__main__":
    main()
