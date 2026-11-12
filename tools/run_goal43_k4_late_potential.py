"""Submit and preserve the registered exact W0 two-bin Conv3 extraction."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from shutil import disk_usage
from time import monotonic, sleep

from tools import kaggle_parallel_vision as api
from tools.backup_vision_outputs import one as backup
from tools.finalize_input_reliability import TERMINAL, inventories_ready
from tools.kaggle_account_quota import query
from tools.protected_kinetic_api import bind, read
from tools.run_goal41_k3_focal_repeat import publish_manifest
from tools.run_goal42_k3_lower_layer_extraction import official_proof
from tools.run_goal43_k4_potential_feasibility import checked, require


ROOT = Path(__file__).resolve().parents[1]
RUN = "goal43-k4-late-cue-20261112t081359z"
WORK = ROOT.parent / "work/kaggle_parallel_vision" / RUN
PREP_SHA = "89cca9d40f0090c14f39f82356c4be56405563ae5a9a42bf898cc760ff2888e9"
COLD_SHA = "015f6aaef7bc203478627c316b037b749b6baacc7b392fc4c76834169f12d82c"
SCORING_SHA = "f4b73b1c552164ba279754506fde6f8b2be9fcfa9e541ff2418d6e654efb3cd3"


def context():
    prep_ref = bind(WORK / "cold_source_preflight.json")
    review_ref = bind(WORK / "offline_independent_review_01.json")
    scoring_ref = bind(ROOT.parent / "work/pooled_human_fit_20261112_v43/k4_exact_W0_late_cue_scoring_registration_01.json")
    require((prep_ref["sha256"], review_ref["sha256"], scoring_ref["sha256"]) == (PREP_SHA, COLD_SHA, SCORING_SHA),
            "Frozen extraction or scoring registration differs")
    prep, review = read(checked(prep_ref)), read(checked(review_ref))
    require(review["status"] == "exact_two_bin_scope_and_early_replay_bindings_verified"
            and review["preparation"] == prep_ref and review["jobs"] == prep["jobs"]
            and review["independently_rehashed_JPEGs"] == review["frozen_early_replay_digests"] == 560
            and review["expected_exact_canaries"] == 5,
            "Independent preparation did not verify the exact scope")
    jobs = checked(prep["jobs"])
    manifest = read(jobs)
    job, = manifest["jobs"]
    metadata, _, fingerprint = api.prepare_job(job)
    require(prep["run_id"] == manifest["run_id"] == job["run_id"] == RUN
            and fingerprint == prep["source_fingerprint"] and job["account"] == "yasharrshahir"
            and job["profile"] == "personal" and job["expected_version_number"] == 1
            and metadata == read(checked(prep["metadata"])) and metadata["is_private"] is True
            and metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and manifest["raw_human_upload"] is job["human_data_uploaded"] is job["snn_training"] is False,
            "Exact private source package changed")
    fixture_lock = read(checked(prep["full_fixture_references"]["registration"]))
    weights = checked(fixture_lock["cases"]["4class"]["checkpoint"]).parent
    return prep, jobs, job, fingerprint, weights


def execute(action):
    prep, jobs, job, fingerprint, weights = context()
    path = WORK / "deployment.json"
    controller = WORK / "late_potential_controller.json"
    run_start = monotonic()

    def stamp(phase, **fields):
        record = dict(phase=phase, pid=os.getpid(), run_id=RUN, ref=job["kernel_slug"],
                      updated_at=api.now(), **fields)
        api.write_json(controller, record)
        print(json.dumps(record), flush=True)

    with api.state_lock(controller), api.state_lock(path):
        state = read(path)
        saved = state["jobs"][job["job"]]
        if action == "submit-monitor":
            require(bind(path) == prep["deployment"] and not controller.exists()
                    and not (WORK / "submission_intents").exists(), "Prior dispatch requires reconciliation")
            require(disk_usage(WORK).free >= prep["published_output_forecast_bytes"] + prep["save_reserve_bytes"],
                    "Insufficient room to preserve published files")
            saved["preflight"] = api.preflight_one(job, saved, path)
            require(saved["preflight"]["ok"] and saved["preflight"]["gpu_hours_remaining"] >= job["wall_seconds"] / 3600.
                    and all(value["is_private"] for value in saved["preflight"]["datasets"].values()),
                    "Pinned private inputs or actual account GPU quota unavailable")
            saved["quota_at_dispatch"] = query(job["account"], job["profile"])
            portal = publish_manifest(jobs, WORK)
            api.write_json(path, state)
            stamp("submitting_exact_once", portal_manifest=portal)
            saved.update(api.submit_one(job, saved, path))
            api.write_json(path, state)
        require(saved["ref"] == job["kernel_slug"] and saved["version_number"] == 1
                and saved["source_fingerprint"] == fingerprint, "Only the submitted exact v1 can be monitored")
        previous = None
        while monotonic() - run_start < 3600:
            try:
                source, docker = official_proof(jobs, job, path, fingerprint)
                saved.update(api.status_one(job, saved, path))
                state["updated_at"] = api.now()
                api.write_json(path, state)
                inv = backup(job, saved, WORK, input_weights_root=weights)
                status = dict(version=1, status=saved["status"], available=inv.get("available_files", 0),
                              downloaded=inv.get("downloaded_files", 0), official=source, docker=docker)
                if status != previous:
                    stamp("monitoring", **status)
                    previous = status
                if saved["status"] in TERMINAL and inventories_ready([job], WORK):
                    terminal = WORK / "terminal_deployment_01.json"
                    with terminal.open("xb") as stream:
                        stream.write(path.read_bytes())
                    before = saved["quota_at_dispatch"]
                    try:
                        after = query(job["account"], job["profile"])
                        quota = dict(before=before, after=after,
                                     observed_account_used_hours_difference=after["used_hours"] - before["used_hours"],
                                     attribution="Account-wide observation, not exact job billing.")
                    except Exception as error:
                        quota = dict(before=before, error=api.error_info(error))
                    quota_path = WORK / "terminal_account_quota_observation_01.json"
                    api.write_json(quota_path, quota)
                    stamp("preserved_terminal", terminal=bind(terminal), quota=bind(quota_path), **status)
                    return int(saved["status"] != "COMPLETE")
            except Exception as error:
                stamp("observation_recheck", error=api.error_info(error))
            sleep(25)
        stamp("observation_window_elapsed", version=1, status=saved["status"])
        return 2


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    action = parser.parse_args().action
    if action == "check":
        _, jobs, job, fingerprint, _ = context()
        print(json.dumps(dict(status="ready_offline", manifest=bind(jobs), ref=job["kernel_slug"],
                              source_fingerprint=fingerprint)))
    else:
        raise SystemExit(execute(action))
