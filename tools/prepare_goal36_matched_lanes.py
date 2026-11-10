"""Freeze and prepare the first two Goal36 matched pilots locally."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import fingerprint
from tools.build_column_joint_jobs import BASE, WORK, build
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read
from tools.upload_private_wang_bundles import validate

PROOF = BASE / "matched_control_parity_20261110_01.json"
PROOF_SHA256 = "75c2406163e2406473eb5f4e30c8baa7906655f2225272320b8e8f46538f574e"
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261110_v36.json"
RESERVE = 512 * 2**20
SOURCE_FORECAST = 50 * 2**20
OUTPUT_FORECAST = 180 * 2**20


def checked(binding):
    if bind(binding["path"]) != binding:
        raise ValueError("Prospective pilot input binding differs")
    return binding["path"]


def request(task, lane, parameters, *, matched_joint_request=None):
    identity = dict(task=task, context="source_0", role=lane, parameters=parameters,
                    matched_joint_request=matched_joint_request)
    return dict(identity, evaluation_key=fingerprint(identity), trial_index=None, status="prospective_control",
                eligible_for_Ax_tell=False)


def register(stamp):
    if re.fullmatch(r"\d{8}t\d{6}z", stamp) is None:
        raise ValueError("Use a fresh UTC run stamp")
    proof_binding = bind(PROOF)
    if proof_binding["sha256"] != PROOF_SHA256:
        raise ValueError("Original archived control parity proof changed")
    proof = read(PROOF)
    if (proof["schema"] != "archived_matched_control_parity_v1"
            or proof["human_data_files_read"] or proof["held_human_outcomes_used"]
            or proof["new_native_paths"] or proof["new_fits"]):
        raise ValueError("Expected outcome-free archived native proof")
    prior_jobs = read(checked(proof["joint_jobs_manifest"]))["jobs"]
    roles = {item["role"]: item for item in proof["controls"]}
    for control in roles.values():
        for name in ("archived_job_manifest", "archived_bank", "archived_endpoint", "joint_capsule", "archived_capsule"):
            checked(control[name])
    ax_path = BASE / "optimizer/4class/state.json"
    ax_binding = bind(ax_path)
    ax = read(ax_path)
    if ax["task"] != "4class" or ax["context"] != "source_0" or any(
            row["status"] != "pending" for row in ax["records"]):
        raise ValueError("Expected the original reserved K4 Ax requests")
    pending = {row["trial_index"]: row for row in ax["records"]}
    k3_lane = "K3_connector_only_fixed_t11"
    k4_lane = "K4_input_only_fixed_visual_connector"
    k3 = [
        request("3class", k3_lane, dict(u0=.025, u1=.025, log2_gain=0., contrast=.25)),
        request("3class", k3_lane, dict(u0=.045, u1=.005, log2_gain=0., contrast=.25)),
    ]
    k4 = []
    for index in (3, 4):
        original = pending[index]
        p = original["parameters"]
        k4.append(request("4class", k4_lane,
                          dict(u0=0., u1=0., u2=0., log2_gain=p["log2_gain"], contrast=p["contrast"]),
                          matched_joint_request=dict(evaluation_key=original["evaluation_key"],
                                                     trial_index=index)))
    free = shutil.disk_usage(ROOT.anchor).free
    forecast = RESERVE + SOURCE_FORECAST + OUTPUT_FORECAST
    if free < forecast:
        raise OSError("Insufficient measured free space for matched sources, outputs and save reserve")
    tasks = {}
    for task, lane, requests, baseline in (
        ("3class", k3_lane, k3, "K3 neutral center"),
        ("4class", k4_lane, k4, "K4 unchanged visual reference"),
    ):
        retained = next(job for job in prior_jobs if job["tasks"] == [task])
        tasks[task] = dict(lane=lane, point_requests=requests, prior_native_plan=retained["native_plan"],
                           cached_reference=roles[baseline])
    tasks["4class"]["cached_boundary_control"] = roles["K4 fixed connector contrast boundary"]
    registration = dict(schema="goal36_prospective_matched_native_lanes_v1",
                        status="registered_before_outcomes_or_new_simulation",
                        date_utc=datetime.now(timezone.utc).isoformat(), goal=bind(GOAL),
                        stamp=stamp, context="source_0", native_repeat_indices=[0],
                        controls_proof=proof_binding, reserved_K4_Ax_state=ax_binding, tasks=tasks,
                        all_raw_human_data_local=True, held_outcomes_read=False,
                        actual_simulation_required=True, new_remote_submissions=0,
                        measured_free_bytes=free, forecast_new_source_bytes=SOURCE_FORECAST,
                        forecast_new_output_bytes=OUTPUT_FORECAST, save_reserve_bytes=RESERVE,
                        no_submit_until_verified_CUDA_smoke_and_scoring_path=True)
    registration_path = BASE / f"matched_lanes_{stamp}.json"
    if registration_path.exists():
        raise FileExistsError("Preserve the prior prospective matched design")
    write_json(registration_path, registration)
    return dict(registration, registration=bind(registration_path))


def prepare(stamp):
    matched = register(stamp)
    result = build(stamp, matched=matched)
    manifest = read(checked(result["jobs_manifest"]))
    validation = []
    for job in manifest["jobs"]:
        bundle, _ = validate(job)
        metadata, _, source_fingerprint = prepare_job(job)
        if not metadata["is_private"] or job["profile"] not in ("yasharrs", "personal"):
            raise ValueError("Matched pilots must use only the authorized private owners")
        validation.append(dict(task=job["tasks"][0], ref=job["kernel_slug"], bundle=bind(bundle),
                               bytes=bundle.stat().st_size, source_fingerprint=source_fingerprint,
                               new_native_paths=job["new_native_image_paths"],
                               connector_weights_changed=job["connector_weights_changed"]))
    receipt = dict(result, registration=matched["registration"], jobs=validation,
                   no_remote_uploads_or_submissions=True,
                   forecast_total_including_reserve=RESERVE + SOURCE_FORECAST + OUTPUT_FORECAST,
                   free_bytes_after_preparation=shutil.disk_usage(WORK.anchor).free)
    target = Path(result["state"]).parent / "matched_preflight_02.json"
    write_json(target, receipt)
    return dict(receipt, independent_launch_inputs=bind(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.stamp)))
