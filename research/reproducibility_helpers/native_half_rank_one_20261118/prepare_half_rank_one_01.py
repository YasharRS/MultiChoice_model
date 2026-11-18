"""Prepare one immutable half-amplitude R1 packet locally; no API or submission."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import time

import half_rank_one_support_01 as half


def study_for_half(manifest_path, destination):
    manifest = half.read(manifest_path)
    half.validate_half_manifest(manifest)
    original_path = half.REPO / "research/SHARED_K3_CONNECTOR_NATIVE_STUDY_20261118.json"
    original = half.read(original_path)
    half.exact_pin(original_path, "74b939f6eebc84c787568544e64eaa241155a5536c14db9b8c1c5a6aa81bf5b6")
    study = deepcopy(original)
    study.update(recorded_at=datetime.now(timezone.utc).isoformat(),
        status="registered_single_half_amplitude_R1_for_concrete_package_review",
        reason="The independently audited full-amplitude R1 improved J but worsened JSD and added ties. Test overshoot with exactly one prespecified shrinkage of the same frozen a and b; no new fit, direction, normalization, physics or clock.",
        parent_full_amplitude_study=half.pin(original_path),
        half_amplitude_experiment=manifest["half_amplitude_experiment"],
        half_support_source=half.pin(half.__file__), half_builder_source=half.pin(__file__))
    identity = manifest["identity"]
    study["checked_input_export"].update(manifest_sha256=half.pin(manifest_path)["sha256"],
        input_identity_sha256=manifest["input_identity_sha256"], candidate_head_sha256=identity["candidate_head"],
        candidate_evidence_sha256=identity["candidate_evidence"],
        actual_scheduled_candidate_max_Hz=manifest["full_schedule_domain"]["maximum_scheduled_rate_Hz"])
    first = study["first_native_comparison"]
    first.update(expected_owner="arminarabi",
        evidence="Candidate DATA only: W_half = W0 + 0.5 a b^T before ReLU, fixed contrast and exactly one exp(u) scaling. Original frozen a,b are unchanged, b=[0,1,-1]. Original reference, anchors and nominal controls remain byte exact.",
        initial_measurement="One fresh reference/candidate R1 pair, all540 images, repeat0 seed/slot schedule. No cache or old ERROR parent; no further amplitude without new scientific decision.",
        selection="Report raw native choices and fixed-clock mean DT plus all five unchanged guards against both working and original-neutral references. This is an overshoot test, not head promotion; lower J cannot relax any guard.")
    return half.write_json_new(destination, study)


def prepare(input_output, study_path, deployment_root, private_input, active_deployments=()):
    from tools import prepare_shared_rank_one_wang as original
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    half.verify_sources()
    start, cpu = time.monotonic(), time.process_time()
    with numerical_slot(state_lock, half.REPO.parent / "work/native_intrinsic_observer_coordination"):
        manifest = half.export_half(input_output)
        study = study_for_half(half.checked(manifest), study_path)
        # Keep the existing builder's full checks and payload. Its only changed
        # call routes notebook display through the exact optional-field fix.
        source = inspect.getsource(original.prepare)
        before = "deploy.notebook(run_dir / \"fit.ipynb\", capsule, overlays, \"3class\", lock[\"geometry\"])"
        after = "half_notebook(deploy, run_dir / \"fit.ipynb\", capsule, overlays, \"3class\", lock[\"geometry\"])"
        half.require(source.count(before) == 1 and after not in source, "Existing builder notebook boundary changed")
        adapted = source.replace(before, after, 1)
        half.require(adapted.replace(after, before, 1) == source, "Builder changed outside notebook generation")
        namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()), half_notebook=half.half_notebook)
        exec(compile(adapted, str(Path(__file__).resolve()) + ":existing_builder_optional_display", "exec"), namespace)
        args = argparse.Namespace(prepared=half.OUT / "prepared.json", study=Path(study_path),
            input_manifest=half.checked(manifest), private_input=Path(private_input), base_repo=half.APPROVED,
            output=Path(deployment_root), active_deployment=[Path(path) for path in active_deployments])
        preparation = namespace["prepare"](args)
        deployment = half.read(half.checked(preparation["deployment"]))
        half.require(deployment["parents"] == [] and deployment["submission_admitted"] is False,
                     "Preparation must remain fresh, local and unsubmitted")
        receipt = dict(schema="fixed_half_amplitude_shared_K3_local_preparation_v1", status="prepared_local_no_API",
            recorded_at=datetime.now(timezone.utc).isoformat(), amplitude=.5, support_source=half.pin(half.__file__),
            builder_source=half.pin(__file__), original_sources=half.verify_sources(), study=study, input_manifest=manifest,
            deployment=preparation["deployment"], local_preparation=half.pin(Path(preparation["deployment"]["path"]).with_name("local_preparation.json")),
            full_amplitude_lineage=half.half_spec(), owner="arminarabi", fresh_DATA_batches=54, fresh_nominal_control_batches=4,
            execution_output_forecast_bytes=preparation["future_execution_output_forecast_bytes"],
            required_total_storage_bytes=preparation["required_total_storage_bytes"], storage=preparation["storage"],
            notebook_optional_summary_fix_only=True, frozen_worker_and_hosted_entry_unchanged=True,
            no_ERROR_parent_or_cache=True, private_original_capsule=half.pin(private_input),
            CPU_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - start, threads=1,
            new_fits=0, new_directions=0, API_calls=0, submissions=0, native_runs=0, accepted=False)
        return half.write_json_new(Path(input_output).parent / "half_preparation_receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-output", "study", "deployment-root", "private-input"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--active-deployment", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(prepare(args.input_output, args.study, args.deployment_root, args.private_input, args.active_deployment)))


if __name__ == "__main__":
    main()
