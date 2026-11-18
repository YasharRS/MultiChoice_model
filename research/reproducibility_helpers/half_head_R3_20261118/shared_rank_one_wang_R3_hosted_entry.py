"""Run the reference and one shared-connector candidate on the native circuit."""
from pathlib import Path
import time

from behavioral.pilot.common import read, sha, write
from tools.adaptive_filtered_wang_hosted_entry import emit_progress
from tools.filtered_wang_native import require
from tools.shared_rank_one_wang_native import configure_role
from tools.staged_wang_native_runner import StagedNativeRunner


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code), Path(output)
    request_path = code / "shared_K3_connector_request.json"
    request = read(request_path)
    request_sha256 = sha(request_path)
    progress = read(code / "adaptive_execution_binding.json")
    require(progress == dict(schema="shared_K3_connector_progress_binding_v1",
        ref=request["ref"], version_number=1, task="3class", cached_data_batches=0,
        total_data_batches=162, native_request_sha256=request_sha256),
        "Progress and exact R3 request differ")
    require(not (code / "import_native_cache.json").exists(), "This head comparison is fresh only")
    identity = dict(schema="shared_K3_connector_native_stage_identity_v1", task="3class",
        package_sha256=package_sha256, request_sha256=request_sha256, phase="all", full_images=540,
        input_identity_sha256=request["input_identity_sha256"], geometry_sha256=request["geometry_sha256"],
        protocol_sha256=request["protocol_sha256"])
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "source_identity.json"
    if identity_path.exists():
        require(read(identity_path) == identity, "Output belongs to a different head comparison")
    else:
        write(identity_path, identity)
    write(output / "progress.json", dict(phase="fresh_technical_gates", identity=identity))
    emit_progress(code, output / "native")
    actual = {}
    with StagedNativeRunner(code, output / "native", deadline) as native:
        require(native.head_inputs.request == request, "Runner did not bind the exact head comparison")
        seed = native.plan["repeats"][0]["seed"]
        native._pair(seed)
        approval = native.work / str(seed) / "replay/approved.json"
        write(output / "fresh_technical_gate_receipt.json", dict(
            schema="shared_K3_connector_fresh_technical_gate_v1", request_sha256=request_sha256,
            ref=request["ref"], version_number=1, seed=seed,
            original_anchor_approval=approval.relative_to(output).as_posix(),
            original_anchor_approval_sha256=sha(approval)))
        for role in ("reference", "candidate"):
            require(time.monotonic() < deadline - 60, "Native comparison needs continuation")
            configure_role(native, role)
            write(output / "progress.json", dict(phase="native_measurement", identity=identity,
                trial=role, repeat_ids=[0, 1, 2]))
            emit_progress(code, output / "native")
            result = native.run_stage(request["input_identity"]["intrinsic_parameters"], [0, 1, 2], "all", [25.0])
            require(result["head_role"] == role and result["head_input_identity_sha256"] == request["input_identity_sha256"]
                and result["readouts"]["25.0"]["native_controls_eligible"],
                "Exact head role or nominal native controls failed")
            actual[role] = result
            write(output / "native_stage_measurements.json", actual)
            emit_progress(code, output / "native")
    stage = dict(schema="shared_K3_connector_native_stage_v1", status="native_stage_measured",
        identity=identity, measurements_sha256=sha(output / "native_stage_measurements.json"),
        trials=["reference", "candidate"], raw_human_outcomes_uploaded=False, accepted=False)
    write(output / "stage_result.json", stage)
    write(output / "progress.json", dict(stage, phase="native_stage_measured"))
    emit_progress(code, output / "native")
    return stage
