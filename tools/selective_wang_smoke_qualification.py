"""Read and verify an exact V1 synthetic midpoint without queuing work."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from behavioral.research import selective_wang_intrinsic as intrinsic
from behavioral.research.selective_wang_native_jobs import (
    _collect_bank,
    _fingerprint,
    _matches_legacy_plan,
    _read_request,
    _verify_remote_result,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_prior_midpoint(legacy, source, task, indices, seeds):
    """Return a prior qualification proof only for the exact requested protocol inputs."""
    from compact_joint_fit_backups import document, verified_assets

    try:
        source = Path(source).resolve(strict=True)
        indices, seeds = list(indices), list(seeds)
        rates, circuit = intrinsic.qualification_schedule(task)
        _require(indices and len(set(indices)) == len(indices)
                 and all(type(index) is int and 0 <= index < len(rates) for index in indices)
                 and len(seeds) == 1 and type(seeds[0]) is int and 0 < seeds[0] < 2**32,
                 "Invalid midpoint image indices or native seed")
        intrinsic.validate_circuit(circuit)
        physical = rates[indices]
        physical_hash = legacy.rates_digest(physical)
        expected = dict(
            schema="joint_fit_request_v1", task=task, indices=indices, phase="reference", seeds=seeds,
            arms={"reference": dict(rates_path="rates.npz", rates_key="reference",
                                    params=circuit, array_sha256=physical_hash)},
            binding=dict(protocol="selective_wang_original_train_v1", use="synthetic_physical_qualification"),
        )
        key = _fingerprint(expected)[:28]
        folder = source / "jobs" / key
        request = _read_request(source, key)
        _require({name: value for name, value in request.items() if name != "rates_sha256"} == expected,
                 "The prior request does not match the exact synthetic midpoint")
        archive = folder / "rates.npz"
        _require(archive.resolve(strict=True) == archive
                 and legacy.common.digest(archive) == request["rates_sha256"], "Prior midpoint rate archive differs")
        with np.load(archive, allow_pickle=False) as inputs:
            _require(inputs.files == ["reference"] and inputs["reference"].dtype == np.float64
                     and np.array_equal(inputs["reference"], physical), "Prior midpoint physical input differs")

        result_path = folder / "result.json"
        result = legacy.common.read(result_path)
        _require(result.get("schema") == "joint_fit_result_v1" and result.get("status") == "complete"
                 and result.get("backend") == "brian2cuda_population_exact" and result.get("task") == task
                 and result.get("raw_counts_retained_at_exact_remote_version") is True,
                 "Prior midpoint has no exact completed native result")
        _verify_remote_result(source, key, result, request)
        assets = verified_assets(result_path, result)
        plans = [path for path in (folder / "gpu").glob("*/plan.json")
                 if legacy.common.digest(path) == result["plan_sha256"]]
        _require(len(plans) == 1, "Prior midpoint does not identify a unique native plan")
        plan_file, = plans
        attempt = plan_file.parent
        plan = legacy.common.read(plan_file)
        _require(_matches_legacy_plan(plan, request) and plan["cross_device_replay"] is True,
                 "Prior midpoint native physical contract differs")

        remote = result["remote"]
        version, ref = remote["version"], remote["ref"]
        server_path = attempt / "server.json"
        publication = legacy.common.read(server_path)
        deployment = legacy.common.read(attempt / "deployment.json")
        submitted = [row for row in publication["jobs"] if row["ref"] == ref and row["version"] == version]
        states = [row for row in deployment["jobs"].values()
                  if row.get("ref") == ref and row.get("version_number") == version]
        _require(publication.get("schema") == "official_private_GPU_exact_submission_review_v1"
                 and publication.get("status") == "verified" and len(submitted) == len(states) == 1
                 and type(version) is int and version == 1
                 and submitted[0].get("is_private") is True and submitted[0].get("enable_gpu") is True
                 and submitted[0].get("requested_machine") == "NvidiaTeslaT4"
                 and states[0].get("account") == result["account"] and states[0].get("status") == "COMPLETE",
                 "Prior midpoint exact private GPU publication did not verify")

        slots = dict(zip(indices, plan["slots"], strict=True))
        rows = _collect_bank(legacy, result, "reference", key, task, slots, seeds, None)
        controls = result["controls"]
        _require(len(result["endpoints"]) == len(rows) == len(indices) and len(controls) == 1
                 and controls[0]["arm"] == "reference" and controls[0]["repeat"] == 0,
                 "Prior midpoint has unexpected native endpoints or repeat identities")
        outcomes = controls[0]["outcomes"]
        control_ids = [(item["control"], item.get("preferred")) for item in plan["control_bank"]]
        _require([(item["control"], item.get("preferred")) for item in outcomes] == control_ids
                 and [item["slot"] for item in outcomes] == list(range(len(control_ids)))
                 and intrinsic.control_eligibility(result, "reference", int(task[0])),
                 "Prior midpoint did not pass the nominal synthetic controls")

        receipt = result["verified_counts_receipt"]
        certificate = Path(receipt["path"]).resolve(strict=True)
        proof = document(certificate)
        _require(certificate.parent == attempt and proof["independently_decoded_paths"] == len(rows)
                 and proof["independently_decoded_controls"] == len(outcomes),
                 "Prior midpoint independent count receipt differs")
        reports = [asset.path for asset in assets if asset.sha256 == proof["report_sha256"]]
        _require(len(reports) == 1, "Prior midpoint worker report is not uniquely verified")
        worker = document(reports[0])
        _require(worker["endpoints"] == result["endpoints"] and worker["controls"] == controls
                 and worker["batches"] == result["batched_counts"],
                 "Prior midpoint collected and verified worker readouts differ")
        return dict(
            schema="selective_wang_smoke_midpoint_reuse_v1", task=task, source=str(source), job=key,
            unit=[.5] * len(intrinsic.NAMES), indices=indices, seeds=seeds, remote=remote,
            request_sha256=legacy.common.digest(folder / "request.json"),
            result_sha256=legacy.common.digest(result_path), receipt_sha256=receipt["sha256"],
            plan_sha256=result["plan_sha256"], rates_sha256=request["rates_sha256"],
            physical_rate_sha256=physical_hash, publication_sha256=legacy.common.digest(server_path),
            report_sha256=proof["report_sha256"], image_endpoints=len(rows),
            control_endpoints=len(outcomes), nominal_controls=True,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"Could not verify the prior synthetic midpoint for {task}: {error}") from error
