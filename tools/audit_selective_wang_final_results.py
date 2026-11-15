"""Verify terminal native output against the frozen selective-Wang requests."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_selective_wang_protocol import PANEL_SCHEMA, SCHEMA, TASKS, digest, intrinsic, report as scoring, runtime
from behavioral.research.selective_wang_native_jobs import _collect_bank, _read_request, _verify_remote_result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_complete(legacy, run, key, request, result):
    """Recheck plan, publication, retained replay receipt and endpoint coverage."""
    from compact_joint_fit_backups import document, verified_assets

    directory = run / "jobs" / key
    result_file = directory / "result.json"
    require(result.get("schema") == "joint_fit_result_v1" and result.get("backend") == "brian2cuda_population_exact"
            and result.get("status") == "complete" and result.get("task") == request["task"]
            and result.get("raw_counts_retained_at_exact_remote_version") is True,
            f"No completed native replay identity for {key}")
    _verify_remote_result(run, key, result, request)
    assets = verified_assets(result_file, result)

    plans = [path for path in (directory / "gpu").glob("*/plan.json")
             if legacy.common.digest(path) == result["plan_sha256"]]
    require(len(plans) == 1, f"Expected one exact native attempt for {key}")
    attempt = plans[0].parent
    plan = legacy.common.read(plans[0])
    ref = result["remote"]["ref"]
    version = result["remote"]["version"]
    server = legacy.common.read(attempt / "server.json")
    deployment = legacy.common.read(attempt / "deployment.json")
    publication = [row for row in server["jobs"] if row["ref"] == ref and row["version"] == version]
    state = [row for row in deployment["jobs"].values() if row.get("ref") == ref
             and row.get("version_number") == version]
    require(len(publication) == len(state) == 1 and publication[0]["is_private"] is True
            and publication[0]["enable_gpu"] is True and state[0]["status"] == "COMPLETE",
            f"Remote version or private GPU publication did not verify for {key}")

    archive = directory / "rates.npz"
    require(archive.resolve(strict=True).parent == directory
            and legacy.common.digest(archive) == request["rates_sha256"], f"Rate archive changed for {key}")
    with np.load(archive, allow_pickle=False) as inputs:
        require(set(inputs.files) == set(request["arms"]), f"Rate archive arms differ for {key}")
        for name, arm in request["arms"].items():
            values = inputs[name]
            require(arm["rates_path"] == "rates.npz" and arm["rates_key"] == name
                    and values.shape == (len(request["indices"]), 30, int(request["task"][0]))
                    and values.dtype == np.float64 and np.isfinite(values).all()
                    and values.min() >= 0. and values.max() <= 10000.
                    and legacy.rates_digest(values) == arm["array_sha256"],
                    f"Physical rate array {name} differs for {key}")

    names = set(request["arms"])
    seeds = request["seeds"]
    slots = dict(zip(request["indices"], plan["slots"], strict=True))
    image_count = sum(len(_collect_bank(legacy, result, name, key, request["task"], slots, seeds, None))
                      for name in names)
    require(len(result["endpoints"]) == image_count, f"Unexpected endpoint outside requested arms for {key}")
    expected_controls = {(name, repeat) for name in names for repeat in range(len(seeds))} if plan["controls"] else set()
    controls = result["controls"]
    control_sequence = [(row["control"], row.get("preferred")) for row in plan["control_bank"]]
    require(len(controls) == len(expected_controls) and {(row["arm"], row["repeat"]) for row in controls}
            == expected_controls and all([(outcome["control"], outcome.get("preferred"))
                                          for outcome in row["outcomes"]] == control_sequence for row in controls),
            f"Control bank coverage differs from the frozen plan for {key}")
    control_count = sum(len(row["outcomes"]) for row in controls)
    receipt = Path(result["verified_counts_receipt"]["path"]).resolve(strict=True)
    proof = legacy.common.read(receipt)
    require(receipt.parent == attempt and proof["independently_decoded_paths"] == image_count
            and proof["independently_decoded_controls"] == control_count,
            f"Replay receipt coverage differs for {key}")
    source_reports = [asset.path for asset in assets if asset.sha256 == proof["report_sha256"]]
    require(bool(source_reports), f"Verified worker report is missing for {key}")
    source = document(source_reports[0])
    require(source["endpoints"] == result["endpoints"] and source["controls"] == controls
            and source["batches"] == result["batched_counts"], f"Published and collected readouts differ for {key}")
    eligible = {name: intrinsic.control_eligibility(result, name, int(request["task"][0])) for name in sorted(names)}
    return dict(job=key, task=request["task"], use=request["binding"]["use"], remote=result["remote"],
                request_sha256=legacy.common.digest(directory / "request.json"),
                result_sha256=legacy.common.digest(result_file), receipt_sha256=result["verified_counts_receipt"]["sha256"],
                image_endpoints=image_count, control_endpoints=control_count, arms=len(names),
                nominal_eligible_arms=sum(eligible.values()), nominal_controls=eligible)


def verify_score(score, limits, context):
    """Recalculate normalization, arithmetic mean, and absolute gate flags."""
    errors, normalized = score["errors"], score["normalized_errors"]
    require(set(errors) == set(normalized) == set(limits["margins"]) == set(scoring.OBJECTIVES),
            f"Five objective errors are required in {context}")
    for name, raw in errors.items():
        value = normalized[name]
        if raw is None:
            require(value is None, f"An unsupported endpoint received a normalized error in {context}")
        else:
            require(value is not None and np.isfinite(raw) and raw >= 0.
                    and np.isclose(value, raw / limits["margins"][name], rtol=0., atol=1e-12),
                    f"Human–human normalization differs for {name} in {context}")

    bounds = dict(choice_jsd=limits["margins"]["choice_jsd"], accuracy_mae=limits["margins"]["accuracy_mae"],
                  easy_accuracy_mae=limits["easy_accuracy_mae"], unresolved_fraction=limits["unresolved_fraction"],
                  **limits["focal"])
    choices = score["choice"]
    observed = dict(choice_jsd=errors["choice_jsd"], accuracy_mae=errors["accuracy_mae"],
                    easy_accuracy_mae=choices["easy_accuracy_mae"],
                    unresolved_fraction=choices["tie_fraction"] + choices["timeout_fraction"],
                    **{f"{entry['stimulus']}_to_{entry['response']}": entry["error"] for entry in score["focal"]})
    guards = score["guards"]
    require(set(guards) == set(bounds) == set(observed), f"Missing or extra guards in {context}")
    for name, guard in guards.items():
        value, bound = observed[name], bounds[name]
        require(guard["observed"] == value and guard["limit"] == bound
                and guard["delta"] == (None if value is None else value - bound)
                and guard["passed"] is (value is not None and value <= bound + scoring.TOLERANCE),
                f"Absolute guard {name} differs in {context}")
    guard_support = all(value is not None for value in observed.values())
    reports_complete = not any(score["reports"][name]["missing_cells"] for name in ("DT", "RT", "C"))
    complete = reports_complete and guard_support
    controls = score["native_controls_passed"]
    guards_passed = bool(controls and all(guard["passed"] for guard in guards.values()))
    objective = score["objective"]
    if complete:
        require(all(value is not None for value in normalized.values()) and objective is not None
                and np.isclose(objective, sum(normalized.values()) / len(normalized), rtol=0., atol=1e-12),
                f"The complete score is not the mean of its five normalized errors in {context}")
    else:
        require(objective is None, f"Incomplete image support received an objective in {context}")
    require(type(controls) is bool and score["complete"] is complete and score["guard_support"] is guard_support
            and score["guards_passed"] is guards_passed
            and score["round_one_sufficient"] is (guards_passed and complete and objective <= 1. + scoring.TOLERANCE),
            f"Behavioral gate flags do not follow the reported observations in {context}")


def verify_scored_banks(legacy, run, native, requests):
    verified = []
    for task in TASKS:
        folder = run / task
        paths = [path for path in sorted((folder / "banks").glob("*.json"))
                 if not path.name.endswith(".technical.json")]
        if not paths:
            continue
        limits = legacy.common.read(folder / "absolute_limits.json")
        protocol = legacy.common.read(folder / "protocol.json")
        for path in paths:
            bank = legacy.common.read(path)
            designs = {digest(spec): spec["id"] for spec in bank["specs"]}
            require(set(designs.values()) == set(bank["scores"])
                    and len(designs) == len(bank["specs"]) == len(bank["scores"]),
                    f"Score records do not cover the frozen designs of {path}")
            files = {key for key, request in requests.items()
                     if request["task"] == task and request["binding"].get("bank") == path.stem}
            require(files == set(bank["jobs"]) and len(files) == len(bank["jobs"]),
                    f"Missing or duplicate native requests in {path}")
            controls_by_seed = {key: {} for key in bank["scores"]}
            label = bank["label"]
            final = label.startswith("confirm-") or label == "final-comparison"
            seeds = protocol["full_seeds" if final else "smoke_seeds"]
            full = final or label.startswith("fit-")
            indices = (list(range(limits["calibration_images"])) if full
                       else sorted(protocol["observer_images"] + protocol["smoke_images"]))
            require(path.stem == digest((label, bank["specs"], seeds, full))[:24],
                    f"Scored bank is not bound to its designs and seeds in {path}")
            for key in bank["jobs"]:
                require(key in native and native[key]["task"] == task and native[key]["use"] == label,
                        f"Scored bank lacks verified matching native output for {key}")
                request = requests[key]
                repeat = request["binding"]["repeat"]
                require(0 <= repeat < len(seeds) and request["seeds"] == [seeds[repeat]]
                        and request["indices"] == indices, f"Incorrect image or seed scope for {key}")
                names = request["binding"]["designs"]
                require(set(names) <= set(designs), f"Native request {key} has a design outside the scored bank")
                for name, passed in native[key]["nominal_controls"].items():
                    spec = designs[names[int(name.removeprefix("arm"))]]
                    require(repeat not in controls_by_seed[spec], f"Duplicate native design for seed in {key}")
                    controls_by_seed[spec][repeat] = passed
            for key, score in bank["scores"].items():
                if score is not None:
                    controls = controls_by_seed[key]
                    require(set(controls) == set(range(len(seeds)))
                            and all(controls.values()) is score["native_controls_passed"],
                            f"Native control eligibility differs for {key} in {path}")
                    verify_score(score, limits, f"{path.name}/{key}")
            verified.append(dict(task=task, bank=path.stem, label=bank["label"], designs=len(designs),
                                 verified_native_requests=len(bank["jobs"])))
    return verified


def audit(legacy, run):
    complete, failed, pending = [], [], []
    requests = {}
    for path in sorted((run / "jobs").glob("*/request.json")):
        key = path.parent.name
        request = _read_request(run, key)
        binding = request.get("binding", {})
        require(binding.get("protocol") in (PANEL_SCHEMA, SCHEMA), f"Unexpected request scope for {key}")
        source = path.resolve().parents[2]
        if source != run:
            proof = legacy.common.read(run / request["task"] / "smoke_circuit.json")
            require(binding.get("use") == "synthetic_physical_qualification" and proof["job"] == key
                    and proof["request_sha256"] == legacy.common.digest(path),
                    f"Linked native result is not the qualified smoke circuit for {key}")
        requests[key] = request
        result_file = path.with_name("result.json")
        if not result_file.is_file():
            pending.append(key)
            continue
        result = legacy.common.read(result_file)
        if result.get("status") in ("technical_failure", "failed", "unavailable"):
            failed.append(dict(job=key, task=request["task"], status=result["status"]))
            continue
        complete.append(verify_complete(legacy, source, key, request, result))
    banks = verify_scored_banks(legacy, run, {entry["job"]: entry for entry in complete}, requests)
    return dict(scope="Native identity, coverage, and certified score arithmetic", verified_results=complete,
                terminal_failures=failed, without_terminal_result=pending, verified_scored_banks=banks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--data-project", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--write-report", action="store_true")
    args = cli.parse_args()
    legacy = runtime(args.workspace.resolve(strict=True), args.data_project.resolve(strict=True))
    run = args.run.resolve(strict=True)
    require((run / "jobs").is_dir(), "Supply the existing selective Wang experiment folder")
    report = audit(legacy, run)
    if args.write_report:
        legacy.write_json(run / "native_result_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
