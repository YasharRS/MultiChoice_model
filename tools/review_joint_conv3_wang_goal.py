"""Summarize the joint-fit watch and nominate exact five-endpoint R3 replays."""

from argparse import ArgumentParser
import math
from pathlib import Path

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import read
from tools.run_joint_conv3_wang_wave import RECORD, SCHEMA, TERMINAL, bound


METRICS = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
SCORE = "joint_conv3_wang_behavioral_score_v1"
BANK = "joint_conv3_wang_native_bank_v1"
TOL = 1e-12


def measured_score(row, execution, prep, state, review):
    score_ref = review["score"]
    score = read(bound(score_ref))
    bank_ref = score["bank"]
    bank = read(bound(bank_ref))
    if (score["schema"] != SCORE or bank["schema"] != BANK or bank["preparation"] != row["preparation"]
            or score["bank"] != review["bank"] or score["panel"] != bank["panel"] or score["panel"] != prep["panel"]
            or score["task"] != bank["task"] or score["task"] != row["task"]
            or score["phase"] != bank["phase"] or score["phase"] != prep["phase"]
            or state["status"] not in TERMINAL or bank["terminal_status"] != state["status"]
            or score.get("held_outcomes_read") is not False):
        raise ValueError("Inconsistent measured joint-fit experiment identity")
    data = dict(execution=str(execution), preparation=row["preparation"], score=score_ref, bank=bank_ref,
                task=score["task"], phase=score["phase"], account=row["account"], notebook=state["ref"],
                version=state["version_number"],
                status=score["status"], new_image_paths=bank["native_data_paths"], variant=bank["variant"],
                delivery=bank["stimulus_delivery"], direct_fraction=bank["direct_fraction"],
                direct_gain=bank["direct_gain"], connector=prep["rate_package"],
                nominal_controls=bank.get("nominal_controls"),
                selected_screen=prep.get("selected_screen_preparation"), all_five_improved=False)
    if "arm_measurements" in score:
        data["errors"] = {name: {key: score["arm_measurements"][name]["metrics"][key] for key in METRICS}
                          for name in ("reference", "candidate")}
        data["noise_only"] = {key: score["noise_only_metrics"][key] for key in METRICS}
        data["guards"] = score["guards"]
        data["differences_candidate_minus_reference"] = {
            key: None if any(data["errors"][name][key] is None for name in ("reference", "candidate"))
            else data["errors"]["candidate"][key] - data["errors"]["reference"][key] for key in METRICS
        }
    if score["status"] == "measured_joint_objectives":
        gains = score["normalized_gain"]
        if set(gains) != set(METRICS) or not all(math.isfinite(value) for value in gains.values()):
            raise ValueError("Five finite measured gains are required")
        minimum = min(gains.values())
        if (not math.isclose(minimum, score["min_normalized_gain"], rel_tol=0., abs_tol=TOL)
                or (minimum > TOL) != score["guards"]["all_five_improved"]):
            raise ValueError("Five-endpoint pass does not reconcile with the measured gains")
        data.update(all_five_improved=minimum > TOL, min_normalized_gain=minimum,
                    passes_guards=score["passes_all_five_with_guards"],
                    paired_uncertainty=score.get("paired_uncertainty"))
    return data


def review(paths):
    waiting, results, technical, seen, retries = [], [], [], set(), {}
    for path in paths:
        execution = read(path)
        if execution["schema"] != SCHEMA:
            raise ValueError("Joint fit execution record required")
        if execution["status"] == "superseded_before_submission":
            continue
        for wave in execution["waves"]:
            for row in wave["jobs"]:
                key = row["preparation"]["sha256"]
                if key in seen:
                    raise ValueError("The same prepared run was registered twice")
                seen.add(key)
                prep = read(bound(row["preparation"]))
                predecessor = row.get("predecessor")
                if predecessor and predecessor["job"] == row["job"]:
                    prior = read(bound(predecessor["preparation"]))
                    scientific_inputs = ("task", "phase", "panel", "variant", "direct_fraction", "direct_gain",
                                         "rate_package", "binned_delivery", "selected_screen_preparation")
                    if (all(prep.get(field) == prior.get(field) for field in scientific_inputs)
                            and all(prep.get(field, {}).get("sha256") == prior.get(field, {}).get("sha256")
                                    for field in ("portable_rates", "portable_events"))):
                        retries[predecessor["preparation"]["sha256"]] = row["preparation"]
                state = read(row["state"])["jobs"][row["job"]]
                path_to_controller = Path(row["controller"])
                progress = read(path_to_controller) if path_to_controller.is_file() else {}
                stage = progress.get("stage", "prepared")
                if stage == "scored":
                    results.append(measured_score(row, path, prep, state, progress))
                else:
                    item = dict(job=row["job"], account=row["account"], stage=stage, phase=prep["phase"],
                                remote=state["status"], notebook=state["ref"], controller=str(path_to_controller),
                                preparation=row["preparation"])
                    if stage in ("remote_failed_preserved", "requires_review"):
                        technical.append(dict(item, error=progress.get("error") or state.get("failure_message"),
                                              terminal=progress.get("terminal")))
                    else:
                        waiting.append(item)
    measured = {row["preparation"]["sha256"]: row["notebook"] for row in results}
    for item in technical:
        previous = item["preparation"]["sha256"]
        chain = {previous}
        while replacement := retries.get(previous):
            previous = replacement["sha256"]
            if previous in chain:
                raise ValueError("A retry cycle is invalid")
            chain.add(previous)
            if replacement["sha256"] in measured:
                item.update(recovered_by=replacement, recovered_notebook=measured[replacement["sha256"]])
                break
    return results, waiting, technical


def compare_binned_delivery(screens):
    events = [row for row in screens if row["delivery"] == "binned_Conv3_weighted_AMPA" and "errors" in row]
    rates = [row for row in screens if row["delivery"] == "rate_matched_per_target_Poisson" and "errors" in row]
    keys = ("task", "variant", "direct_fraction", "direct_gain", "connector")
    paired = []
    for event in events:
        for rate in rates:
            if any(event[key] != rate[key] for key in keys):
                continue
            event_bank = read(bound(event["bank"]))
            rate_bank = read(bound(rate["bank"]))
            if event_bank["reference_endpoint"]["sha256"] != rate_bank["reference_endpoint"]["sha256"]:
                raise ValueError("The delivery comparison needs the same exact reference paths")
            differences = {}
            for key in METRICS:
                event_error = event["errors"]["candidate"][key]
                rate_error = rate["errors"]["candidate"][key]
                differences[key] = None if event_error is None or rate_error is None else event_error - rate_error
            paired.append(dict(task=event["task"], variant=event["variant"], error_events_minus_routed_rate=differences,
                               events=event["score"], routed_rate=rate["score"]))
    return paired


def compare_k4_interventions(screens):
    arms = {
        ("w0", .2, "rate_matched_per_target_Poisson"): "connector_only",
        ("kinetics", 0., "weighted_Conv3_rate_Poisson"): "circuit_only",
        ("kinetics", .2, "rate_matched_per_target_Poisson"): "joint",
    }
    selected = {}
    for row in screens:
        key = (row["variant"], row["direct_fraction"], row["delivery"])
        if row["task"] == "4class" and key in arms:
            selected[arms[key]] = row
    if selected.keys() != set(arms.values()) or any("errors" not in row for row in selected.values()):
        return None
    references = {read(bound(row["bank"]))["reference_endpoint"]["sha256"] for row in selected.values()}
    if len(references) != 1:
        raise ValueError("K4 intervention arms need the same paired reference")
    differences = {arm: row["differences_candidate_minus_reference"] for arm, row in selected.items()}
    interaction = {field: differences["joint"][field] - differences["connector_only"][field]
                   - differences["circuit_only"][field] for field in METRICS
                   if all(values[field] is not None for values in differences.values())}
    return dict(differences=differences, interaction=interaction)


def run(paths, output):
    results, waiting, attempts = review(paths)
    technical = [item for item in attempts if "recovered_by" not in item]
    recovered = [item for item in attempts if "recovered_by" in item]
    screen_results = [r for r in results if r["phase"] == "screen"]
    screens = [r for r in screen_results if r["all_five_improved"]]
    confirmations = [r for r in results if r["phase"] == "confirm"]
    completed_confirmations = {r["selected_screen"]["sha256"] for r in confirmations}
    missing_confirmations = [r["preparation"] for r in screens
                             if r["preparation"]["sha256"] not in completed_confirmations]
    payload = dict(schema="joint_conv3_wang_goal_review_v1", updated_at=now(),
                   status=("running" if waiting else "requires_review" if technical else
                           "confirmation_due" if missing_confirmations else "reviewed"),
                   screen_results=screen_results, binned_delivery_comparisons=compare_binned_delivery(screen_results),
                   k4_intervention_comparison=compare_k4_interventions(screen_results),
                   improved_all_five_screen=screens, confirmation_results=confirmations,
                   outstanding_confirmations=missing_confirmations,
                   waiting=waiting, technical=technical, recovered_technical_attempts=recovered,
                   criterion="Decreases all five observed endpoint errors on the matched screen; re-test the same mechanism on the independent panel with three real repeats.")
    with state_lock(output):
        write_json(output, payload)
    return payload


def prepare_confirmations(review_path, requests):
    """Build explicitly assigned, screened R3 packages with no remote actions."""
    from datetime import datetime, timedelta, timezone
    from tools.build_joint_conv3_wang_native import build

    review_doc = read(review_path)
    if review_doc["schema"] != "joint_conv3_wang_goal_review_v1":
        raise ValueError("A live joint experiment review is required")
    qualified = {row["preparation"]["sha256"]: row for row in review_doc["improved_all_five_screen"]}
    preparations = []
    started = datetime.now(timezone.utc)
    for i, (digest, account) in enumerate(requests):
        candidate = qualified[digest]
        screen = read(bound(candidate["preparation"]))
        stamp = (started + timedelta(seconds=i)).strftime("%Y%m%dt%H%M%S")
        preparations.append(build(bound(screen["panel"]), bound(screen["rate_package"]), screen["task"], account,
                                  stamp + "z", None, phase="confirm", selected_preparation=bound(candidate["preparation"]),
                                  qualification=bound(candidate["score"])))
    return preparations


def screen_identity(reference):
    prep = read(bound(reference))
    manifest = read(bound(prep["jobs_manifest"]))
    job, = manifest["jobs"]
    if prep["phase"] != "screen":
        raise ValueError("Only screen attempts can be compared for equivalent queuing")
    return (prep["task"], prep["panel"]["sha256"], prep["variant"], prep["direct_fraction"], prep["direct_gain"],
            prep["rate_package"]["sha256"], prep["portable_rates"]["sha256"],
            prep.get("portable_events", {}).get("sha256"), job["native_plan"]["plan_sha256"],
            job["source_manifest_sha256"])


def follow_wave(executions, confirmation, output, first_equivalent=False):
    """Wait for the selected screens and confirm each five-endpoint improvement."""
    import subprocess
    import sys
    import time

    from tools.run_joint_conv3_wang_wave import NUMERICAL, ROOT

    references = [row["preparation"] for execution in executions
                  for wave in read(execution)["waves"] for row in wave["jobs"]]
    expected = {ref["sha256"] for ref in references}
    chosen = None
    if first_equivalent and len({screen_identity(ref) for ref in references}) != 1:
        raise ValueError("Alternative GPU queues must have identical plans, rates and source members")

    def paths():
        if not first_equivalent:
            return sorted(RECORD.parent.glob("execution*.json"))
        screened = [Path(chosen["execution"])] if chosen else executions
        return [*screened, confirmation] if confirmation.is_file() else screened

    while True:
        report = run(paths(), output)
        screened = {row["preparation"]["sha256"] for row in report["screen_results"]}
        if first_equivalent:
            verified = [row for row in report["screen_results"]
                        if row["status"] in {"measured_joint_objectives", "measured_incomplete_continuous_conditions"}]
            if verified:
                chosen = min(verified, key=lambda row: read(bound(row["score"]))["recorded_at"])
                expected = {chosen["preparation"]["sha256"]}
                report = run(paths(), output)
                break
            failed = {row["preparation"]["sha256"] for row in report["technical"]}
            if expected <= failed | screened:
                raise RuntimeError("No equivalent screen completed with verified measurements")
            time.sleep(30)
            continue
        if expected <= screened:
            break
        if any(row["preparation"]["sha256"] in expected for row in report["technical"]):
            raise RuntimeError("Review the exact screen controller logs")
        time.sleep(30)

    due = [row["sha256"] for row in report["outstanding_confirmations"] if row["sha256"] in expected]
    if not due:
        return
    if confirmation.exists():
        rows = [row["preparation"] for wave in read(confirmation)["waves"] for row in wave["jobs"]]
    else:
        accounts = (chosen["account"],) if chosen else ("ibrainbytes", "barekati77", "aahm18766")[:len(due)]
        requests = zip(due, accounts, strict=True)
        args = [arg for digest, account in requests for arg in ("--prepare-confirmation", digest, account)]
        import json
        rows = json.loads(subprocess.check_output(
            [str(NUMERICAL), "-B", "-X", "utf8", "-m", __spec__.name, "--output", str(output), *args], cwd=ROOT))
    from concurrent.futures import ThreadPoolExecutor

    def launch():
        return subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "tools.run_joint_conv3_wang_wave",
                               "--record", str(confirmation), *(row["path"] for row in rows)], cwd=ROOT)

    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(launch)
        while not work.done():
            run(paths(), output)
            time.sleep(30)
        result = work.result()
    report = run(paths(), output)
    if result.returncode or any(row["sha256"] in expected for row in report["outstanding_confirmations"]):
        raise RuntimeError("R3 requires review")


def main():
    import json

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("executions", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=RECORD.with_name("goal_review.json"))
    parser.add_argument("--prepare-confirmation", nargs=2, action="append", metavar=("PREPARATION_SHA", "ACCOUNT"))
    parser.add_argument("--follow", "--follow-ablation", dest="follow", type=Path, nargs="+")
    parser.add_argument("--first-equivalent", action="store_true")
    parser.add_argument("--confirmation-record", type=Path,
                        default=RECORD.with_name("execution_confirm_k4_ablation.json"))
    args = parser.parse_args()
    if args.follow:
        confirmation = args.confirmation_record.resolve()
        if confirmation.parent != RECORD.parent or not confirmation.name.startswith("execution") or confirmation.suffix != ".json":
            parser.error("The confirmation record must be an execution JSON in the joint-fit work directory")
        follow_wave([path.resolve(strict=True) for path in args.follow], confirmation, args.output.resolve(),
                    args.first_equivalent)
        return
    if args.prepare_confirmation:
        print(json.dumps(prepare_confirmations(args.output, args.prepare_confirmation)))
        return
    paths = args.executions or sorted(RECORD.parent.glob("execution*.json"))
    print(json.dumps(run(paths, args.output), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
