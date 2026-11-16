"""Collect paired Wang repeat waves and score the complete R3 or R10 tier."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess

from tools import collect_final_wang_repeats as repeats
from tools import prepare_final_wang_R3_confirmation as r3
from tools import prepare_final_wang_R10_confirmation as r10
from tools import run_final_wang_candidates as launcher
from tools import score_final_wang_additive_dt as scorer
from tools.control_final_wang_feedback import review_R3
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read


SCHEMA = "final_wang_repeat_confirmation_report_v1"
PRESERVED = {"native_artifacts_preserved", "technical_failure_preserved"}
checked, require = launcher.checked, launcher.require


def selected_identity(indices, plans):
    schemas = {plan["schema"] for plan in plans}
    if schemas == {r3.SCHEMA}:
        require(len(plans) == 1 and plans[0]["paired_repeats"] == [1, 2],
                "R3 requires one complete paired preparation index")
        info = plans[0]["candidate"]
        actual = r3.live_selection(checked(info["feedback"]), info["score"]["sha256"])
        require(actual == info, "R3 index does not match its verified live promotion")
        return 3, info, info["feedback"], None

    require(schemas == {r10.WAVE_SCHEMA} and all(p["identity"] == plans[0]["identity"] for p in plans),
            "R10 waves must share one immutable candidate lock")
    lock_ref = plans[0]["identity"]
    lock_path = checked(lock_ref)
    lock = read(lock_path)
    require(lock["schema"] == r10.LOCK_SCHEMA and lock["status"] == "locked"
            and lock["identity_kind"] == "paired_R3_candidate"
            and lock["existing_candidate_repeat_ids"] == [0, 1, 2]
            and lock["remaining_repeat_ids"] == list(r10.REMAINING),
            "A locked, eligible R3 candidate is required for R10")
    objective_args = scorer.open_lock(checked(lock["objective"]))
    _, objective, _, pooled = objective_args
    require(objective["pooled_registration"] == lock["pooled_registration"],
            "R10 lock and objective corpus differ")
    bound_reference = lock["reference_R10"]["certificate"]
    evidence, rows = r10.reference_evidence(lock["task"], pooled,
                                           checked(bound_reference) if bound_reference else None)
    require(evidence == lock["reference_R10"], "The paired reference differs from the one locked for R10")
    actual = r10.confirm_candidate(checked(lock["selection"]), objective_args, lock["task"], rows)
    require(all(lock[k] == value for k, value in actual.items()), "The R10 lock differs from its paired R3 evidence")
    for path, plan in zip(indices, plans, strict=True):
        require(path.parent.parent == lock_path.parent, "R10 waves must be prepared beside the same lock")
        reservation = read(path.with_name("reservation.json"))
        immutable = ("schema", "identity", "task", "repeat_ids", "shards", "unreserved_repeat_ids")
        require(reservation["status"] == "reserved_for_preparation"
                and all(reservation[k] == plan[k] for k in immutable), "R10 wave differs from its reservation")
    return 10, lock, lock_ref, bound_reference


def prepared_shards(indices):
    indices = [Path(path).resolve(strict=True) for path in indices]
    require(indices and len(set(indices)) == len(indices), "Supply distinct immutable preparation indices")
    plans = [read(path) for path in indices]
    require(all(p["status"] == "prepared_not_submitted" and p["remote_submissions"] == 0 for p in plans),
            "Use sealed preparation indices to bind the exact versions")
    tier, candidate, identity, certificate = selected_identity(indices, plans)
    wanted = set(range(1 if tier == 3 else 3, tier))
    shards, observed = [], set()
    r3_reference = None
    for plan in plans:
        task = candidate["task"]
        require(plan["task"] == task, "Prepared wave belongs to another task")
        rows = plan["preparations"]
        expected = plan["planned"] if tier == 3 else plan["shards"]
        details = ("account", "repeat_ids", "native_paths", "native_seed", "batches")
        require(rows and [{k: row[k] for k in details} for row in rows] == expected
                and len({row["account"] for row in rows}) == len(rows),
                "Prepared shards differ from the verified wave plan")
        actual = set()
        for row in rows:
            path = checked(row["preparation"])
            prep = read(path)
            shard = launcher.load_shard(path)
            request = read(checked(row["request"]))
            native_plan = shard.job["native_plan"]
            require(prep["schema"] == launcher.PAIRED_SCHEMA
                    and prep["request"] == row["request"]
                    and prep["repeats"] == row["repeat_ids"] == list(shard.repeats)
                    and prep["native_seed"] == row["native_seed"] == native_plan["neural_seed"]
                    and prep["native_paths"] == row["native_paths"] == shard.job["new_native_image_paths"]
                    and len(native_plan["batches"]) == row["batches"]
                    and shard.job["account"] == row["account"] == request["account"],
                    "Prepared repeat shard does not bind its immutable request")
            fields = ("task", "request_id", "parameters", "search_stage", "pooled_registration")
            require(all(request[k] == candidate[k] for k in fields),
                    "Prepared shard does not match the selected physical candidate")
            if tier == 3:
                require(request["source_live_promotion"] == identity
                        and request["starter_R1_bank"] == candidate["starter_bank"],
                        "R3 request changed its source live score or starter")
                ref = request["reference_bank"]
                if task == "3class":
                    require(ref is not None, "t11 R3 requires its verified reference certificate")
                    if r3_reference is None:
                        r3_reference, _ = r3.read_t11_certificate(checked(ref))
                    require(ref == r3_reference, "R3 shards must share the same t11 reference")
                else:
                    require(ref is None, "W0 R3 uses its frozen reference archive")
            else:
                require(request["fit_identity_lock"] == identity
                        and request["starter_R3_bank"] == candidate["starter_bank"]
                        and request["reference_bank"] == certificate,
                        "R10 request changed its lock, starter or paired reference")
            repeat_ids = set(shard.repeats)
            require(repeat_ids <= wanted and not repeat_ids & observed,
                    "Every supplemental repeat must have one exact shard across all waves")
            actual.update(repeat_ids)
            observed.update(repeat_ids)
            shards.append(shard)
        repeat_field = "paired_repeats" if tier == 3 else "repeat_ids"
        require(sorted(actual) == plan[repeat_field],
                "Wave omits or adds a reserved repeat")
    return tier, candidate, identity, [bind(path) for path in indices], shards, wanted


def result_bindings(shard, receipt):
    terminal = checked(receipt["terminal"])
    server = checked(receipt["official_server_audit"])
    inventory = checked(receipt["inventory"])
    require(terminal == shard.work/"terminal_deployment_01.json"
            and server == shard.work/"server_submission_validation_01.json"
            and inventory == shard.inventory and receipt["preparation"] == shard.preparation
            and receipt["jobs_manifest"] == shard.jobs_binding and receipt["version"] == 1
            and receipt["ref"] == shard.job["kernel_slug"],
            "Exact preserved terminal, private submission and inventory receipts required")
    return terminal, server


def collect_shard(shard):
    if not shard.receipt.is_file():
        return dict(preparation=shard.preparation, repeat_ids=list(shard.repeats), status="awaiting_exact_controller")
    receipt = read(shard.receipt)
    summary = dict(preparation=shard.preparation, repeat_ids=list(shard.repeats), status=receipt["status"],
                   ref=shard.job["kernel_slug"])
    if receipt["status"] not in PRESERVED:
        return summary
    with state_lock(shard.work/"paired_repeat_collection"):
        terminal, server = result_bindings(shard, receipt)
        existing = sorted(shard.work.glob("verified_*/bank.json"))
        require(len(existing) <= 1, "Multiple repeat endpoint banks require provenance review")
        if existing:
            path = existing[0]
            bank = read(path)
        else:
            index = 1
            while (shard.work/f"verified_{index:02d}").exists():
                index += 1
            output = shard.work/f"verified_{index:02d}"
            bank = repeats.collect(checked(shard.preparation), terminal, server, output)
            path = output/"bank.json"
        require(bank["schema"] == repeats.SCHEMA and bank["preparation"] == shard.preparation
                and bank["terminal"] == receipt["terminal"] and bank["official_submission"] == receipt["official_server_audit"]
                and bank["inventory"] == receipt["inventory"] and bank["controller"] == bind(shard.receipt)
                and bank["repeat_ids"] == list(shard.repeats) and bank["ref"] == summary["ref"],
                "Repeat endpoint bank does not bind this preserved job")
        if bank["native_controls_eligible"] is True:
            checked(bank["endpoints"])
            require(bank["terminal_status"] == "COMPLETE" and bank["status"] == "verified"
                    and bank["native_data_paths"] == shard.job["new_native_image_paths"],
                    "A control-eligible bank must verify every expected native path")
        return dict(summary, bank=bind(path), status=bank["status"], eligible=bank["native_controls_eligible"] is True)


def dispatch(shards, api_python, log):
    paths = [arg for shard in shards for arg in ("--preparation", str(checked(shard.preparation)))]
    with log.open("xb") as stream:
        result = subprocess.run([str(api_python), "-m", "tools.run_final_wang_candidates", "--run", *paths],
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    return result.returncode


def confirm(indices, output, *, run=False, api_python=None, check_only=False):
    tier, candidate, identity, manifest, shards, wanted = prepared_shards(indices)
    task = candidate["task"]
    summary = dict(schema=SCHEMA, task=task, tier=tier, identity=identity, starter_bank=candidate["starter_bank"],
                   preparations=manifest, objective=candidate["objective"], source=bind(__file__))
    if check_only:
        require(not run, "Choose offline verification or explicitly dispatch a wave")
        planned = sorted(r for shard in shards for r in shard.repeats)
        return dict(summary, status="verified_repeat_preparations", planned_repeat_ids=planned,
                    unprepared_repeat_ids=sorted(wanted-set(planned)), gpu_dispatch_requested=False)
    require(output is not None, "Specify an output directory to preserve the confirmation result")
    output = Path(output).resolve()
    require(output.is_relative_to(r3.repeats.WORK.resolve()) and not output.exists(),
            "Use a fresh output directory under the research work tree")
    if run:
        require(len(manifest) == 1 and api_python is not None,
                "Dispatch one explicitly selected wave with the isolated API interpreter")
        api_python = Path(api_python).resolve(strict=True)
        require(api_python.is_file(), "Specify the isolated API Python executable")
    with state_lock(output):
        output.mkdir(exist_ok=False)
        log = output/"dispatch.log"
        dispatch_exit = dispatch(shards, api_python, log) if run else None
        results = []
        for shard in shards:
            try:
                results.append(collect_shard(shard))
            except (ValueError, KeyError, OSError) as exc:
                results.append(dict(preparation=shard.preparation, ref=shard.job["kernel_slug"],
                                    repeat_ids=list(shard.repeats), status="needs_local_review", error=str(exc)))
        eligible = [row for row in results if row.get("eligible") is True]
        missing = sorted(wanted-{repeat for row in eligible for repeat in row["repeat_ids"]})
        status = "incomplete_paired_repeats" if missing else "verifying_combined_paired_repeats"
        report = dict(summary, status=status, shards=results, missing_repeat_ids=missing,
                      gpu_dispatch_requested=run, dispatch_exit_code=dispatch_exit, dispatch_log=bind(log) if run else None,
                      contributed_to_R1_BO=False, goal_complete=False)
        report_path = output/"confirmation.json"
        write_json(report_path, report)
        if not missing:
            combined = output/f"verified_R{tier}"
            repeats.merge(checked(candidate["starter_bank"]), [checked(row["bank"]) for row in eligible],
                          checked(candidate["pooled_registration"]), combined, tier)
            bank_path = combined/"bank.json"
            bank = read(bank_path)
            require(bank["physical_parameters"] == candidate["parameters"], "Merged physical identity changed")
            registration = checked(candidate["objective"])
            if tier == 3:
                score = review_R3(registration, bank_path, output/"R3_review.json")
                decision = {"eligible_to_lock": read(checked(score))["eligible_to_lock"]}
            else:
                measured = scorer.score(*scorer.open_lock(registration), task, tier, bank=bank)
                score_path = output/"R10_score.json"
                write_json(score_path, dict(measured, bank=bind(bank_path), identity=identity))
                score = bind(score_path)
                decision = {"pooled_fit_accepted": measured["pooled_fit_accepted"]}
            write_json(report_path, dict(report, status=f"R{tier}_paired_scored", bank=bind(bank_path), score=score, **decision))
    return bind(report_path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--api-python", type=Path)
    args = parser.parse_args()
    print(json.dumps(confirm(args.index, args.output, run=args.run, api_python=args.api_python, check_only=args.check_only)))
