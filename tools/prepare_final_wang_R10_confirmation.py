"""Lock a selected Wang identity and prepare its remaining paired R10 shards offline."""

from argparse import ArgumentParser
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from tools import build_final_wang_repeats as repeats
from tools import collect_final_wang_candidates as r0
from tools import collect_final_wang_repeats as merged
from tools import score_final_wang_additive_dt as scorer
from tools.control_final_wang_feedback import CHOICE_GUARDS, GUARD_TOLERANCE, read_t11_certificate
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read


RUNS = repeats.WORK / "kaggle_parallel_vision"
LOCK_NAME = "identity_lock.json"
LOCK_SCHEMA = "final_wang_R10_locked_identity_v1"
WAVE_SCHEMA = "final_wang_R10_prepared_wave_v1"
REMAINING = tuple(range(3, 10))
MAX_W0_REPEATS_PER_SHARD = 3
require = repeats.require
checked = r0.checked


def reference_evidence(task, pooled, t11_reference):
    certificate = None
    if task == "3class":
        require(t11_reference is not None, "t11 requires the independently verified exact R10 reference certificate")
        certificate, report = read_t11_certificate(t11_reference)
        require(report["repeats_per_image"] == 10, "A t11 R3 reference certificate cannot support R10")
    else:
        require(t11_reference is None, "Use the W0 archive in the frozen registration")
    request = dict(task=task, reference_bank=certificate, repeat_ids=list(range(10)))
    endpoints, _, rows = repeats.reference(request, pooled)
    return dict(certificate=certificate, endpoints=endpoints), rows


def confirm_candidate(review_path, args, task, reference_rows):
    review_ref = bind(review_path)
    review = read(checked(review_ref))
    objective, lock, _, _ = args
    report = review.get("pooled_score", {})
    require(review["status"] == "R3_reviewed_paired_full_corpus" and review["eligible_to_lock"] is True
            and review["contributed_to_R1_BO"] is False and report["registration"] == objective
            and report["task"] == task and report["repeats"] == 3,
            "Use a qualifying paired R3 review under the same objective and task")
    comparisons = review["per_repeat_comparisons"]
    require([row["repeat"] for row in comparisons] == [0, 1, 2]
            and all(set(row["paired_guard_deltas"]) == set(CHOICE_GUARDS)
                    and (row["paired_J_delta"] is None or math.isfinite(row["paired_J_delta"]))
                    for row in comparisons), "Incomplete paired R3 review")
    wins = sum(row["paired_J_delta"] is not None and row["paired_J_delta"] < -GUARD_TOLERANCE
               for row in comparisons)
    require(wins == review["improved_pairs"] and wins >= 2, "R3 must improve in at least two paired repeats")

    bank_ref = review["bank"]
    bank = read(checked(bank_ref))
    n = repeats.original.PROTECTED[task]["images"]
    require(bank["schema"] == merged.MERGED and bank["status"] == "verified"
            and bank["task"] == task and bank["repeat_ids"] == [0, 1, 2] and bank["repeats_per_image"] == 3
            and bank["native_data_paths"] == 3*n and bank["paired_same_seed_slot"] is True
            and bank["complete_presented_coverage"] is True and bank["native_technical_anchors_excluded"] is True
            and bank["native_controls_eligible"] is True and bank["pooled_registration"] == lock["pooled_registration"],
            "The review must bind the exact merged paired R3 bank")
    starter = read(checked(bank["starter_bank"]))
    require(starter["schema"] == r0.BANK_SCHEMA and starter["task"] == task and starter["status"] == "verified"
            and starter["terminal_status"] == "COMPLETE" and starter["native_controls_eligible"] is True
            and starter["repeats_per_image"] == 1 and starter["native_data_paths"] == n,
            "An exact verified live R0 starter is required")
    preparation = checked(starter["preparation"])
    prep, job, _, manifest, fingerprint = r0.prepare_proof(preparation)
    r0.terminal_auth(preparation, prep, job, manifest, fingerprint, checked(starter["terminal"]),
                     checked(starter["official_submission"]))
    plan = job["native_plan"]
    parameters = bank["physical_parameters"]
    require(job["task"] == task and job["request_id"] == starter["request_id"]
            and job["kernel_slug"] == starter["ref"] and plan["coverage"]["repeat_ids"] == [0]
            and plan["candidates"][0] == starter["remote_candidate_setting"]
            and plan["candidates"][0]["circuit"] == parameters and report["candidate_setting"]["circuit"] == parameters,
            "The selected parameters differ from the original live R0 job")
    covered = []
    for shard_ref in bank["repeat_banks"]:
        shard = read(checked(shard_ref))
        require(shard["schema"] == merged.SCHEMA and shard["status"] == "verified"
                and shard["terminal_status"] == "COMPLETE" and shard["task"] == task
                and shard["native_controls_eligible"] is True
                and shard["pooled_registration"] == lock["pooled_registration"] and shard["parameters"] == parameters
                and shard["native_data_paths"] == n*len(shard["repeat_ids"]), "An R3 repeat shard changed")
        checked(shard["endpoints"])
        covered.extend(shard["repeat_ids"])
    require(sorted(covered) == [1, 2], "The R3 bank must use each of the two supplemental repeats exactly once")
    r3_reference = merged.keyed(repeats.read_rows(bank["reference_endpoints"]))
    require(r3_reference == merged.keyed([row for row in reference_rows if row["repeat"] < 3]),
            "The paired R3 reference differs from the selected R10 reference archive")
    replay = scorer.score(*args, task, 3, bank=bank)
    require(replay == report and replay["eligible_for_promotion"] is True,
            "The qualifying pooled R3 review must reproduce under the frozen objective")
    return dict(identity_kind="paired_R3_candidate", selection=review_ref, starter_bank=bank_ref,
                search_stage=plan["search_stage"], parameters=parameters, request_id=job["request_id"],
                existing_candidate_repeat_ids=[0, 1, 2], remaining_repeat_ids=list(REMAINING),
                R3_J=report["J"], paired_R3_improved=wins, original_observations=report["original_observations"])


def confirm_reference(score_path, reason, args, task, evidence):
    require(isinstance(reason, str) and reason.strip(), "Record the actual reason for choosing the frozen reference")
    score_ref = bind(score_path)
    report = read(checked(score_ref))
    objective, lock, previous, pooled = args
    require(report["task"] == task and report["registration"] == objective and report["repeats"] == 10
            and report["status"] in ("scored", "scored_reference") and report["complete_coverage"] is True
            and report["observer_refits"] == 0 and report["RT_scored"] is False
            and set(report["arms"]) == {"reference", "no_image"}
            and report.get("reference_certificate") == evidence["certificate"],
            "An exact R10 score of the selected reference under the same objective is required")
    spec, ids, human, margins = scorer.fixed.pooled_spec(pooled, task)
    rows = scorer.fixed.old.reference_rows(spec, ids, task, 10, evidence["endpoints"])
    reference = scorer.native_arm(human, rows, previous["tasks"][task]["calibration"],
                                  lock["tasks"][task]["DT"]["offset_s"], margins)
    control = scorer.fixed.no_image(human, margins)
    limits = {key: reference["metrics"][key] is not None
              and reference["metrics"][key] <= margins[norm] + GUARD_TOLERANCE
              for key, norm in scorer.fixed.ERROR_KEYS.items()}
    require(reference["objective"] is not None and control["objective"] is not None
            and report["arms"] == {"reference": reference, "no_image": control} and report["margins"] == margins
            and report["J"] == reference["objective"]["J"] and report["original_observations"] == len(human.rows)
            and report["endpoints_within_pooled_human_margins"] == limits,
            "The original reference R10 score must reproduce from its archived native paths")
    gain = reference["objective"]["J"] < control["objective"]["J"] - GUARD_TOLERANCE
    return dict(identity_kind="frozen_reference", selection=score_ref, selection_reason=reason.strip(),
                physical_setting=spec["archived_setting"], existing_candidate_repeat_ids=list(range(10)),
                remaining_repeat_ids=[], R10_J=report["J"], original_observations=len(human.rows),
                endpoints_within_pooled_human_margins=limits, R10_joint_better_than_no_image=bool(gain),
                R10_all_human_margins_passed=bool(all(limits.values())),
                R10_reference_acceptance_thresholds_met=bool(gain and all(limits.values())),
                candidate_fit_accepted=False)


def lock_identity(registration, task, output, *, r3_review=None, reference_score=None, reference_reason=None,
                  t11_reference=None, check_only=False):
    require(task in repeats.original.PROTECTED and bool(r3_review) != bool(reference_score),
            "Explicitly select one R3 candidate or the existing R10 reference")
    output = Path(output).resolve()
    require(output.is_relative_to(repeats.WORK.resolve()) and not output.exists(),
            "Use a fresh lock directory under the research work tree")
    args = scorer.open_lock(registration)
    objective, lock, _, pooled = args
    evidence, rows = reference_evidence(task, pooled, t11_reference)
    selection = (confirm_candidate(r3_review, args, task, rows) if r3_review else
                 confirm_reference(reference_score, reference_reason, args, task, evidence))
    record = dict(schema=LOCK_SCHEMA, status="locked", task=task, objective=objective, scope=lock["scope"],
                  pooled_registration=lock["pooled_registration"], reference_R10=evidence, source=bind(__file__),
                  sensory_input_retrained=False, new_observer_fits=0, remote_submissions=0, **selection)
    if check_only:
        return dict(record, status="verified_selection_not_locked")
    with state_lock(output):
        output.mkdir(exist_ok=False)
        path = output / LOCK_NAME
        write_json(path, record)
    return bind(path)


def assignments(task, accounts, remaining, selected=None):
    require(accounts and len(set(accounts)) == len(accounts)
            and set(accounts) <= repeats.prior.ACCOUNTS.keys(), "Use distinct enrolled accounts")
    limit = 1 if task == "3class" else MAX_W0_REPEATS_PER_SHARD
    ids = selected if selected is not None else remaining[:limit*len(accounts)]
    require(ids and ids == sorted(set(ids)) and all(type(i) is int and i in remaining for i in ids)
            and len(ids) <= limit*len(accounts), "Request distinct remaining repeat IDs and enough available accounts")
    active = accounts[:len(ids)]
    q, extras = divmod(len(ids), len(active))
    groups, start = [], 0
    for i, account in enumerate(active):
        size = q + (i < extras)
        groups.append((account, ids[start:start+size]))
        start += size
    return groups


def prepare_wave(lock_path, output, accounts, selected=None, *, check_only=False):
    lock_ref = bind(lock_path)
    lock = read(checked(lock_ref))
    require(lock["schema"] == LOCK_SCHEMA and lock["status"] == "locked" and lock_path.name == LOCK_NAME
            and lock["identity_kind"] == "paired_R3_candidate"
            and lock["remaining_repeat_ids"] == list(REMAINING), "A locked R3 candidate is required for new R10 runs")
    output = Path(output).resolve()
    parent = Path(lock_ref["path"]).parent
    require(parent.is_relative_to(repeats.WORK.resolve()) and output.parent == parent
            and not output.exists(), "Use a fresh wave directory beside the identity lock")
    _, objective, _, pooled = scorer.open_lock(checked(lock["objective"]))
    require(objective["pooled_registration"] == lock["pooled_registration"], "Locked pooled registration changed")
    checked(lock["starter_bank"])
    checked(lock["reference_R10"]["endpoints"])
    with (nullcontext() if check_only else state_lock(parent / "R10_wave_dispatch")):
        reserved = set()
        for existing in parent.glob("*/reservation.json"):
            record = read(existing)
            require(record["schema"] == WAVE_SCHEMA and record["identity"] == lock_ref,
                    "An existing wave reservation identifies a different lock")
            reserved.update(record["repeat_ids"])
        available = [i for i in REMAINING if i not in reserved]
        requests, planned = [], []
        for account, ids in assignments(lock["task"], accounts, available, selected):
            fields = ("task", "parameters", "request_id", "search_stage", "pooled_registration")
            request = dict({key: lock[key] for key in fields}, schema=repeats.REQUEST_SCHEMA,
                           profile=repeats.prior.ACCOUNTS[account], account=account, repeat_ids=ids,
                           reference_bank=lock["reference_R10"]["certificate"], fit_identity_lock=lock_ref,
                           starter_R3_bank=lock["starter_bank"])
            ref, _, rows = repeats.reference(request, pooled)
            require(ref == lock["reference_R10"]["endpoints"], "R10 request changed the archived reference")
            groups = repeats.grouped_reference(rows)
            planned.append(dict(account=account, repeat_ids=ids, native_paths=len(rows),
                                native_seed=groups[0][0][3], batches=len(groups)+4))
            requests.append(request)
        ids = sorted(i for shard in planned for i in shard["repeat_ids"])
        summary = dict(schema=WAVE_SCHEMA, identity=lock_ref, task=lock["task"], repeat_ids=ids, shards=planned,
                       unreserved_repeat_ids=[i for i in available if i not in ids], remote_submissions=0)
        if check_only:
            return dict(summary, status="verified_plan_not_prepared")
        start = datetime.now(timezone.utc).replace(microsecond=0)
        stamps = [(start+timedelta(seconds=i)).strftime("%Y%m%dt%H%M%Sz") for i in range(len(planned))]
        roots = [RUNS / f"final-wang-repeat-{stamp}" for stamp in stamps]
        require(all(not root.exists() for root in roots), "Another run already occupies the generated timestamp")
        output.mkdir(exist_ok=False)
        write_json(output / "reservation.json", dict(summary, status="reserved_for_preparation"))
        records = []
        for i, (request, shard, root, stamp) in enumerate(zip(requests, planned, roots, stamps, strict=True), 1):
            path = output / f"request_{i:02d}.json"
            write_json(path, request)
            receipt = repeats.prepare(path, root, stamp)
            prepared = read(checked(receipt))
            require(prepared["repeats"] == shard["repeat_ids"] and prepared["native_paths"] == shard["native_paths"]
                    and prepared["native_seed"] == shard["native_seed"], "Prepared repeat shard differs from reservation")
            records.append(dict(shard, preparation=receipt, request=bind(path)))
        index = output / "preparation_index.json"
        write_json(index, dict(summary, status="prepared_not_submitted", preparations=records))
    return bind(index)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock")
    lock.add_argument("--registration", required=True, type=Path)
    lock.add_argument("--task", required=True, choices=tuple(repeats.original.PROTECTED))
    chosen = lock.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--r3-review", type=Path)
    chosen.add_argument("--reference-score", type=Path)
    lock.add_argument("--reference-reason")
    lock.add_argument("--t11-reference", type=Path)
    wave = commands.add_parser("prepare")
    wave.add_argument("--lock", required=True, type=Path)
    wave.add_argument("--account", required=True, action="append")
    wave.add_argument("--repeat-id", type=int, action="append")
    for command in (lock, wave):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.command == "lock":
        result = lock_identity(args.registration, args.task, args.output, r3_review=args.r3_review,
                               reference_score=args.reference_score, reference_reason=args.reference_reason,
                               t11_reference=args.t11_reference, check_only=args.check_only)
    else:
        result = prepare_wave(args.lock, args.output, args.account, args.repeat_id, check_only=args.check_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
