"""Prepare paired R3 shards for one promoted live Wang candidate without dispatching."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from tools import build_final_wang_repeats as repeats
from tools import collect_final_wang_candidates as r0
from tools import score_final_wang_additive_dt as scorer
from tools.control_final_wang_feedback import read_t11_certificate, summarize, validate_return
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.propose_final_wang_fit import measurement_circuit
from tools.protected_kinetic_api import bind, read


RUNS = repeats.WORK / "kaggle_parallel_vision"
SCHEMA = "final_wang_R3_confirmation_preparations_v1"
require = repeats.require
checked = r0.checked


def live_selection(feedback_path, score_digest=None):
    feedback_ref = bind(feedback_path)
    feedback = read(checked(feedback_ref))
    task = feedback["task"]
    require(feedback["status"] == "R1_feedback_reviewed" and feedback["archive_replay"] is False
            and task in repeats.original.PROTECTED, "Use verified live R1 feedback")
    qualified = [row for row in feedback["R3_shortlist"] if row["promote_to_R3"] is True
                 and (score_digest is None or row["score"]["sha256"] == score_digest)]
    require(len(qualified) == 1, "Select exactly one promoted live R1 score with --score-sha256")
    promotion, = qualified
    require(promotion["excluded_from_R3_shortlist"] is False and promotion["additional_repeat_ids"] == [1, 2],
            "The live decision must authorize the paired R3 repeats")
    objective = feedback["objective"]
    _, lock, _, _ = scorer.open_lock(checked(objective))
    score_ref = promotion["score"]
    score = read(checked(score_ref))
    validate_return(score, objective, task)
    parameters = measurement_circuit(score)
    require(score["status"] == "scored" and score["actual_native_objective"] is True
            and promotion["parameters"] == parameters and promotion["deltas"] == summarize(score),
            "The promoted cost no longer matches its verified physical candidate")
    history = read(checked(feedback["history_after"]))
    state = history["tasks"][task]
    require(history["objective_registration"] == objective and score_ref in state["screened_R1_scores"]
            and dict(score=score_ref, parameters=parameters, repeat_ids=[0]) in state["measurements"],
            "The score must be an actual recorded observation in the same live history")
    bank_ref = score["bank"]
    bank = read(checked(bank_ref))
    require(bank["schema"] == r0.BANK_SCHEMA and bank["terminal_status"] == "COMPLETE"
            and bank["scientific_status"] == "native_paths_complete"
            and bank["native_data_paths"] == repeats.original.PROTECTED[task]["images"],
            "An exact completed live R1 endpoint bank is required")
    checked(bank["endpoints"])
    preparation = checked(bank["preparation"])
    prep, job, _, manifest, fingerprint = r0.prepare_proof(preparation)
    r0.terminal_auth(preparation, prep, job, manifest, fingerprint, checked(bank["terminal"]),
                     checked(bank["official_submission"]))
    plan = job["native_plan"]
    require(job["task"] == task and job["kernel_slug"] == bank["ref"] and job["request_id"] == bank["request_id"]
            and job["job"] == bank["job"] and plan["candidates"][0] == bank["remote_candidate_setting"]
            and plan["candidates"][0]["circuit"] == parameters and plan["coverage"]["repeat_ids"] == [0],
            "The R1 request, executed candidate and promoted parameters must agree")
    return dict(task=task, request_id=job["request_id"], search_stage=plan["search_stage"], parameters=parameters,
                feedback=feedback_ref, score=score_ref, starter_bank=bank_ref, objective=objective,
                pooled_registration=lock["pooled_registration"], promotion=promotion)


def planned_requests(selection, accounts, t11_reference=None):
    task = selection["task"]
    groups = [[1], [2]] if task == "3class" else [[1, 2]]
    profiles = repeats.prior.ACCOUNTS
    require(len(accounts) == len(groups) and len(set(accounts)) == len(accounts)
            and all(account in profiles for account in accounts), "Provide one enrolled account per planned physical seed shard")
    certificate = None
    if task == "3class":
        require(t11_reference is not None, "An exact independently verified t11 R3 or R10 certificate is required")
        certificate, _ = read_t11_certificate(t11_reference)
    else:
        require(t11_reference is None, "W0 pairs to the protected reference archive in the locked objective")
    fields = ("task", "request_id", "search_stage", "parameters", "pooled_registration")
    return [dict({key: selection[key] for key in fields}, schema=repeats.REQUEST_SCHEMA,
                 account=account, profile=profiles[account], repeat_ids=ids, reference_bank=certificate,
                 source_live_promotion=selection["feedback"], starter_R1_bank=selection["starter_bank"])
            for account, ids in zip(accounts, groups, strict=True)]


def prepare(feedback, output, accounts, *, score_digest=None, t11_reference=None, check_only=False):
    selected = live_selection(feedback, score_digest)
    requests = planned_requests(selected, accounts, t11_reference)
    registration = read(checked(selected["pooled_registration"]))
    planned = []
    for request in requests:
        _, _, baseline = repeats.reference(request, registration)
        groups = repeats.grouped_reference(baseline)
        planned.append(dict(account=request["account"], repeat_ids=request["repeat_ids"], native_seed=groups[0][0][3],
                            native_paths=len(baseline), batches=len(groups)+4))
    summary = dict(schema=SCHEMA, task=selected["task"], candidate=selected, paired_repeats=[1, 2], planned=planned,
                   total_new_native_paths=sum(shard["native_paths"] for shard in planned), remote_submissions=0,
                   source=bind(__file__))
    if check_only:
        return dict(summary, status="reference_and_live_promotion_verified_not_prepared")
    output = Path(output).resolve()
    require(output.is_relative_to(repeats.WORK.resolve()) and not output.exists(), "Use a new directory under the research work tree")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    times = [(now+timedelta(seconds=i)).strftime("%Y%m%dt%H%M%Sz") for i in range(len(requests))]
    roots = [RUNS/f"final-wang-repeat-{timestamp}" for timestamp in times]
    require(all(not path.exists() for path in roots), "An immutable repeat run already occupies this stamp")
    with state_lock(output):
        output.mkdir(exist_ok=False)
        preparations = []
        for index, (request, plan, root, stamp) in enumerate(zip(requests, planned, roots, times, strict=True), 1):
            path = output/f"request_{index:02d}.json"
            write_json(path, request)
            receipt = repeats.prepare(path, root, stamp)
            prepared = read(checked(receipt))
            require(prepared["repeats"] == plan["repeat_ids"] and prepared["native_seed"] == plan["native_seed"]
                    and prepared["native_paths"] == plan["native_paths"], "Prepared repeat shard differs from its plan")
            preparations.append(dict(plan, request=bind(path), preparation=receipt))
        index_path = output/"preparation_index.json"
        write_json(index_path, dict(summary, status="prepared_not_submitted", preparations=preparations))
    return bind(index_path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--account", action="append", required=True)
    parser.add_argument("--score-sha256")
    parser.add_argument("--t11-reference", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.feedback, args.output, args.account, score_digest=args.score_sha256,
                             t11_reference=args.t11_reference, check_only=args.check_only), indent=2))


if __name__ == "__main__":
    main()
