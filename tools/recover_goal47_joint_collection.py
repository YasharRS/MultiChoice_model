"""Recover a terminal joint pilot after a demonstrated local verification failure."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time
import traceback

from threadpoolctl import threadpool_limits

from tools import collect_joint_conv3_wang_native as collect
from tools import score_joint_conv3_wang as score
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, safe_message, state_lock
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = Path(__file__).resolve().parents[2] / "work"
RUNS = WORK / "conv3_wang_joint_fit_20261113_01"
RECORDS = ("execution.json", "execution_k3.json", "execution_k4.json")
RECEIPT = "goal47_joint_local_recovery_01.json"
SCHEMA = "goal47_exact_joint_collection_recovery_v1"


def recover(name):
    rows = [row for record in RECORDS for wave in read(RUNS / record)["waves"] for row in wave["jobs"]
            if row["job"] == name]
    row, = rows
    root = Path(row["state"]).resolve().parent
    require(root.is_relative_to((WORK / "kaggle_parallel_vision").resolve()), "Wrong registered work scope")
    controller_path = Path(row["controller"]).resolve(strict=True)
    require(controller_path == root / "joint_conv3_wang_controller.json", "Wrong exact controller")
    with state_lock(controller_path):
        controller = read(controller_path)
        require(controller["stage"] == "requires_review" and controller["preparation"] == row["preparation"]
                and controller["exact_status"] == "COMPLETE" and controller["history"][-1]["code"] != 0
                and controller["history"][-1]["tool"] == "collect_joint_conv3_wang_native",
                "Wait for the original local collector to exit with the demonstrated failure")
        prior_log = Path(controller["history"][-1]["log"]).resolve(strict=True)
        require(prior_log.is_relative_to(RUNS.resolve()), "Collector log outside the original wave")
        source = prior_log.read_text(encoding="utf-8")
        if "KeyError: 'files'" in source and "in frozen_checkpoint" in source:
            cause = "missing_per_run_frozen_checkpoint_receipt"
        else:
            require("ValueError: Verified source checker changed" in source
                    and bind(collect.prior.__file__)["sha256"] == collect.PRIOR_COLLECTOR_SHA,
                    "The demonstrated collector source mismatch has not been repaired")
            cause = "transient_prior_collector_digest_mismatch_exact_bytes_restored"
        preparation = checked(row["preparation"])
        prep, _, job, _ = collect.check_preparation(preparation, row["preparation"]["sha256"])
        terminal, official = checked(controller["terminal"]), checked(controller["official"])
        work, _, _, inventory = collect.terminal_auth(prep, job, terminal, official)
        output = root / RECEIPT
        native_folder = root / "verified_02_frozen_input_receipt"
        require(work == root and not output.exists() and not native_folder.exists()
                and not (root / "verified_01" / "comparison.json").exists(), "Preserve existing verified data")
        start, cpu = perf_counter(), process_time()
        result = dict(schema=SCHEMA, task=row["task"], source=bind(__file__), original_controller=bind(controller_path),
                      original_collector_failure=bind(prior_log), terminal=controller["terminal"],
                      official=controller["official"], new_remote_submissions=0, new_neural_paths=0,
                      original_observation_policy_unchanged=True, demonstrated_failure=cause)
        checkpoint = collect.frozen_checkpoint(inventory, job, row["task"], root)
        checked(checkpoint)
        result.update(archived_frozen_checkpoint=checkpoint, preserved_inventory=bind(inventory.path),
                      corrected_collector=bind(collect.__file__))
        try:
            result["bank"] = collect.collect(preparation, row["preparation"]["sha256"], terminal, official, native_folder)
            with reserve(WORK / "cpu_fit_slots", timeout=120), threadpool_limits(limits=1):
                result["score"] = score.score(checked(prep["panel"]), checked(result["bank"]),
                    native_folder / "joint_score.json", panel_digest=prep["panel"]["sha256"],
                    bank_digest=result["bank"]["sha256"],
                    observer_cache=RUNS / ("goal47_discovery_observer_" + row["task"] + ".json"))
            result["status"] = "scored_existing_exact_version"
            require(result["preserved_inventory"] == bind(inventory.path),
                    "Original preserved outputs changed during recovery")
        except Exception as exc:
            result.update(status="requires_local_review", error=safe_message(exc))
            log = root / "goal47_joint_local_recovery_failure_01.txt"
            with log.open("x", encoding="utf-8") as stream:
                stream.write(safe_message(traceback.format_exc(), max_length=16000))
            result["failure_log"] = bind(log)
        result.update(wall_seconds=perf_counter()-start, process_seconds=process_time()-cpu, recorded_at=now())
        return save_new(output, result), result["status"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    receipt, status = recover(args.job)
    print(json.dumps({"receipt": receipt, "status": status}))
    raise SystemExit(int(status != "scored_existing_exact_version"))
