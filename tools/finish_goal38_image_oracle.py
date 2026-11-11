"""Locally verify and score an exact preserved Goal38 image-oracle run."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.queue_goal38_descriptive_native import process_matches
from tools.run_goal37_temporal import complete_inventory
from tools import run_goal38_k3_image_oracle as k3
from tools import run_goal38_k4_image_oracle as k4
from tools import repair_goal38_oracle_endpoint_metadata as endpoint_adapter


ROOT = k3.ROOT
WORK = k3.WORK
GOAL_WORK = WORK / "pooled_human_fit_20261111_v38"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
SCHEMA = "goal38_image_oracle_postprocess_v1"
ARMS = {"3class": (k3, 60), "4class": (k4, 80)}
WAIT_SECONDS = 3600
STEP_TIMEOUT = 300
POLL_SECONDS = 15
FINISHED = {"scored_diagnostic", "technical_failure_preserved", "postprocess_failure_preserved"}
require, checked = k3.require, k3.checked


def configuration(task):
    launcher, count = ARMS[task]
    label = "K" + task[0]
    key = label + "_input_oracle_package"
    goal = k3.active_goal()
    lock = goal[key]
    preparation = checked(lock["preparation"])
    context = launcher.check_package(preparation, lock["preparation"]["sha256"])
    registration = lock["descriptive_score_registration"]
    score_lock = read(checked(registration))
    collector_module = f"tools.collect_goal38_k{task[0]}_image_oracle"
    scorer_module = f"tools.score_goal38_k{task[0]}_image_oracle"
    collector = checked(lock["terminal_collector"])
    scorer = checked(score_lock["source"])
    controller_source = checked(lock["controller"])
    require(collector == ROOT / (collector_module.replace(".", "/") + ".py")
            and scorer == ROOT / (scorer_module.replace(".", "/") + ".py")
            and controller_source == Path(launcher.__file__).resolve(), "Exact local processing and controller sources required")
    scope = f"same_cohort_target_informed_{label}_R0_diagnostic_only"
    package_key = "package_review" if task == "3class" else "package_validation"
    require(score_lock["schema"] == f"goal38_{label}_image_oracle_score_registration_v1" and score_lock["scope"] == scope
            and score_lock["preparation"] == lock["preparation"] and score_lock[package_key] == lock["independent_package_validation"]
            and score_lock["full_score_registration"] == goal["native_score_registration"]
            and score_lock["original_stimuli"] == count and score_lock["original_observations"] == 20*count
            and score_lock["candidate_outcomes_read"] is False and score_lock["candidate_eligible_as_final_model"] is False
            and score_lock["new_observer_fits"] == 0, "Exact prospective descriptive score lock required")
    if task == "4class":
        require(k4.score_authority(context) == registration, "K4 launch and scoring authorities differ")
    work = preparation.parent
    adapter = lock.get("local_postprocess", {}).get("endpoint_adapter")
    if adapter is not None:
        require(checked(adapter) == Path(endpoint_adapter.__file__).resolve(), "Exact local endpoint adapter required")
    return dict(context, task=task, label=label, count=count, key=key, scope=scope, work=work, registration=registration,
                controller_source=lock["controller"], controller_module=f"tools.run_goal38_k{task[0]}_image_oracle",
                controller_schema=launcher.SCHEMA, controller=work/"image_oracle_controller.json",
                collector_module=collector_module, scorer_module=scorer_module, collector=lock["terminal_collector"],
                scorer=score_lock["source"], endpoint_adapter=adapter, journal=work/"image_oracle_postprocess_01.json",
                bank=work/"verified_01/comparison.json", score=GOAL_WORK/f"{label}_image_oracle_score_01.json")


def probe(config, expected_pid=None):
    job, prep, work = (config[key] for key in ("job", "prep", "work"))
    state = read(config["state"])
    saved = state["jobs"][job["job"]]
    ref = job["kernel_slug"]
    require(state["run_id"] == job["run_id"] and saved["ref"] == ref, "Exact oracle deployment differs")
    result = dict(ref=ref, version=saved["version_number"], observed_remote_status=saved["status"])
    path = config["controller"]
    if saved["version_number"] is None:
        require(expected_pid is None and not path.exists(), "Exact controller exists without a reconciled version")
        return dict(result, status="prepared_not_submitted")
    require(type(saved["version_number"]) is int and saved["version_number"] == 1, "Exact oracle version 1 required")
    official = work/"server_submission_validation_01.json"
    official_proof = k4.verified_submission(official, prep, job, saved)

    def current_record():
        record = read(path)
        source_key = config["controller_module"].replace(".", "/") + ".py"
        require(record["schema"] == config["controller_schema"] and record["preparation"] == config["preparation"]
                and record["score_registration"] == config["registration"] and record["package_review"] == config["package_review"]
                and record["submission_intent"] is True and record.get("ref", ref) == ref and record.get("version", 1) == 1
                and record["execution_sources"][source_key] == config["controller_source"]["sha256"],
                "Controller, sources or exact oracle identity differ")
        pid = record["pid"]
        require(type(pid) is int and pid > 0 and (expected_pid is None or pid == expected_pid),
                "Observed controller PID differs from the expected process")
        return record

    record = current_record()
    if process_matches(record["pid"], config["controller_module"], "--preparation", Path(config["preparation"]["path"])):
        return dict(result, status="observing_existing_controller", controller_pid=record["pid"],
                    official_server_audit=official_proof)
    record = current_record()
    require(record["status"] in k3.PRESERVED and all(attempt["status"] == "terminal" for attempt in record["attempts"])
            and record["ref"] == ref and record["version"] == 1
            and record["official_server_audit"] == official_proof, "Controller exited without a preserved exact terminal")
    saved = read(config["state"])["jobs"][job["job"]]
    result["observed_remote_status"] = saved["status"]
    terminal = checked(record["terminal"])
    terminal_state = read(terminal)
    terminal_job = terminal_state["jobs"][job["job"]]
    require(terminal == work/"terminal_deployment_01.json" and terminal_state["run_id"] == job["run_id"]
            and all(terminal_job[k] == saved[k] for k in ("ref", "version_number", "status", "source_fingerprint"))
            and (terminal_job["status"] == "COMPLETE") == (record["status"] == "native_artifacts_preserved")
            and terminal_job["status"] == record["exact_status"] and complete_inventory(work, job, terminal_job),
            "Terminal version or complete exact artifact inventory differs")
    inventory = work/"artifact_inventory"/f"{job['job']}.json"
    artifacts = read(inventory)
    require(artifacts["input_weights"]["backup_complete"] is True
            and all(row["backup_status"] in ("downloaded", "verified") for row in artifacts["files"]),
            "Published artifacts or frozen checkpoints are not fully preserved")
    status = "ready_to_verify" if terminal_job["status"] == "COMPLETE" else "technical_failure_preserved"
    return dict(result, status=status, controller_pid=record["pid"], controller=bind(path),
                terminal=record["terminal"], official_server_audit=official_proof, inventory=bind(inventory))


def check(task, expected_pid=None):
    config = configuration(task)
    state = probe(config, expected_pid)
    return dict(state, task=task, preparation=config["preparation"], registration=config["registration"],
                journal=str(config["journal"]), collection_path=str(config["bank"]), score_path=str(config["score"]),
                prior_journal_status=read(config["journal"])["status"] if config["journal"].exists() else None,
                processing_started=config["bank"].parent.exists() or config["score"].exists(), remote_actions=0)


def active_local_step(config):
    inputs = ((config["collector_module"], "--preparation", Path(config["preparation"]["path"])),
              (config["scorer_module"], "--registration", Path(config["registration"]["path"])))
    for process in psutil.process_iter(("pid", "cmdline"), ad_value=[]):
        args = process.info["cmdline"] or ()
        for module, flag, path in inputs:
            if module in args and process_matches(process.info["pid"], module, flag, path):
                return True
            script = ROOT/(module.replace(".", "/") + ".py")
            if flag not in args or not any(Path(token).name == script.name for token in args):
                continue
            try:
                cwd = Path(process.cwd())
                if any((cwd/Path(token)).resolve() == script for token in args if Path(token).name == script.name):
                    flag_index = args.index(flag) + 1
                    if flag_index < len(args) and (cwd/Path(args[flag_index])).resolve() == path:
                        return True
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
    return False


def child_step(config, state, name, args, output):
    lock = k3.active_goal()[config["key"]]
    require(lock["preparation"] == config["preparation"] and lock["descriptive_score_registration"] == config["registration"]
            and checked(config[name]) == ROOT/(config[name + "_module"].replace(".", "/") + ".py"),
            "Active oracle registration or exact local tool changed")
    require(not active_local_step(config) and not output.exists(), "Existing exact local work must be reconciled")
    module = config[name + "_module"]
    log = config["work"]/f"oracle-postprocess-{name}-01.log"
    attempt = dict(action=name, status="started", started_at=k3.utc(), log=str(log), output=str(output))
    state["attempts"].append(attempt)
    write_json(config["journal"], state)
    started = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        command = [str(NUMERICAL), "-B", "-X", "utf8", "-m", module, *map(str, args)]
        try:
            completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       timeout=STEP_TIMEOUT, check=False,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            attempt.update(status="terminal", exit_code=completed.returncode)
        except subprocess.TimeoutExpired:
            attempt.update(status="watchdog_terminated", exit_code=None)
        finally:
            attempt.update(finished_at=k3.utc(), wall_seconds=time.monotonic()-started)
            write_json(config["journal"], state)
    require(attempt["status"] == "terminal" and attempt["exit_code"] == 0 and output.is_file(),
            f"Local {name} failed; log and available artifacts preserved")
    attempt["receipt"] = bind(output)
    write_json(config["journal"], state)
    return read(output), attempt["receipt"]


def execute(task, expected_pid, wait_seconds):
    require(0 <= wait_seconds <= 24*3600, "Use a bounded observation window")
    config = configuration(task)
    journal = config["journal"]
    require(NUMERICAL.is_file(), "Existing numerical interpreter required")
    with state_lock(journal):
        if journal.exists():
            state = read(journal)
            require(state["schema"] == SCHEMA and state["preparation"] == config["preparation"]
                    and state["registration"] == config["registration"] and state["controller_pid"] == expected_pid
                    and state["source"] == bind(__file__) and not state["attempts"] and state["status"] not in FINISHED,
                    "Preserve the existing exact postprocess attempt; no duplicate collector or scorer")
        else:
            require(not config["bank"].parent.exists() and not config["score"].exists()
                    and not active_local_step(config), "Exact oracle already has local collection or scoring work")
            state = dict(schema=SCHEMA, task=task, scope=config["scope"], source=bind(__file__),
                         preparation=config["preparation"], registration=config["registration"],
                         controller_pid=expected_pid, attempts=[], observations=[], remote_actions=0, goal_complete=False)

        def stamp(status, **fields):
            state.update(status=status, updated_at=k3.utc(), pid=os.getpid(), **fields)
            write_json(journal, state)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        try:
            observed = probe(config, expected_pid)
            require(observed["status"] != "prepared_not_submitted", "Observe a registered existing exact-v1 controller only")
            cutoff = time.monotonic() + wait_seconds
            state["observations"].append(dict(started_at=k3.utc(), limit_seconds=wait_seconds))
            if observed["status"] == "observing_existing_controller":
                stamp("waiting_for_exact_controller", observation=observed)
            while observed["status"] == "observing_existing_controller" and time.monotonic() < cutoff:
                time.sleep(min(POLL_SECONDS, max(0, cutoff-time.monotonic())))
                observed = probe(config, expected_pid)
            state["observations"][-1]["finished_at"] = k3.utc()
            if observed["status"] == "observing_existing_controller":
                stamp("observation_watchdog", observation=observed)
                return 2
            if observed["status"] == "technical_failure_preserved":
                stamp("technical_failure_preserved", terminal_observation=observed)
                return 2
            require(observed["status"] == "ready_to_verify", "Exact COMPLETE preserved terminal required")
            terminal, server = (checked(observed[key]) for key in ("terminal", "official_server_audit"))
            prep = config["preparation"]
            stamp("verifying_preserved_native_bank", terminal_observation=observed)
            require(not config["bank"].parent.exists(), "An earlier collection directory is already present")
            bank, bank_proof = child_step(config, state, "collector", (
                "--preparation", prep["path"], "--preparation-sha256", prep["sha256"],
                "--terminal", terminal, "--server", server, "--output", config["bank"].parent), config["bank"])
            require(bank["schema"] == f"verified_goal38_{config['label']}_image_oracle_R0_v1"
                    and bank["status"] == "verified" and bank["preparation"] == prep
                    and bank["terminal"] == observed["terminal"] and bank["server_validation"] == observed["official_server_audit"]
                    and bank["inventory"] == observed["inventory"] and bank["collector"] == config["collector"]
                    and bank["native_data_paths"] == bank["paired_protected_paths"] == config["count"]
                    and bank["new_human_fits"] == 0 and bank["eligible_as_final_model"] is False,
                    "Require an independently verified complete paired native bank before scoring")
            stamp("scoring_locked_diagnostic", native_bank=bank_proof)
            scoring_bank = bank_proof
            if config["endpoint_adapter"] is not None:
                require(checked(config["endpoint_adapter"]) == Path(endpoint_adapter.__file__).resolve(),
                        "Registered endpoint adapter changed")
                repaired = endpoint_adapter.repair(config["bank"], bank_proof["sha256"],
                                                   config["work"]/"endpoint_metadata_repair_01")
                scoring_bank = repaired["bank"]
                stamp("scoring_locked_diagnostic", scoring_bank=scoring_bank, endpoint_metadata_repair=repaired["receipt"])
            registration = config["registration"]
            score, score_proof = child_step(config, state, "scorer", (
                "score", "--registration", registration["path"], "--registration-sha256", registration["sha256"],
                "--bank", scoring_bank["path"], "--bank-sha256", scoring_bank["sha256"], "--output", config["score"]), config["score"])
            require(score["schema"] == f"goal38_{config['label']}_image_oracle_descriptive_score_v1"
                    and score["scope"] == config["scope"] and score["status"] == "scored_diagnostic"
                    and score["bank"] == scoring_bank and score["registration"] == registration
                    and score["original_stimuli"] == config["count"] and score["original_observations"] == 20*config["count"]
                    and score["new_observer_fits"] == 0 and score["candidate_eligible_as_final_model"] is False
                    and score["held_generalization_established"] is False, "Exact archived native diagnostic score differs")
            stamp("scored_diagnostic", score=score_proof)
            return 0
        except (KeyError, ValueError, OSError, RuntimeError, psutil.Error) as exc:
            stamp("postprocess_failure_preserved", error=safe_message(str(exc)))
            return 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ARMS, required=True)
    parser.add_argument("--controller-pid", type=int)
    parser.add_argument("--wait-seconds", type=int, default=WAIT_SECONDS)
    parser.add_argument("--check", action="store_true", help="Inspect the registered package and existing controller locally")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check(args.task, args.controller_pid)))
        return
    if args.controller_pid is None or args.controller_pid <= 0:
        parser.error("--controller-pid is required to observe existing work")
    raise SystemExit(execute(args.task, args.controller_pid, args.wait_seconds))


if __name__ == "__main__":
    main()
