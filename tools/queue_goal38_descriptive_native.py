"""Finish the existing Goal38 K4 run, then start K3 under the same account."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal38_descriptive_native import check, checked, require


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
STATE = ROOT / "research/GOAL38_EXECUTION_20261111.json"
POINTER = ROOT / "research/CURRENT_HUMAN_FIT_GOAL.json"
LAUNCH = ROOT / "research/GOAL38_DESCRIPTIVE_NATIVE_LAUNCH_20261111.json"
ORDER = ("4class", "3class")
CONTROLLER = "tools.run_goal38_descriptive_native"
COLLECTOR = "tools.collect_goal38_descriptive_native"
SCORER = "tools.score_goal38_descriptive_native"
TERMINAL = {"native_artifacts_preserved", "technical_failure_preserved"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def process_matches(pid, module, flag, path):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        process = psutil.Process(pid)
        args = process.cmdline()
        if module not in args or flag not in args:
            return False
        argument = Path(args[args.index(flag) + 1])
        if not argument.is_absolute():
            argument = Path(process.cwd()) / argument
        return argument.resolve() == path.resolve()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


def controller_record(prep):
    path = Path(prep["state"]["path"]).parent / "descriptive_native_controller.json"
    return read(path) if path.is_file() else None


def task_package(binding):
    path = checked(binding)
    prep, _, job, review = check(path, binding["sha256"])
    return dict(binding=binding, prep=prep, job=job, package_review=review)


def register(path, output):
    launch = read(LAUNCH)
    state = read(STATE)
    require(state["status"] == "active_unachieved" and state["native_launch"] == bind(LAUNCH)
            and state["native_preparations"] == launch["packages"], "Active Goal38 launch required")
    packages = {task: task_package(launch["packages"][task]) for task in ORDER}
    require(all(packages[task]["job"]["account"] == "yasharrs" for task in ORDER),
            "Use the authorized primary account")
    existing = controller_record(packages["4class"]["prep"])
    require(existing and existing["preparation"] == launch["packages"]["4class"]
            and (existing["status"] in TERMINAL or process_matches(existing["pid"], CONTROLLER,
                "--preparation", Path(launch["packages"]["4class"]["path"]))), "Confirm the exact K4 controller")
    require(controller_record(packages["3class"]["prep"]) is None, "K3 must be the registered unsubmitted next run")
    require(output.resolve().is_relative_to(WORK.resolve()) and path.resolve().is_relative_to(WORK.resolve()),
            "Use scoped project work directories")
    sources = {module:bind(ROOT / (module.replace(".", "/") + ".py")) for module in (CONTROLLER, COLLECTOR, SCORER)}
    with state_lock(path):
        require(not path.exists() and not output.exists(), "Preserve first dispatch registration")
        write_json(path, dict(schema="goal38_sequential_native_registration_v1", recorded_at=utc(),
            launch=bind(LAUNCH), goal=state["goal"], order=list(ORDER), packages=launch["packages"],
            package_reviews={task:value["package_review"] for task,value in packages.items()},
            score_registration=launch["score_registration"], source=bind(Path(__file__)), sources=sources,
            output=str(output.resolve()), prior_costs=[state["native_launch"]],
            only_one_account_GPU_controller=True, new_remote_retries_authorized=False))
    return bind(path)


def run(registration, digest):
    require(sha(registration) == digest, "Exact dispatch registration required")
    plan = read(registration)
    require(plan["schema"] == "goal38_sequential_native_registration_v1" and plan["order"] == list(ORDER)
            and plan["source"] == bind(Path(__file__)), "Dispatch scope or implementation changed")
    checked(plan["launch"])
    packages = {task:task_package(plan["packages"][task]) for task in ORDER}
    for task, package in packages.items():
        require(package["package_review"] == plan["package_reviews"][task], "Offline review changed")
    score_plan = checked(plan["score_registration"])
    output = Path(plan["output"])
    output.mkdir(exist_ok=True)
    journal = output/"queue.json"
    with state_lock(journal):
        if journal.exists():
            state = read(journal)
            require(state["registration"] == bind(registration), "Queue belongs to another registration")
            if state["status"] == "both_native_tasks_reviewed":
                return 0
        else:
            state = dict(schema="goal38_sequential_native_execution_v1", registration=bind(registration),
                         active_task="4class", attempts={}, terminal={}, results={}, prior_costs=plan["prior_costs"],
                         started_at=utc(), goal_complete=False)

        def stamp(status, **values):
            state.update(status=status, updated_at=utc(), pid=os.getpid(), **values)
            write_json(journal, state)
            print(json.dumps(dict(values, status=status, active_task=state["active_task"]), ensure_ascii=False), flush=True)

        def start(name, module, executable, arguments, identity_flag, identity_path, expect=None):
            checked(plan["sources"][module])
            old = state["attempts"].get(name)
            if old:
                if old["status"] == "terminal":
                    return None
                require(not process_matches(old.get("pid"), module, identity_flag, identity_path),
                        "Observe the existing exact child before resuming")
                require(expect is not None and expect.is_file(), "Reconcile the existing attempt; no duplicate child")
                old.update(status="terminal", output_reconciled=bind(expect))
                write_json(journal,state)
                return None
            log = output/(name+".log")
            with log.open("x", encoding="utf-8") as stream:
                attempt = dict(status="intent", started_at=utc(), log=str(log))
                state["attempts"][name] = attempt
                write_json(journal,state)
                child = subprocess.Popen([str(executable), "-B", "-X", "utf8", "-m", module,
                                           *map(str,arguments)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt.update(status="running",pid=child.pid)
                write_json(journal,state)
                return child

        def finish(name, child, *, timeout=1800, allow_error=False):
            if child is None:
                return
            code = child.wait(timeout=timeout)
            state["attempts"][name].update(status="terminal",exit_code=code,finished_at=utc())
            write_json(journal,state)
            if code and not allow_error:
                raise RuntimeError("Preserved failure in " + name)

        def await_terminal(task, child=None):
            item = packages[task]
            exact = Path(item["binding"]["path"])
            cutoff = time.monotonic() + 14*3600
            while time.monotonic() < cutoff:
                current = controller_record(item["prep"])
                if current and current["preparation"] == item["binding"]:
                    alive = process_matches(current.get("pid"), CONTROLLER, "--preparation", exact)
                    if current["status"] in TERMINAL and not alive:
                        proof = checked(current["terminal"])
                        state["terminal"][task] = dict(status=current["status"], terminal=bind(proof),
                                                       server=current["official_server_audit"])
                        write_json(journal,state)
                        return current["status"]
                    if not alive:
                        raise RuntimeError(f"{task} exact controller missing or needs reconciliation")
                elif current or task == "4class" or (child is not None and child.poll() is not None):
                    raise RuntimeError(f"The bound {task} controller record is missing or changed")
                time.sleep(15)
            raise TimeoutError("Observation window elapsed; preserve exact remote run")

        def review_task(task):
            item = packages[task]
            old = state["terminal"][task]
            base = Path(item["prep"]["state"]["path"]).parent
            bank_dir = base/"verified_full_01"
            bank = bank_dir/"comparison.json"
            try:
                process = start(task+"-collect",COLLECTOR,NUMERICAL,
                    ("--preparation",item["binding"]["path"],"--preparation-sha256",item["binding"]["sha256"],
                     "--terminal",checked(old["terminal"]),"--server",checked(old["server"]),"--output",bank_dir),
                    "--preparation",Path(item["binding"]["path"]),expect=bank)
                finish(task+"-collect",process)
                receipt = bind(bank)
                result = dict(bank=receipt)
                if old["status"] == "native_artifacts_preserved":
                    score = base/"full_corpus_score_01.json"
                    process = start(task+"-score",SCORER,NUMERICAL,
                        ("run","--bank",bank,"--bank-sha256",receipt["sha256"],"--registration",score_plan,
                         "--registration-sha256",plan["score_registration"]["sha256"],"--output",score),
                        "--bank",bank,expect=score)
                    finish(task+"-score",process)
                    result["score"] = bind(score)
                state["results"][task] = result
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                state["results"][task] = dict(error=safe_message(str(exc)))
            write_json(journal,state)

        try:
            stamp("waiting_for_existing_K4", active_task="4class")
            terminal = await_terminal("4class")
            if terminal == "technical_failure_preserved":
                review_task("4class")
                stamp("K4_technical_failure_preserved")
                return 2
            goal = read(STATE)
            require(goal["status"] == "active_unachieved" and goal["goal"] == plan["goal"]
                    and read(POINTER)["goal"] == plan["goal"], "Current Goal38 dispatch authority changed")
            k3 = packages["3class"]
            existing = controller_record(k3["prep"])
            child = None
            if not existing:
                exact = Path(k3["binding"]["path"])
                child = start("3class-native",CONTROLLER,sys.executable,
                    ("--preparation",exact,"--sha256",k3["binding"]["sha256"]), "--preparation",exact)
            stamp("K3_dispatched_K4_review", active_task="3class", active_preparation=k3["binding"])
            review_task("4class")
            k3_terminal = await_terminal("3class",child)
            finish("3class-native",child,allow_error=k3_terminal == "technical_failure_preserved")
            review_task("3class")
            success = all(task in state["results"] and "score" in state["results"][task] for task in ORDER)
            stamp("both_native_tasks_reviewed" if success else "native_review_needs_reconciliation",active_task="3class")
            return 0 if success else 2
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError, psutil.Error) as exc:
            stamp("needs_reconciliation", error=safe_message(str(exc)))
            return 2


def main():
    p = ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action",required=True)
    setup = actions.add_parser("register")
    setup.add_argument("--registration",type=Path,required=True)
    setup.add_argument("--output",type=Path,required=True)
    execute = actions.add_parser("run")
    execute.add_argument("--registration",type=Path,required=True)
    execute.add_argument("--sha256",required=True)
    args = p.parse_args()
    if args.action == "register":
        print(json.dumps(register(args.registration,args.output)))
    else:
        raise SystemExit(run(args.registration,args.sha256))


if __name__ == "__main__":
    main()

