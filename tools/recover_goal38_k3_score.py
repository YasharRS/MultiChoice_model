"""Recover the known K3 score-path failure after the existing queue has finished."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.queue_goal38_descriptive_native import NUMERICAL, ROOT, STATE, process_matches
from tools.run_goal38_descriptive_native import checked, require


WORK = ROOT.parent / "work/pooled_human_fit_20261111_v38"
K3 = "3class"
SCHEMA = "goal38_K3_score_path_recovery_v1"
QUEUE = "tools.queue_goal38_descriptive_native"
MODULES = ("score_goal38_descriptive_native", "review_goal38_descriptive_native", "plot_goal38_descriptive_native")


def utc():
    return datetime.now(timezone.utc).isoformat()


def inputs():
    execution = read(STATE)
    queue = execution["native_dispatch_queue"]
    registration = checked(queue["registration"])
    plan = read(registration)
    journal_path = Path(queue["journal_path"]).resolve(strict=True)
    journal = read(journal_path)
    prep = checked(plan["packages"][K3])
    run = Path(read(prep)["state"]["path"]).parent
    known_failure = Path(journal["attempts"]["4class-score"]["log"])
    require(execution["status"] == "active_unachieved" and plan["goal"] == execution["goal"]
            and plan["packages"] == execution["native_preparations"] and plan["order"] == ["4class", K3]
            and journal_path == Path(plan["output"])/"queue.json" and journal["registration"] == queue["registration"]
            and journal["active_task"] == K3 and journal["active_preparation"] == plan["packages"][K3]
            and known_failure.parent == journal_path.parent
            and journal["attempts"]["4class-score"]["exit_code"] == 1
            and "Choose a fresh descriptive work path" in known_failure.read_text(encoding="utf8"),
            "Use only the exact active sequence with the demonstrated local score-path failure")
    for key in ("score_registration",):
        checked(plan[key])
    checked(plan["sources"]["tools.score_goal38_descriptive_native"])
    return dict(registration=queue["registration"], journal=str(journal_path), queue_pid=journal["pid"],
                K3_preparation=bind(prep), K3_run=str(run), score_registration=plan["score_registration"],
                earlier_K4_path_failure=bind(known_failure), sources={name:bind(ROOT/"tools"/(name+".py")) for name in MODULES})


def run(output):
    output = output.resolve()
    require(output.parent == WORK and not output.exists(), "Use a fresh recovery receipt in the Goal38 score directory")
    info = inputs()
    registration = checked(info["registration"])
    journal_path = Path(info["journal"])
    run_root = Path(info["K3_run"])
    score_plan = checked(info["score_registration"])
    with state_lock(output):
        require(not output.exists(), "Preserve first recovery attempt")
        record = dict(schema=SCHEMA,pid=os.getpid(),source=bind(__file__),recorded_at=utc(),**info,
                      new_remote_actions=0,attempts={},goal_complete=False)

        def stamp(status, **updates):
            record.update(status=status,updated_at=utc(),**updates)
            write_json(output,record)
            print(json.dumps(dict(status=status,**updates)),flush=True)

        def execute(module, *args):
            checked(info["sources"][module])
            log = WORK/"K3_score_path_recovery_logs"/(module+".log")
            log.parent.mkdir(exist_ok=True)
            with log.open("x",encoding="utf8") as stream:
                attempt = dict(status="intent",started_at=utc(),log=str(log))
                record["attempts"][module] = attempt
                write_json(output,record)
                process = subprocess.Popen([str(NUMERICAL),"-B","-X","utf8","-m","tools."+module,*map(str,args)],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt.update(status="running",pid=process.pid)
                write_json(output,record)
                code = process.wait(timeout=1800)
            attempt.update(status="terminal",exit_code=code,finished_at=utc(),preserved_log=bind(log))
            write_json(output,record)
            require(code == 0,"Preserve local failure in " + module)

        try:
            stamp("waiting_for_existing_queue")
            cutoff = time.monotonic()+14*3600
            while time.monotonic() < cutoff and process_matches(info["queue_pid"],QUEUE,"--registration",registration):
                time.sleep(15)
            journal = read(journal_path)
            require(not process_matches(info["queue_pid"],QUEUE,"--registration",registration),
                    "Existing queue is still authoritative")
            require(journal["registration"] == info["registration"] and journal["terminal"][K3]["status"] == "native_artifacts_preserved"
                    and journal["attempts"]["3class-collect"]["exit_code"] == 0,
                    "Verify the exact K3 terminal and collected bank before recovery")
            checked(journal["terminal"][K3]["terminal"])
            attempt = journal["attempts"]["3class-score"]
            log = Path(attempt["log"])
            require(attempt["status"] == "terminal" and attempt["exit_code"] == 1 and log.parent == journal_path.parent
                    and "Choose a fresh descriptive work path" in log.read_text(encoding="utf8"),
                    "Repair only the demonstrated path error after the existing attempt ends")
            bank = run_root/"verified_full_01/comparison.json"
            score = WORK/"K3_full_corpus_score_02.json"
            stamp("scoring_verified_native_bank",bank=bind(bank),original_K3_failed_attempt=bind(log),
                  original_K3_score_started_at=attempt["started_at"],original_K3_score_finished_at=attempt["finished_at"])
            execute(MODULES[0],"run","--bank",bank,"--bank-sha256",sha(bank),"--registration",score_plan,
                    "--registration-sha256",info["score_registration"]["sha256"],"--output",score)
            stamp("score_saved",score=bind(score))
            flags = ("--score",score,"--score-sha256",sha(score))
            review = WORK/"K3_full_corpus_score_review_01.json"
            execute(MODULES[1],*flags,"--output",review)
            stamp("score_reviewed",review=bind(review))
            if read(bank)["readout_eligible"]:
                figures = WORK/"K3_full_corpus_figures_01"
                execute(MODULES[2],*flags,"--output",figures)
                stamp("finished",figures=bind(figures/"figures.json"))
            else:
                stamp("finished")
            return 0
        except (KeyError,OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            stamp("needs_reconciliation",error=safe_message(str(exc)))
            return 2


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(inputs()))
    else:
        raise SystemExit(run(args.output))


if __name__ == "__main__":
    main()
