"""One fresh full-support reference reporter to anchor the next ownTRAIN BO.

This does not refit/promote the rejected NMDA75 point. A reference loss on the
same 420-image support is needed before proposing a new native parameter point.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.nmda_train_confirmation_api import read, bind, sha
from tools.screen_nmda_full_TRAIN_choices import inputs
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json
from behavioral.research.nmda_charge_reporting import calibrate


def prepared(registration):
    reg = read(registration)
    for name, digest in reg["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Registered reference-fit source changed: " + name)
    for name in ("choice_review", "closed_result", "prior_costs"):
        spec = reg[name]
        if bind(spec["path"]) != spec:
            raise ValueError("Bound prior result/cost changed")
    proof = read(reg["choice_review"]["path"])
    closed = read(reg["closed_result"]["path"])
    if (proof["status"] != "verified" or proof["qualified"] != 0
            or closed["status"] != "verified_choice_improvement_bias_guard_failed"
            or closed["new_DT_RT_confidence_fits"] != 0):
        raise ValueError("Preserved negative full-TRAIN decision required")
    policy, bank, cells, rows, contexts = inputs(reg["original_policy"]["path"], reg["native_bank"]["path"])
    if bind(reg["original_policy"]["path"]) != reg["original_policy"] or bind(reg["native_bank"]["path"]) != reg["native_bank"]:
        raise ValueError("Original policy or native bank changed")
    if (reg["fit_cells"] != ["K3_H100"] or reg["rejected_candidates_refit"]
            or reg["new_native_paths"] != 0 or reg["primary_confidence"] != "M1"):
        raise ValueError("Reference-only registration changed")
    entry = cells["K3_H100"]["entry"]
    if (not entry["readout_eligible"] or entry["candidate"]["mapping_sha256"] != reg["mapping_sha256"]
            or entry["candidate"]["circuit"]["tau_nmda_ms"] != 100.):
        raise ValueError("Wrong fixed full-support reference identity")
    return reg, policy, rows["K3_H100"], contexts["3class"]


def run(registration):
    cpu, tick = time.process_time(), time.monotonic()
    reg, policy, rows, context = prepared(registration)
    out = Path(reg["output"])
    if out.exists():
        raise FileExistsError("Inspect an existing fit/process; never duplicate")
    out.mkdir(parents=True)
    plan = dict(schema="full_TRAIN_reference_only_reporter_plan_v29", registration=bind(registration),
        cell="K3_H100", source_sha256=reg["source_sha256"], ownTRAIN_signature=context["pilot_TRAIN_signature"],
        native_paths=len(rows), human_rows=len(context["train"]), raw_human_uploaded=False,
        same_original_M1_and_mean_time_freedom=True, rejected_candidates_refit=False,
        output=str(out), prior_costs=reg["prior_costs"], human_fit_accepted=False, goal_complete=False)
    write_json(out / "plan.json", plan)
    progress_path = out / "progress.json"
    def progress(value):
        if time.monotonic() - tick > policy["worker_watchdog_seconds"]:
            raise TimeoutError("Reference reporter operational watchdog")
        value = dict(value, cell="K3_H100", pid=os.getpid(), elapsed_seconds=time.monotonic()-tick,
            new_candidate_fit=False, human_fit_accepted=False)
        write_json(progress_path, value)
        print("FULL_TRAIN_REFERENCE " + json.dumps(value), flush=True)
    progress(dict(phase="reference_worker_started", status="running"))
    with reserve(ROOT.parent / "work/cpu_fit_slots", timeout=60):
        result = calibrate(context["train"], rows, 3, context["fold"], out / "K3_H100",
            policy["attempt_watchdogs_seconds"], progress)
    ledger = dict(schema="full_TRAIN_reference_only_reporter_ledger_v29", status="reference_attempt_terminal",
        plan=bind(out / "plan.json"), attempt=dict(cell="K3_H100", result=bind(out / "K3_H100/TRAIN_result.json"),
            status=result["status"], actual_process_seconds=result["actual_process_seconds"]),
        unfinished_workers=[], previous=reg["prior_costs"], all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        rejected_candidates_refit=False, held_human_outcomes_used=False, native_choices_fitted=False,
        best_replaced=False, human_fit_accepted=False, goal_complete=False)
    write_json(out / "outer_ledger.json", ledger)
    progress(dict(phase="reference_attempt_terminal", status=result["status"], ledger=bind(out / "outer_ledger.json")))
    return ledger


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registration", type=Path, required=True)
    a = p.parse_args()
    r = run(a.registration)
    print(json.dumps(dict(status=r["status"], attempt_status=r["attempt"]["status"])))
