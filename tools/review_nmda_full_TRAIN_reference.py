"""Replay the reference-only full-TRAIN LP, confidence starts and v29 loss."""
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
from tools.fit_nmda_full_TRAIN_reference import prepared
from tools.review_nmda_full_TRAIN_observers import verify_one
from tools.nmda_train_confirmation_api import read, bind
from tools.kaggle_parallel_vision import write_json


def review(fits, output):
    cpu, tick = time.process_time(), time.monotonic()
    fits, output = Path(fits), Path(output)
    if output.exists():
        raise FileExistsError("Preserve every independent reference review")
    ledger = read(fits / "outer_ledger.json")
    if ledger["status"] != "reference_attempt_terminal" or ledger["unfinished_workers"]:
        raise ValueError("A live reference fitter is not terminal")
    plan = read(ledger["plan"]["path"])
    if bind(ledger["plan"]["path"]) != ledger["plan"]:
        raise ValueError("Reference fit plan changed")
    reg, policy, rows, context = prepared(plan["registration"]["path"])
    if bind(plan["registration"]["path"]) != plan["registration"]:
        raise ValueError("Reference registration changed")
    attempt = ledger["attempt"]
    if attempt["cell"] != "K3_H100" or plan["cell"] != "K3_H100":
        raise ValueError("Rejected candidate must never be fitted here")
    if attempt["status"] == "TRAIN_calibration_locked":
        checked = verify_one(fits / "K3_H100", attempt["result"], context["train"], rows, context["fold"], 3)
        status = "verified_reference_objective"
    else:
        checked = dict(status="invalid_attempt_preserved_no_valid_score", attempt=attempt)
        status = "invalid_reference_no_valid_score"
    result = dict(schema="independent_full_TRAIN_reference_only_objective_review_v29", status=status,
        ledger=bind(fits / "outer_ledger.json"), registration=plan["registration"], reference=checked,
        same_420_image_R3_support=True, unchanged_choice_bias_rejection=True,
        rejected_candidates_refit=False, held_human_outcomes_used=False,
        best_replaced=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = review(a.fits, a.output)
    print(json.dumps(dict(status=r["status"])))
