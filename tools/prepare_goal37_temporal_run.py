"""Prepare and review a fresh native run, then link it into a fitting execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_goal37_temporal_contrast import build
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read
from tools.review_goal37_temporal_preparation import review

WORK = ROOT.parent / "work"


def prepare(registration, stamp, receipt):
    registration, receipt = Path(registration).resolve(), Path(receipt).resolve()
    if not re.fullmatch(r"\d{8}t\d{6}z", stamp):
        raise ValueError("A fresh canonical UTC timestamp is required")
    if not receipt.is_relative_to(WORK.resolve()) or receipt == WORK.resolve():
        raise ValueError("The pipeline product must be a file inside project work")
    if receipt.exists():
        raise FileExistsError("Preserve the existing preparation product")
    run = "goal37-temporal-contrast-" + stamp
    work = WORK / "kaggle_parallel_vision" / run
    target = ROOT / "dist/kaggle_parallel_vision" / run
    if work.exists() or target.exists():
        raise FileExistsError("An existing or partial native run requires a fresh timestamp")
    build(stamp, registration, accounts=3)
    preparation = work / "preparation.json"
    prepared = read(preparation)
    report = work / "secondary_offline_input_review_01.json"
    checked = review(preparation, report)
    if checked["status"] != "verified_not_submitted" or checked["all_not_submitted"] is not True:
        raise ValueError("The preparation product requires a fresh unsubmitted input review")
    value = dict(
        schema="goal37_temporal_preparation_product_v1", status="prepared_and_reviewed",
        recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration),
        preparation=bind(preparation), independent_review=bind(report),
        jobs_manifest=prepared["jobs_manifest"], prepared_state=prepared["state"],
        canonical_native_work=str(work), new_native_paths=prepared["new_native_paths"],
        source_uploads=0, new_remote_submissions=0, held_human_outcomes_read=False,
        goal_complete=False, source=bind(__file__))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, value)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.registration, args.stamp, args.receipt)
    print(result["status"] + " " + str(args.receipt.resolve()))
