"""Bridge a reproducible preparation receipt to the existing native controller."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.protected_kinetic_api import bind, read
from tools.kaggle_parallel_vision import write_json
from tools.run_goal37_temporal import checked, run


def execute(receipt, output):
    receipt, output = Path(receipt).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve every native stage result")
    if not output.is_relative_to(ROOT.parent / "work"):
        raise ValueError("Stage result must stay in project work")
    value = read(receipt)
    if value.get("schema") != "goal37_temporal_preparation_product_v1" or value.get("status") != "prepared_and_reviewed":
        raise ValueError("Complete reviewed preparation receipt required")
    checked(value["independent_review"])
    preparation = checked(value["preparation"])
    prepared = read(preparation)
    if value["jobs_manifest"] != prepared["jobs_manifest"] or value["registration"] != prepared["registration"]:
        raise ValueError("Preparation receipt refers to another registered input")
    code = run(preparation)
    state = Path(read(preparation)["state"]["path"])
    controller = state.parent / "goal37_temporal_controller.json"
    current = read(controller)
    result = dict(schema="reproducible_temporal_native_stage_result_v1", preparation_receipt=bind(receipt),
                  controller=bind(controller), status=current["status"], exit_code=code,
                  updated_at=datetime.now(timezone.utc).isoformat(), goal_complete=False)
    for key in ("native_bank", "choice_review", "observer_review"):
        if key in current:
            checked(current[key])
            result[key] = current[key]
    write_json(output, result)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(execute(args.receipt, args.output))
