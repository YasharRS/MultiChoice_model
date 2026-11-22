"""Read-only continuation gate for the registered active filtered-fit policy.

No model run, proposal, acceptance-file mutation or GPU submission occurs.
Legacy sealed controllers remain archival methods; future continuation must
consult this gate and pin its active policy before preparing a fresh stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.active_filtered_fit_policy import (INPUT_SCHEMA, evaluate_input,
    evaluate_verified, load_current_policy, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-pointer", type=Path, help="Defaults to research/CURRENT_FILTERED_NATIVE_WANG_GOAL.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="Pinned final-evidence, qualified-round and declared-budget manifest")
    group.add_argument("--selected-current", type=Path, help="Read existing selected aggregate R1 means; can never qualify as verified R10")
    parser.add_argument("--output", type=Path, help="Optional fresh JSON output; existing files are never overwritten")
    args = parser.parse_args()
    try:
        policy = load_current_policy(ROOT, args.policy_pointer)
        if args.selected_current:
            old = json.loads(args.selected_current.read_text(encoding="utf-8-sig"))
            tasks = {name:dict(repeat_ids=task.get("repeat_ids", []), images=task.get("images"),
                complete_coverage=False, verified_native_proof=False,
                metrics=dict(accuracy_mae=task["MAE"][0]/100, DT_mean_mae_s=task["MAE"][1]/1000),
                source_pins=dict(selected_aggregate=pin(args.selected_current)))
                for name, task in old["tasks"].items()}
            result = evaluate_verified(policy, tasks)
            result["selected_current_diagnostic_only"] = True
        else:
            manifest = json.loads(args.input.read_text(encoding="utf-8-sig")) if args.input else dict(schema=INPUT_SCHEMA)
            result = evaluate_input(policy, manifest)
        result["evaluator_source"] = pin(__file__)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(json.dumps(dict(status="invalid_policy_or_evidence", accepted=False, stop_search=False,
            error=str(error), new_native_runs=0, remote_submissions=0), ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
