"""Validate parallel Wang TRAIN receipt admission without fitting or dispatch."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tools.advance_wang_accuracy_dt import R1, TRAIN_PHASES, append_reviews, archive_study, sequences
from tools.propose_final_wang_fit import bind, checked, require
from tools.sized_wang_hosted_entry import verify_rows


def validate(preflight, deployment, review_pins):
    """Use the active optimizer's native-only review catalog for admission."""
    _, registration, _, base, plan_pin, plan, target = archive_study(preflight, deployment)
    require(review_pins and all(bind(pin["path"]) == pin for pin in review_pins),
            "A reviewed native archive changed before admission")
    for pin in review_pins:
        report = checked(pin)
        require(all(checked(bank)["phase"] in TRAIN_PHASES.values() for bank in report["banks"]),
                "Parallel admission cannot receive a bank with held stimuli")
    catalog, _ = append_reviews([pin["path"] for pin in review_pins],
                                registration, target["task"], base, plan_pin, plan)
    streams = {(row["repeat"], row["index"]): (row, seed)
               for seed, row in sequences(plan, "train_full", R1)}
    for _, bank in catalog.values():
        if bank["phase"] == "train_full" and bank["repeat_ids"] == R1 and bank["endpoints"]:
            rows = verify_rows(checked(bank["endpoints"]), streams, base["geometry"], R1)
            require(all(row["native_protocol_sha256"] == bank["protocol_sha256"] for row in rows),
                    "A full TRAIN endpoint does not match the verified protocol")
    require(all(bind(pin["path"]) == pin for pin in review_pins),
            "A reviewed native archive changed during admission")
    statuses = [bank["status"] for _, bank in catalog.values()]
    return dict(schema="wang500_parallel_train_admission_validation_v1", task=target["task"],
                registration=registration, catalog_banks=len(catalog),
                native_control_ineligible_banks=statuses.count("native_controls_ineligible"),
                behavioral_scores_used=False, raw_human_outcomes_used=False, held_outcomes_used=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--review", nargs=2, metavar=("PATH", "SHA256"), action="append", required=True)
    args = parser.parse_args()
    pins = [dict(path=path, sha256=expected) for path, expected in args.review]
    result = validate(args.preflight, args.deployment, pins)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
