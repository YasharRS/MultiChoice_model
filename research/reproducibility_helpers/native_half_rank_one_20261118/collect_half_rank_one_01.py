"""Offline half-amplitude terminal collector; all original native audits remain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import half_rank_one_support_01 as half


def collect(base_repo, deployment, inventory, output):
    from tools import collect_shared_rank_one_wang as original
    half.require(Path(base_repo).resolve() == half.APPROVED, "Exact approved numerical checkout required")
    preparation = half.read(Path(deployment).with_name("local_preparation.json"))
    study = half.read(half.checked(preparation["study"]))
    half.require(study["half_support_source"] == half.pin(half.__file__)
        and study["half_amplitude_experiment"] == half.half_spec()
        and study["first_native_comparison"]["expected_owner"] == "arminarabi", "Registered half study/source differs")
    with half.half_collector_scope(original):
        bank = original.collect(Path(base_repo), Path(deployment), Path(inventory), Path(output))
    half.require(half.read(half.checked(bank))["accepted"] is False, "A half R1 cannot declare acceptance")
    receipt = half.write_json_new(Path(output) / "half_amplitude_collection_admission.json", dict(
        schema="fixed_half_amplitude_shared_K3_collection_admission_v1", amplitude=.5,
        support_source=half.pin(half.__file__), collector_wrapper=half.pin(__file__),
        original_collector=half.pin(original.__file__), study=preparation["study"], verified_bank=bank,
        all_original_inventory_raw_physics_replay_control_seedslot_and_score_checks_completed=True,
        authoritative_terminal_status="COMPLETE", accepted=False, scientific_guards_relaxed=False,
        new_submissions=0, new_native_runs=0, native_cost_ledger_preserved=True))
    return dict(verified_bank=bank, half_amplitude_admission=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo", "deployment", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.base_repo, args.deployment, args.inventory, args.output)))


if __name__ == "__main__":
    main()
