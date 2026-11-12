"""Finalize the preserved exact t11 comparison with an independent archived ON check."""

from argparse import ArgumentParser
from pathlib import Path

from tools import collect_goal43_t11_recurrence as collector
from tools import score_goal43_t11_recurrence as scorer
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now, state_lock
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = collector.OUT
ARCHIVE_SHA = "706afff08cedf0cd1586c2dcd41e746faaf448f873de8cdf74fa33ad1c36daed"
RUN = "goal43-k3-t11-recurrence-20261112t074415z"


def verify_on(archived, paired):
    """Match each native ON result to the pre-existing target-free archive audit."""
    require(archived["status"] == "verified_all_archived_ON_readouts"
            and paired["status"] == "verified_exact_paired_t11_bank"
            and paired["native_nominal_gates_passed"]
            and not archived["human_outcomes_opened"] and not archived["held_outcomes_opened"]
            and not paired["human_targets_opened"] and not paired["held_outcomes_opened"],
            "Expected target-free archived ON and paired native banks")
    archived_lock = read(checked(archived["registration"]))
    require(archived_lock["status"] == "locked_before_protected_ON_decode"
            and not archived_lock["human_outcomes_allowed"] and not archived_lock["held_outcomes_allowed"]
            and archived["original_inventory"] == archived_lock["original_inventory"] == paired["original_inventory"]
            and archived_lock["scoring_registration"] == paired["scoring_registration"],
            "Original archive or scoring registration identity differs")
    nominal = paired["nominal"]
    require(len(nominal) == 2 and {item["device"] for item in nominal} == {0, 1}
            and all(item["nominal"]["ON"]["boundary"] == archived["original_blank_boundary"]
                    for item in nominal), "Archived ON nominal boundary differs")
    old = {row["index"]: row for row in archived["rows"]}
    new = {row["index"]: row for row in paired["rows"]}
    require(len(old) == len(archived["rows"]) == archived["owned_rows"] == 420
            and len(new) == len(paired["rows"]) == paired["paths"] == 420
            and old.keys() == new.keys(), "Archived ON image coverage differs")
    fields = ("slot", "label", "noise", "batch", "fixed", "accumulated")
    native_fields = ("slot", "label", "noise", "original_batch", "fixed_ON", "accumulated_ON")
    for index, archived_row in old.items():
        require(tuple(archived_row[key] for key in fields)
                == tuple(new[index][key] for key in native_fields),
                f"Archived ON physical identity or readout differs for image {index}")


def finalize(jobs):
    job, _, state, _ = collector.launcher.context(jobs.resolve(strict=True))
    ctrl = read(state.parent / "t11_recurrence_controller.json")
    require(state.parent.name == RUN and ctrl["phase"] == "preserved_terminal"
            and ctrl["status"] == "COMPLETE" and ctrl["proof_error"] is None
            and ctrl["version"] == 1 and ctrl["ref"] == job["kernel_slug"],
            "Wait for exact v1 completion and a complete artifact backup")
    terminal = checked(ctrl["terminal_deployment"])
    inventory = checked(ctrl["inventory"])
    require(terminal == state.parent / "terminal_deployment_01.json"
            and inventory == state.parent / "artifact_inventory" / (job["job"] + ".json"),
            "Controller terminal snapshot or inventory differs")
    archived_ref = bind(OUT / "t11_archived_ON_readouts_01.json")
    require(archived_ref["sha256"] == ARCHIVE_SHA, "Archived ON audit bytes differ")
    archived = read(checked(archived_ref))
    scoring = OUT / "t11_native_scoring_registration_01.json"
    bank_path = OUT / "t11_native_recurrence_bank_01.json"
    proof_path = OUT / "t11_native_recurrence_ON_parity_01.json"
    score_path = OUT / "t11_native_recurrence_score_01.json"
    with state_lock(OUT / "t11_native_recurrence_finalize_01.json"):
        require(not any(path.exists() for path in (bank_path, proof_path, score_path,
                    score_path.with_name(score_path.stem + "_pretarget.json"))),
                "An existing comparison stage requires review before continuing")
        bank_ref = collector.collect(jobs, scoring, bank_path)
        bank = read(checked(bank_ref))
        if bank["status"] == "verified_nominal_stop_no_images":
            return dict(status=bank["status"], bank=bank_ref)
        verify_on(archived, bank)
        proof = save_new(proof_path, dict(schema="goal43_t11_native_ON_archive_parity_v1",
            status="verified_pre_target_exact_ON_parity", rows=420,
            ON_boundary=archived["original_blank_boundary"], archive=archived_ref,
            native=bank_ref, source=bind(__file__), human_targets_opened=False,
            held_outcomes_opened=False, recorded_at=now()))
        score = scorer.run(scoring, collector.launcher.SCORING_SHA, bank_path, bank_ref["sha256"], score_path)
        return dict(status="verified_ownTRAIN_mechanism_choice_comparison", bank=bank_ref, ON_parity=proof, score=score)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    print(finalize(parser.parse_args().jobs))
