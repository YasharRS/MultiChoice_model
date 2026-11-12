"""Check the limits of two reporting controls from already verified native archives."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research import accumulated_readout as accumulation
from behavioral.research.control_eligibility import preferred_response
from tools import collect_goal43_t11_recurrence as collector
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = collector.OUT
T11_BANK = "3062ef20621fbb1041017974713a1e3b6384043486c97450a1e5d1355c562e99"
W0_AGGREGATE = "27b7741e40aed100a472e0677980e7112ac79bcbc9454614c94828d25d4381b8"
W0_FOCAL = "dcecdd20c6563c67ef29857c1512b633a801c7dd38435ec22722bdab6af40341"
W0_LAPSE = "0f48cc3c954f02b1b0835824fa826cb538490f347d69719ec78856262c4089dd"


def archived(path, digest):
    ref = bind(path)
    require(ref["sha256"] == digest, f"Archived report differs: {path.name}")
    return ref, read(checked(ref))


def shared_t11_boundary():
    ref, bank = archived(OUT / "t11_native_recurrence_bank_01.json", T11_BANK)
    require(bank["status"] == "verified_exact_paired_t11_bank" and bank["paths"] == 420
            and bank["verified_files"] == 616 and bank["native_nominal_gates_passed"]
            and not bank["held_outcomes_opened"], "Exact terminal bank required")
    inventory, _ = collector.original_inventory()
    reference, _, _, _ = collector.original_batch(inventory, 4)
    outcomes = []
    for gpu in bank["nominal"]:
        proofs = {arm: {k: (gpu["batches"][f"ON_{k}"]["execution"] if arm == "ON"
                            else gpu["batches"][f"OFF_{k}"])["raw"] for k in (3, 4)}
                  for arm in ("ON", "OFF")}
        raw = {arm: {k: collector.arrays(checked(file)) for k, file in items.items()}
               for arm, items in proofs.items()}
        data = {arm: {k: accumulation.accumulate(item["pool_counts"], item["time_ms"])
                      for k, item in records.items()} for arm, records in raw.items()}
        lower = {arm: accumulation.background_boundary(records[3], collector.EPOCH) for arm, records in data.items()}
        require(all(gpu["nominal"][arm]["boundary"] == lower[arm] for arm in lower), "Blank boundary differs")
        minimum = max(lower.values())
        arms = {}
        for arm, records in data.items():
            blank = accumulation.decide(records[3], collector.EPOCH, minimum)
            preferred = accumulation.decide(records[4], collector.EPOCH, minimum)
            choices = preferred[:, 0].astype(np.int64)
            strength = records[4].strength[:, accumulation.eligible_times(records[4], collector.EPOCH)]
            pref_mask = [row["control"] == "preferred" for row in reference["items"]]
            arms[arm] = dict(blank_unique=int(np.count_nonzero(blank[:, 0] >= 0)),
                preferred=preferred_response(reference["items"], choices, 3),
                maximum_preferred_sustained_strength=float(strength[pref_mask].max()))
        require(arms["ON"]["blank_unique"] <= 1 and arms["ON"]["preferred"]["eligible"]
                and arms["OFF"]["maximum_preferred_sustained_strength"] <= minimum,
                "A shared threshold cannot be ruled out by this proof")
        outcomes.append(dict(gpu=gpu["device"], blank_minimum=lower, common_bound=minimum,
                             results=arms, raw_archives=proofs))
    require(len(outcomes) == 2, "Both physical GPU replays required")
    return dict(bank=ref, results=outcomes, shared_blank_and_preference_boundary_exists=False,
                interpretation="Below the shared minimum at least one arm fails the blank guard. At or above it "
                               "OFF preferred trajectories never cross. The separately calibrated accumulated "
                               "comparison concerns the circuit plus readout. The fixed reader uses one rule.")


def constant_w0_prior():
    aggregate_ref, aggregate = archived(OUT.parent / "pooled_human_fit_20261112_v39/k4_aggregate_support_01.json",
                                        W0_AGGREGATE)
    focal_ref, focal = archived(OUT.parent / "pooled_human_fit_20261112_v41/k4_focal_native_rivals_01.json", W0_FOCAL)
    lapse_ref, lapse = archived(OUT.parent / "pooled_human_fit_20261112_v40/k4_class_blind_history_01.json", W0_LAPSE)
    require(not any(report["held_outcomes_read"] for report in (aggregate, focal, lapse)),
            "Use prior ownTRAIN aggregates only")
    car, = [row for row in aggregate["cells"] if row["label"] == 0 and row["noise"] == .68]
    human_car = car["correct_human_mass"]
    require(car["correct_interval"][1] < human_car, "Cannot infer the direction of protected accuracy error")
    w0_car = human_car - car["observed_accuracy_error"]
    reciprocal = [focal["focal"][name] for name in ("cup_to_pear", "pear_to_cup")]
    require(all(row["reciprocal_choices"] == 0 and row["published_human_observations"] == 560
                for row in reciprocal), "Original reciprocal supports differ")
    human_sum = sum(row["published_human_reciprocal_choices"] / row["published_human_observations"]
                    for row in reciprocal)
    maximum = 1. - w0_car
    raw, matched = (lapse["result"][key] for key in ("raw_protected_W0", "matched_no_history"))
    require(raw["tie_fraction"] == matched["tie_fraction"] and raw["timeout_fraction"] == matched["timeout_fraction"]
            and raw["class_noise_accuracy_mae"] < matched["class_noise_accuracy_mae"] and maximum < human_sum,
            "Uniform-lapse or constant-prior limitation not demonstrated")
    return dict(aggregate=aggregate_ref, focal=focal_ref, matched_lapse=lapse_ref,
                car68_human_accuracy=human_car, car68_W0_accuracy=w0_car,
                minimum_car_mass_of_constant_prior=w0_car,
                upper_bound_sum_cup_pear_reciprocal_shares=maximum, human_sum_reciprocal_shares=human_sum,
                uniform_lapse_accuracy_mae_before=raw["class_noise_accuracy_mae"],
                uniform_lapse_accuracy_mae_after=matched["class_noise_accuracy_mae"],
                interpretation="A fixed positive mixture with a single stimulus-independent replacement choice "
                               "distribution needs at least the protected car mass to avoid worsening easy-car "
                               "accuracy. Its remaining mass bounds both reciprocal shares when their W0 support "
                               "is zero. This is a limit for the report mixture, without claims about new dynamics.")


def run(output):
    start, wall = process_time(), perf_counter()
    require(output.resolve().parent == OUT.resolve(), "Use the original Goal43 output directory")
    return save_new(output, dict(schema="goal43_archived_reporting_control_limits_v1",
        status="verified_archived_control_limits", t11_common_boundary=shared_t11_boundary(),
        W0_constant_prior=constant_w0_prior(), source=bind(__file__), new_native_paths=0,
        new_behavioral_fits=0, raw_human_rows_opened=False, held_outcomes_opened=False,
        human_fit_accepted=False, process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
