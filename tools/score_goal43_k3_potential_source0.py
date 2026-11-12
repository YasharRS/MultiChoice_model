"""Screen paired exact t11 Conv3 cues with the original ownTRAIN source profiles."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal42_k3_conv2_increment as original
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


ROOT = Path(__file__).resolve().parents[1]
OUT = original.WORK / "pooled_human_fit_20261112_v43"
DESIGN_SHA = "8385b3b6e700bb67cbfcd6af2737ff19b2ade1c8b30177acade9e00fa4c32aaa"
CANARY_SHA = "150129317a7919f9653ba30408d14750255a8cff03c83c302f50bc9ec5470d6b"
SCHEMA = "goal43_K3_t11_early_potential_ownTRAIN_v1"
BANK_SCHEMA = "goal43_K3_t11_early_potential_source0_independent_review_v1"


def fresh(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and path.suffix == ".json" and not path.exists(),
            "Use a new exact Goal43 score path")
    return path


def plan():
    design = original.fixed(ROOT / "research/GOAL43_K3_PRETHRESHOLD_20261112.json", DESIGN_SHA)
    canary = original.fixed(original.WORK / "kaggle_parallel_vision/goal43-k3-potential-canary-20261112t083547z"
                            / "independent_terminal_review_01.json", CANARY_SHA)
    proof = read(checked(canary))
    require(proof["status"] == "verified_exact_target_free_K3_canary" and proof["exact_parity_rows"] == 7
            and proof["focal_indices"] == [64, 84] and proof["variation"]["focal_nonflat"]
            and not proof["human_outcomes_opened"] and not proof["held_outcomes_opened"],
            "Require exact canary replay and focal availability")
    return dict(schema=SCHEMA, status="locked_before_full_CUDA_cues_and_ownTRAIN_scoring",
        design=design, canary_review=canary, inputs=original.inputs(),
        sources=[bind(__file__), *original.sources()],
        hypothesis="The fixed early subthreshold cue adds reproducible image-specific wrong-option information "
                   "beyond the exact frozen Conv3 representation and same-run early first events.",
        design_details="Keep the original fixed ridge1 and its equally weighted normalized two-block kernels. "
                       "Repeat the same frozen Conv3 base with either 400-channel early voltage or matched early "
                       "first events. Each contrast uses identical ownTRAIN source profiles, masks and 499 shuffles.",
        acceptance="All original K3 pooled, each-group, easy-noise, difficulty and Cow92 controls remain. "
                   "Also require positive pooled and each-group gains, nonworse easy/difficulty and better "
                   "focal wrong Brier and conditional Dog error against matched early spikes, with paired tail ≤.05.",
        voltage_used_as_native_input=False, human_targets_opened=False, held_outcomes_allowed=False)


def paired_scores(base, cues, hz, shuffled_targets, labels, noise, cells, inner):
    candidate = original.CANDIDATE
    predictions = {name: original.predictions(base, cues[:, i], hz, shuffled_targets, labels, cells, inner)
                   for i, name in enumerate(("voltage", "spike"))}
    for name in set(predictions["voltage"]) - {candidate}:
        np.testing.assert_array_equal(predictions["voltage"][name], predictions["spike"][name])
    voltage, primary, guards = original.evaluate(predictions["voltage"], shuffled_targets, labels, noise, cells, inner)
    spike, _, _ = original.evaluate(predictions["spike"], shuffled_targets, labels, noise, cells, inner)
    test, matched = voltage.pop(candidate), spike[candidate]
    _, loss_v, wrong = original.probe.losses(predictions["voltage"][candidate], shuffled_targets, labels)
    _, loss_s, _ = original.probe.losses(predictions["spike"][candidate], shuffled_targets, labels)
    gains = (loss_s - loss_v).sum(axis=1) / wrong.sum(axis=1)
    tail = float((1 + np.count_nonzero(gains[1:] >= gains[0])) / len(gains))
    tolerance = original.TOLERANCE
    guards.update(
        matched_spike_wrong_gains=test["pooled"]["wrong_alternative"] < matched["pooled"]["wrong_alternative"]
            and all(a["wrong_alternative"] < b["wrong_alternative"]
                    for a, b in zip(test["folds"], matched["folds"], strict=True)),
        matched_spike_paired_tail=tail <= .05,
        matched_spike_difficulty_and_easy_nonworse=test["pooled"]["difficulty"] <= matched["pooled"]["difficulty"] + tolerance
            and all(test["easy"][level][metric] is not None and matched["easy"][level][metric] is not None
                    and test["easy"][level][metric] <= matched["easy"][level][metric] + tolerance
                    for level in test["easy"] for metric in original.probe.COMPONENTS),
        matched_spike_focal_gain=all(test["focal"][metric] < matched["focal"][metric]
                                    for metric in ("wrong_alternative", "dog_absolute_error")),
    )
    voltage.update(raw_Conv3_plus_early_voltage=test, raw_Conv3_plus_matched_early_spikes=matched)
    primary.update(paired_gain_vs_matched_spikes=float(gains[0]), matched_spike_shuffle_tail=tail,
                   matched_spike_shuffle_gain_95th=float(np.quantile(gains[1:], .95)))
    return voltage, primary, guards


def run(registration, digest, bank, bank_digest, output):
    cpu, wall = process_time(), perf_counter()
    output = fresh(output)
    lock_ref = original.fixed(registration, digest)
    lock = read(checked(lock_ref))
    require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(), "Locked score source differs")
    bank_ref = original.fixed(bank, bank_digest)
    bank = read(checked(bank_ref))
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified_exact_target_free_K3_source0_bank"
            and bank["exact_parity_rows"] == 420 and bank["cue_replay_rows"] == 7
            and bank["canary_review"] == lock["canary_review"] and bank["protected_checkpoint"] == original.CHECKPOINT
            and not bank["human_outcomes_opened"] and not bank["held_outcomes_opened"]
            and bank["new_native_paths"] == 0, "Independent exact 420-image bank required")
    refs = lock["inputs"]
    with original.reserve(original.WORK / "cpu_fit_slots", timeout=60), original.threadpool_limits(limits=1):
        samples, ids, folds = original.scope_metadata(refs)
        labels, noise, cells, groups, shuffled = original.group_rows(samples, ids)
        np.testing.assert_array_equal(np.bincount(cells), np.full(15, 28))
        hz, lengths = original.baseline_features(refs["frozen_t11_rates"], samples, ids)
        raw, _ = original.raw_conv3(refs["frozen_raw_Conv3"], samples, ids, lengths)
        with np.load(checked(bank["qualified_cue_bank"]), allow_pickle=False) as features:
            np.testing.assert_array_equal(features["ids"], ids)
            cues = features["early_cues"]
        require(cues.shape == (420, 2, 400) and cues.dtype == np.float64 and np.isfinite(cues).all()
                and np.all((0. <= cues) & (cues <= 1.)), "Invalid exact paired cue values")
        receipt = save_new(fresh(output.with_name(output.stem + "_pretarget.json")),
            dict(registration=lock_ref, bank=bank_ref, human_targets_opened=False, held_outcomes_opened=False,
                 feature_hashes={name: original.seal_array(data) for name, data in
                                 dict(cues=cues, raw_Conv3=raw, t11_Hz=hz, indices=ids,
                                      source_folds=groups, shuffled_profiles=shuffled).items()}, recorded_at=now()))
        target = original.own_train_targets(refs["sealed_ownTRAIN_counts"], ids, groups, folds)[shuffled]
        scores, primary, guards = paired_scores(raw, cues, hz, target, labels, noise, cells, groups)
    return save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_cue_screen",
        registration=lock_ref, pretarget=receipt, bank=bank_ref, scores=scores, primary=primary, protections=guards,
        qualifies_separate_spike_compatible_connector_probe=all(guards.values()), ownTRAIN_images=420,
        ownTRAIN_observations=8400, raw_subject_rows_opened=False, held_outcomes_opened=False,
        new_native_paths=0, model_promoted=False, human_fit_accepted=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register, execute = sub.add_parser("register"), sub.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    for field in ("registration", "bank"):
        execute.add_argument("--" + field, type=Path, required=True)
    for field in ("digest", "bank-digest"):
        execute.add_argument("--" + field, required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(save_new(fresh(args["output"]), dict(**plan(), recorded_at=now())))
    else:
        print(run(**args))
