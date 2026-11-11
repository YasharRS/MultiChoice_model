"""Recount the preregistered recurrence attribution on the available K4 source_0 TRAIN subset."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from behavioral.pilot.observation import balanced_weights, choice_matrix
from tools.collect_goal38_paired_recurrence import arrays, response_rows
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.replay_goal38_fixed_reporting_repeats import rows
from tools.score_goal38_descriptive_native import choice_only
from tools.validate_goal38_reporting_folds import checked, require


TASK = "4class"
K = 4
BIN_TICKS = np.diff(np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64))


def direct_response(rates):
    require(rates.shape == (30, K) and np.isfinite(rates).all() and np.min(rates) >= 0,
            "Expected finite physical Hz rates")
    dose = BIN_TICKS @ rates
    top = np.partition(dose, -2)[-2:]
    timeout = bool(top[1] == 0)
    tie = bool(not timeout and top[1] == top[0])
    return dict(choice=-1 if tie or timeout else int(dose.argmax()), tie=tie, timeout=timeout)


def target_for_sources(path, sources):
    retained = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != TASK or row["source_id"] not in sources:
                continue
            require(row["valid_choice"] in ("True", "False"), "Original choice flags are required")
            retained.append(dict(subject_id=row["subject_id"], source_id=row["source_id"],
                noise_level=float(row["noise_level"]), true_label_vision=int(row["true_label_vision"]),
                valid_choice=row["valid_choice"] == "True",
                choice_vision=int(row["choice_vision"]) if row["choice_vision"] != "" else -1))
    require(len(retained) == 4000 and len({r["subject_id"] for r in retained}) == 20
            and len({(r["subject_id"], r["source_id"], r["noise_level"]) for r in retained}) == 4000,
            "Preserve every original subject/source/noise observation in the TRAIN subset")
    groups, matrix = choice_matrix(retained, K, True, balanced_weights(retained, True))
    return SimpleNamespace(k=K, groups=groups, matrix=matrix)


def metrics(target, values):
    groups, matrix = choice_matrix(values, K, False, balanced_weights(values, False))
    require(groups == target.groups, "Missing source/noise classes in the paired comparison")
    out = choice_only(target, matrix)
    cells = []
    for (noise, label), human, model in zip(groups, target.matrix, matrix, strict=True):
        cells.append(dict(noise=noise, label=label, human_correct=float(human[label]),
                          model_correct=float(model[label]), human=human.tolist(), model=model.tolist()))
    return dict(metrics=out, cells=cells)


def analyze(registration_path, output):
    reg = read(registration_path)
    require(reg["schema"] == "goal38_paired_recurrence_behavioral_review_registration_v1"
            and reg["human_outcomes_opened"] is False, "Registered readout required")
    preparation = read(checked(reg["preparation"]))
    local = read(checked(preparation["tasks"][TASK]["pair_map"]))
    source_fold = read(checked(reg["protocol"]))["tasks"][TASK]["folds"]["source"][0]
    available = [p for p in local["pairs"] if "reused_OFF" in p]
    sources = {p["source_id"] for p in available}
    require(len(available) == 600 and len(sources) == 40 and sources <= set(source_fold["train_ids"])
            and sources.isdisjoint(source_fold["validation_ids"]), "Only the preselected source_0 TRAIN reuse")
    by_image = defaultdict(set)
    for pair in available:
        by_image[pair["index"]].add(pair["repeat"])
    require(len(by_image) == 200 and all(repeats == {0, 1, 2} for repeats in by_image.values()),
            "Every selected image needs three actual repeat pairs")

    @lru_cache(maxsize=6)
    def archive(path, sha256):
        raw = arrays(checked(dict(path=path, sha256=sha256)))
        return raw["input_evidence"] * float(raw["gain_hz"]), response_rows(raw, K)

    protected = {(r["index"], r["repeat"]): r for r in rows(local["original_endpoint"]) if r["index"] in by_image
                 and r["repeat"] in by_image[r["index"]]}
    outcomes = {arm: [] for arm in ("ON", "OFF", "direct_dose", "protected_R3")}
    disagreements = []
    for pair in sorted(available, key=lambda p: (p["original_ON_activity"]["path"], p["index"], p["repeat"])):
        orig, reuse = pair["original_ON"], pair["reused_OFF"]
        disabled = reuse["physical_path"]
        require(orig["seed"] == disabled["seed"] and orig["slot"] == disabled["slot"], "Exact random-stream pairing required")
        slot = orig["slot"]
        with_on, on_responses = archive(**pair["original_ON_activity"])
        with_off, off_responses = archive(**reuse["activity"])
        np.testing.assert_array_equal(with_on[slot], with_off[slot])
        index, repeat = pair["index"], pair["repeat"]
        original = protected[index, repeat]
        require(original["physical_native_path"] == orig and all(original[key] == pair[key] for key in
                ("source_id", "noise_level", "label")), "Protected reference and paired stimulus differ")
        base = {key: pair[key] for key in ("source_id", "noise_level", "label", "index", "repeat")}
        options = dict(ON=on_responses[slot], OFF=off_responses[slot], direct_dose=direct_response(with_on[slot]),
                       protected_R3={key: original[key] for key in ("choice", "tie", "timeout")})
        for arm, response in options.items():
            outcomes[arm].append(dict(base, **response))
        disagreements.append(dict(noise_level=pair["noise_level"], changed=options["ON"] != options["OFF"]))
    require(len(protected) == 600 and all(r["repeat"] in (0, 1, 2) for r in outcomes["ON"]),
            "Reference coverage differs")
    # Human outcomes are first used here, after all archived inputs and fixed choice rules are verified.
    target = target_for_sources(checked(reg["original_trial_file_identity"]), sources)
    change_by_noise = {str(noise): sum(r["changed"] for r in disagreements if r["noise_level"] == noise)
                       for noise in sorted({r["noise_level"] for r in disagreements})}
    payload = dict(schema="goal38_cached_k4_paired_R3_TRAIN_diagnostic_v1", status="verified_fixed_clock_on_ownTRAIN_subset",
                   source=bind(__file__), registration=bind(registration_path), pair_map=preparation["tasks"][TASK]["pair_map"],
                   native_image_pairs=600, source_images=40, noisy_stimuli=200, human_observations=4000,
                   folds="4class source_0 ownTRAIN subset", changed_choices_or_rejections=sum(change_by_noise.values()),
                   changed_by_noise=change_by_noise, outcomes={arm: metrics(target, data) for arm, data in outcomes.items()},
                   held_outcomes_scored=False, new_native_paths=0, new_fits=0, incumbent_promoted=False, recorded_at=now())
    return save_new(output, payload)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(analyze(args.registration, args.output))
