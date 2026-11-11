"""Locate within-stimulus choice variability in the paired recurrence source-0 TRAIN rows."""
from argparse import ArgumentParser
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from behavioral.research.pooled_observation import endpoint_valid
from tools import score_goal38_paired_recurrence_choice as choices
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


ARMS = ("ON", "OFF", "direct_sensory_dose", "protected_reference_R3")


def disagreement(counts):
    total = int(counts.sum())
    choices.require(total >= 2, "At least two observed outcomes per stimulus")
    return 1 - float(counts @ (counts - 1)) / (total * (total - 1))


def present_in_three(counts):
    total = int(counts.sum())
    choices.require(total >= 3, "At least three actual responses required")
    return np.array([1 - comb(total - int(n), 3) / comb(total, 3) for n in counts])


def audit(review, output):
    freeze = read(review / "TRAIN_frozen.json")
    choices.require(freeze["held_outcomes_read"] is False, "Frozen ownTRAIN identity required")
    registration, native = freeze["registration"], freeze["native_bank"]
    _, _, plan = choices.inputs(choices.checked(registration), registration["sha256"],
                                choices.checked(native), native["sha256"])
    protocol = read(choices.checked(plan["protocol"]))["tasks"]
    trials = choices.checked(plan["trials"])
    primary = read(choices.checked(freeze["locks"]["choice"]))
    tasks = {}
    for task, k in ((name, int(name[0])) for name in choices.TASKS):
        fold = protocol[task]["folds"]["source"][0]
        train_ids = set(fold["train_ids"])
        human = choices.human_subset(trials, task, "source", train_ids)
        choices.require(len(human) == fold["train_rows"]
                        and choices.training_signature(human) == fold["train_signature"],
                        "Original source_0 ownTRAIN rows changed")
        responses = defaultdict(list)
        native_images = defaultdict(list)
        for row in human:
            if endpoint_valid(row, "choice"):
                key = row["source_id"], row["noise_level"], row["true_label_vision"]
                responses[key].append(row["choice_vision"])
        for row in primary["tasks"][task]["views"]:
            if row["source_id"] in train_ids:
                native_images[row["source_id"], row["noise_level"], row["label"]].append(row)
        choices.require(set(responses) == set(native_images), "OwnTRAIN image/noise identities differ")

        by_cell = defaultdict(list)
        for image, view in native_images.items():
            choices.require({row["repeat"] for row in view} == set(choices.REPEATS) and len(view) == 3,
                            "Exactly three actual ON/OFF pairs per image required")
            observed = dict(human=np.bincount(responses[image], minlength=k+2))
            for arm in ARMS:
                observed[arm] = np.zeros(k+2, dtype=int)
                for row in view:
                    y = choices.validated_response(row["outcomes"][arm], k)
                    column = y["choice"] if y["choice"] >= 0 else k + int(not y["tie"])
                    observed[arm][column] += 1
            by_cell[image[1:]].append(observed)

        def collapse(samples, arm):
            counts = [sample[arm] for sample in samples]
            return dict(pair_disagreement=float(np.mean([disagreement(c) for c in counts])),
                choice_probability=np.mean([c / c.sum() for c in counts], axis=0).tolist(),
                response_present_in_three=np.mean([present_in_three(c) for c in counts], axis=0).tolist())

        arms = ("human", *ARMS)
        cells = [dict(noise=noise, label=label, images=len(samples),
                      arms={arm:collapse(samples, arm) for arm in arms})
                 for (noise, label), samples in sorted(by_cell.items())]
        tasks[task] = dict(ownTRAIN_observations=len(human), ownTRAIN_stimuli=len(native_images), cells=cells,
            balanced_pair_disagreement={arm:float(np.mean([cell["arms"][arm]["pair_disagreement"] for cell in cells]))
                                        for arm in arms})

    return choices.artifact(output, dict(schema="goal38_paired_recurrence_ownTRAIN_repeat_variability_v1",
        status="verified", source=bind(__file__), primary_ownTRAIN=freeze["locks"]["choice"],
        native_bank=native, protocol=plan["protocol"], tasks=tasks, held_outcomes_read=False, new_fits=0,
        estimand="Mean within-image pair disagreement, with unbiased pair proportions per image. Presence in three uses "
                 "three distinct actual human participants sampled without replacement, or the three paired native paths.",
        scope="Original source_0 ownTRAIN only. Three matched physical slots on one seed. No parameter selection.",
        recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.review.resolve(), args.output.resolve()))
