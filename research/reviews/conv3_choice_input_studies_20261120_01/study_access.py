"""Portable access to the archived Conv3 readouts; NumPy only, no Wang run.

This file lives beside study_index.json after publication. Existing historical
reports retain their original absolute paths; this helper uses package-relative
paths and requires neither that Windows workspace nor individual human trials.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ("3class", "4class")
VARIANTS = ("weighted_softmax_zero_bias", "pure_pearson", "weighted_pearson_same_support",
            "pure_softmax_primary", "pure_softmax_highest_r", "weighted_bias_joint_CE")


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def aggregate_data(task):
    if task not in TASKS:
        raise ValueError("Expected 3class or 4class.")
    z = load_npz(ROOT/"output/weighted_input_behavior_20261120_01"/task/"weighted_inputs.npz")
    keys = ("classes", "source_id", "labels", "noise", "human_choice_fraction", "human_DT_s", "human_RT_s")
    return {key: z[key] for key in keys}


def frozen_activity(task):
    if task not in TASKS:
        raise ValueError("Expected 3class or 4class.")
    return load_npz(ROOT/"work/joint_conv3_wang_20261114_v3"/f"conv3_first_bin_{task}.npz")


def model_path(task, variant):
    folders = {
        "weighted_softmax_zero_bias": f"noise_group_competition_20261120_01/{task}/pooled_zero_bias_weights.npz",
        "pure_pearson": f"pure_choice_reselection_20261120_01/{task}/pure_pools.npz",
        "weighted_pearson_same_support": f"pure_choice_reselection_20261120_01/{task}/weighted_same_objective.json",
        "pure_softmax_primary": f"pure_softmax_choice_20261120_01/primary/{task}/pure_softmax_pools.npz",
        "pure_softmax_highest_r": f"pure_softmax_choice_20261120_01/highest_correlation/{task}/pure_softmax_pools.npz",
        "weighted_bias_joint_CE": f"weighted_bias_ablation_20261120_01/{task}/same_support_refit_weights_and_bias_CE/model.npz",
    }
    if task not in TASKS or variant not in folders:
        raise ValueError("Unknown task or readout variant.")
    return ROOT/"output"/folders[variant]


def read_model(task, variant):
    path = model_path(task, variant)
    target = aggregate_data(task)
    classes = target["classes"].tolist()
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        heads = {pool["option"]:pool for pool in data["pools"]}
        pools = [(np.asarray(heads[name]["neuron_ids_0"], dtype=int), np.asarray(heads[name]["weights"], dtype=float)) for name in classes]
        bias = np.zeros(len(classes))
        if data["bias"] != 0:
            raise ValueError("Unexpected bias in the direct-Pearson model.")
        identity = {}
    else:
        data = load_npz(path)
        if data["classes"].tolist() != classes or not np.array_equal(data["geometry"], [30,400,15,15]):
            raise ValueError("Class order or geometry does not match the archive.")
        pools = []
        for name in classes:
            ids = data[f"{name}_neuron_ids_0"].astype(int)
            weights = data.get(f"{name}_weights", np.ones(len(ids)))
            pools.append((ids, np.asarray(weights, dtype=float)))
        bias = data.get("bias_centered", np.zeros(len(classes)))
        identity = {key:str(data[key].item()) for key in ("checkpoint_sha256", "activation_sha256")}
    for ids, weights in pools:
        if len(ids) != len(weights) or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= 90000).any() or (weights < 0).any():
            raise ValueError("Invalid physical neuron pool.")
    return dict(classes=classes, pools=pools, bias=np.asarray(bias), source=str(path), **identity)


def readout(task, variant="weighted_softmax_zero_bias"):
    cache, model = frozen_activity(task), read_model(task, variant)
    for key in ("checkpoint_sha256", "activation_sha256"):
        if key in model and model[key] != str(cache[key].item()):
            raise ValueError("Frozen visual identity mismatch.")
    first = cache["first_bin"]
    events = np.zeros((len(first),30,len(model["classes"])), dtype=float)
    for c, (ids, weights) in enumerate(model["pools"]):
        activity = first[:,ids]
        for b in range(1,31):
            events[:,b-1,c] = (activity == b)@weights
    scores = events.sum(1)
    logits = scores+model["bias"]
    value = np.exp(logits-logits.max(1,keepdims=True))
    probabilities = value/value.sum(1,keepdims=True)
    return dict(classes=np.array(model["classes"]), weighted_first_event_by_bin=events,
                neural_scores=scores, bias=model["bias"], softmax_probability=probabilities,
                fit_variant=np.array(variant))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = readout(args.task, args.variant)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **result)
    human = aggregate_data(args.task)["human_choice_fraction"]
    print(json.dumps(dict(task=args.task,variant=args.variant,images=len(human),
        raw_input_r=float(np.corrcoef(result["neural_scores"].ravel(),human.ravel())[0,1]),
        softmax_probability_r=float(np.corrcoef(result["softmax_probability"].ravel(),human.ravel())[0,1]),
        output=str(args.out) if args.out else None, Wang_runs=0)),flush=True)


if __name__ == "__main__":
    main()
