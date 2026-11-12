"""Measure image-level agreement in disjoint participant halves of original ownTRAIN."""
from argparse import ArgumentParser
import csv
from pathlib import Path

# Set numerical thread limits before importing NumPy.
from tools import audit_goal39_image_choice_localization as probe
import numpy as np
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_human_image_signal_split_half_v1"
SPLITS = 20
PSEUDO_TRIALS = 10.
PSEUDO_WRONG = 5.


def register(diagnostic, output):
    native = read(diagnostic)
    require(native["schema"] == probe.SCHEMA and native["status"] == "ownTRAIN_image_association_complete"
            and not native["held_outcomes_read"], "Exact preceding diagnostic required")
    original = read(probe.WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json")
    return save_new(output, dict(schema=SCHEMA, status="locked_before_human_split_analysis", source=bind(__file__),
        diagnostic=bind(diagnostic), trials=original["trials"], protocol=original["protocol"],
        splits=SPLITS, split_seed=0, permutations=probe.PERMUTATIONS,
        pseudo_trials=PSEUDO_TRIALS, pseudo_wrong=PSEUDO_WRONG,
        estimand="Predict one participant half from the other at the same images, with the "
                 "noise-cell mean calculated on the predicting half and complementary source folds.",
        inference="Permute target-half whole five-noise profiles within class and source fold. "
                  "The conditional wrong-choice score tests alignment against full-profile exchangeability.",
        held_outcomes_allowed=False, recorded_at=now()))


def responses(path, task, ids, sources, noise, labels, train_ids):
    require(set(sources) == train_ids, "Original source_0 TRAIN sources differ")
    images = {(src, float(level)): i for i, (src, level) in enumerate(zip(sources, noise, strict=True))}
    original = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != task or row["source_id"] not in train_ids:
                continue
            index = images[row["source_id"], float(row["noise_level"])]
            key = row["subject_id"], index
            require(key not in original and row["valid_choice"] == "True"
                    and int(row["true_label_vision"]) == labels[index], "Human training identity differs")
            original[key] = int(row["choice_vision"])
    people = sorted({person for person, _ in original})
    require(len(people) == 20 and len(original) == 20 * len(ids), "All original participant choices required")
    result = np.array([[original[person, index] for index in range(len(ids))] for person in people])
    require(result.min() >= 0 and result.max() < int(task[0]), "Human category index differs")
    return np.eye(int(task[0]))[result]


def predictions(a, labels, cell, inner):
    prior = np.empty_like(a)
    for group in np.unique(cell):
        for fold in range(3):
            train = (cell == group) & (inner != fold)
            use = (cell == group) & (inner == fold)
            prior[use] = a[train].sum(0) / a[train].sum()
    correct = np.eye(a.shape[1], dtype=bool)[labels]
    wrong = 1. - (prior * correct).sum(1)
    a_wrong = (a * ~correct).sum(1)
    p_error = (a_wrong + PSEUDO_TRIALS * wrong) / (a.sum(1) + PSEUDO_TRIALS)
    default = ~correct / (a.shape[1] - 1)
    prior_wrong = np.divide(prior * ~correct, wrong[:, None], out=default, where=wrong[:, None] > 0.)
    p_wrong = (a * ~correct + PSEUDO_WRONG * prior_wrong) / (a_wrong[:, None] + PSEUDO_WRONG)
    pred = p_wrong * p_error[:, None] + correct * (1. - p_error[:, None])
    return prior, pred


def split_comparison(choices, label, cell, inner, shuffled):
    rng = np.random.default_rng(0)
    gains = np.zeros((len(shuffled), 2))
    observed = []
    for _ in range(SPLITS):
        members = rng.permutation(len(choices))
        a, b = choices[members[:10]].sum(0), choices[members[10:]].sum(0)
        for learn, evaluate in ((a, b), (b, a)):
            prior, estimate = predictions(learn, label, cell, inner)
            y = evaluate[shuffled] / 10.
            b0, b1, wrong = probe.losses(np.broadcast_to(prior, y.shape), y, label)
            m0, m1, _ = probe.losses(np.broadcast_to(estimate, y.shape), y, label)
            d = np.column_stack(((b0 - m0).mean(1), (b1 - m1).sum(1) / wrong.sum(1)))
            gains += d
            observed.append(d[0])
    gains /= 2 * SPLITS
    return {name: dict(
        gain=float(gains[0, i]), positive_directions=int((np.array(observed)[:, i] > 0.).sum()),
        total_directions=2*SPLITS, null_q95=float(np.quantile(gains[1:, i], .95)),
        permutation_p=float((1+(gains[1:, i] >= gains[0, i]).sum()) / len(gains)))
        for i, name in enumerate(probe.COMPONENTS)}


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["source"] == bind(__file__)
            and lock["schema"] == SCHEMA and lock["status"] == "locked_before_human_split_analysis",
            "Exact preregistered split-half diagnostic required")
    report = read(checked(lock["diagnostic"]))
    code = read(checked(report["registration"]))
    protocol = read(checked(lock["protocol"]))["tasks"]
    trial_path = checked(lock["trials"])
    results = {}
    for task, (module, n) in probe.TASKS.items():
        loader = probe.importlib.import_module(module)
        require(bind(loader.__file__) == code["adapters"][task], "Frozen task adapter changed")
        data = loader.load()
        _, y, labels, cell, inner, blocks = probe.prepare(data, int(task[0]), n)
        train_ids = set(protocol[task]["folds"]["source"][0]["train_ids"])
        choices = responses(trial_path, task, data["ids"], data["sources"], data["noise"], labels, train_ids)
        np.testing.assert_allclose(choices.mean(0), y, atol=1e-12, rtol=0.)
        results[task] = dict(images=n, original_observations=n*len(choices),
                             metrics=split_comparison(choices, labels, cell, inner, probe.permutations(blocks,n)))
        print(task, "disjoint-participant split diagnostic complete", flush=True)
    tests = sorted((result["permutation_p"], task, name) for task, row in results.items()
                   for name, result in row["metrics"].items())
    running = 0.
    for i,(p,task,name) in enumerate(tests):
        running=max(running,min(1.,p*(len(tests)-i)))
        results[task]["metrics"][name]["holm_p"]=running
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_human_split_signal_complete",
        registration=bind(registration), tasks=results, held_outcomes_read=False,
        interpretation="A positive gain is reproducible pooled human image signal under this probe. "
                       "The split directions overlap and are descriptive stability, not independent experiments.",
        new_native_paths=0, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_parser = sub.add_parser("register")
    register_parser.add_argument("--diagnostic", type=Path, required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--sha256", required=True)
    for item in (register_parser, run_parser):
        item.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.diagnostic,args.output) if args.action=="register"
          else run(args.registration,args.sha256,args.output))
