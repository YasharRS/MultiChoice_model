"""One ownTRAIN screen for class-symmetric dominant-evidence redistribution."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.audit_goal38_k4_temporal_rival_reach import (
    aggregate_targets, checked, read, read_binding, read_rows, require, sha, write,
)
from tools.protected_kinetic_api import bind
from tools.score_goal38_descriptive_native import choice_only

SCHEMA = "goal38_K4_shared_dominance_redistribution_v1"
FRACTION = 1.0 / 3.0
REGISTERED_RIVAL_BINDING = "e966455a0f5fa6e17d3799d1a82c2992e2fc92d8de79ad92f3263dc3de4023ad"
TICKS = np.diff(np.rint(np.linspace(0, 10000, 31))).astype(int)


def redistribute(rates):
    """Move one-third of the leading gap to already active competitors per bin."""
    rates = np.asarray(rates)
    require(rates.dtype == np.float64 and rates.shape[-2:] == (30, 4)
            and np.isfinite(rates).all() and np.min(rates) >= 0 and np.max(rates) <= 10000,
            "Require exact physical K4 sensory rates")
    order = np.sort(rates, axis=-1)
    maximum = order[..., -1:]
    winner = rates == maximum
    runner = order[..., -2:-1]
    other_rates = np.where(winner, 0., rates)
    mass = other_rates.sum(axis=-1, keepdims=True)
    transfer = np.where(mass > 0, (maximum - runner) * FRACTION, 0.)
    shares = np.divide(other_rates, mass, where=mass > 0, out=np.zeros_like(rates))
    changed = rates + transfer * shares - transfer * winner
    require(np.all((changed >= 0) & (changed <= 10000)) and np.all(changed[rates == 0] == 0)
            and np.allclose(changed.sum(axis=-1), rates.sum(axis=-1), rtol=2e-15, atol=1e-12),
            "Per-bin mass, physical domain, or zero preservation failed")
    return changed


def register(anchor, output):
    require(sha(anchor) == REGISTERED_RIVAL_BINDING, "Exact original TRAIN scope required")
    scope = read(anchor)
    for key in ("protocol", "native", "train_aggregate"):
        checked(scope[key])
    return write(output, dict(
        schema=SCHEMA, status="registered_before_candidate_scoring",
        source=bind(__file__), original_scope=bind(anchor), candidate_fraction=FRACTION,
        candidate="In each bin reallocate one third of the strongest minus runner-up Hz from the unique "
                  "leader to already active alternatives, proportional to their current rates. Zero or "
                  "tied top unchanged. Same operator across images, classes and noise levels.",
        hypothesis="Reduce persistence of the same dominant class while preserving transient support "
                   "from other classes. Unlike affine contrast, this preserves zero-rate alternatives; "
                   "unlike historical signed perturbations, it has no source-derived latent vector.",
        design="Only original source_0 TRAIN, all 560 noisy images, all 20 class/noise cells. "
               "Physical ON archived R0 schedules, paired against transformed exact schedules, with "
               "one fixed duration-weighted 30-bin sensory dose readout. CPU choice screen only.",
        native_gate="Strictly lower JSD and accuracy MAE and no higher max response bias, tie or timeout "
                    "fraction compared with same-clock raw schedules; positive recall for every class. "
                    "A pass supports testing a hypothesis, not a validated native result.",
        prospective_native="If qualified: one unchanged native W0-ON circuit comparison, one physical "
                           "R3 repeat per account for all 560 TRAIN images, with exact cached matched "
                           "ON references. Require source, CUDA12.8.93, physical rate, clock and slot "
                           "preflight; no raw humans/targets in bundles and no held scoring.",
        raw_human_rows_read=False, held_outcomes_read=False, optimizer_evaluations=0))


def select_response(dose):
    top = dose.max(axis=-1)
    indices = dose.argmax(axis=-1)
    tied = ((dose == top[:, None]).sum(axis=-1) > 1) & (top > 0)
    indices[tied] = 4
    indices[top == 0] = 5
    return indices


def evaluate(registration, digest, output):
    require(sha(registration) == digest, "Exact candidate registration required")
    lock = read(registration)
    require(lock["schema"] == SCHEMA and lock["source"] == bind(__file__)
            and lock["candidate_fraction"] == FRACTION
            and lock["status"] == "registered_before_candidate_scoring", "Candidate changed")
    reg = read_binding(lock["original_scope"])
    fold = read_binding(reg["protocol"])["tasks"]["4class"]["folds"]["source"][0]
    train, excluded = set(fold["train_ids"]), set(fold["validation_ids"])
    require(not train & excluded and fold["train_rows"] == 11200, "Wrong original fold")
    bank = read_binding(reg["native"])
    paired = [x for x in read_rows(bank["tasks"]["4class"]["pairs"])
              if x["repeat"] == 0 and x["source_id"] in train]
    require(len(paired) == 560 and len({x["index"] for x in paired}) == 560, "TRAIN image coverage changed")
    targets = aggregate_targets(reg["train_aggregate"], {x["index"] for x in paired})

    @lru_cache(maxsize=36)
    def load(path, digest):
        with np.load(checked(dict(path=path, sha256=digest)), allow_pickle=False) as archive:
            return archive["input_evidence"] * float(archive["gain_hz"])

    def physical(row):
        ref = row["original_ON_activity"]
        identity = row["original_ON"]
        require(identity["version"] == 1, "Protected physical version mismatch")
        return load(ref["path"], ref["sha256"])[identity["slot"]]

    raw = np.array([physical(row) for row in paired])
    transformed = redistribute(raw)
    check_future = raw.copy()
    check_future[:, 15:] = 0.
    require(np.array_equal(redistribute(check_future)[:, :15], transformed[:, :15]),
            "Future evidence changed past transformed rates")
    choices = {key: select_response(np.einsum("t,itk->ik", TICKS, rates))
               for key, rates in (("reference", raw), ("candidate", transformed))}
    groups = sorted({(x["noise_level"], x["label"]) for x in paired})
    human, matrices = [], {k: [] for k in choices}
    cells = []
    for noise, label in groups:
        take = [i for i, row in enumerate(paired) if (row["noise_level"], row["label"]) == (noise, label)]
        require(len(take) == 28, "TRAIN cell support changed")
        count = np.sum([targets[paired[i]["index"]] for i in take], axis=0)
        human.append(np.r_[count, 0, 0] / count.sum())
        report = dict(noise=noise, label=label, human_choices=count.tolist())
        for name, response in choices.items():
            histogram = np.bincount(response[take], minlength=6)
            report[name] = histogram.tolist()
            matrices[name].append(histogram / len(take))
        cells.append(report)
    target = SimpleNamespace(matrix=np.asarray(human), groups=groups, k=4)
    scores = {name: choice_only(target, np.asarray(matrix)) for name, matrix in matrices.items()}
    deltas = {key: scores["candidate"][key] - scores["reference"][key] for key in scores["reference"]}
    recall = [float(np.mean([c["candidate"][label] / 28 for c in cells if c["label"] == label]))
              for label in range(4)]
    guards = {key: delta < -1e-12 if key in ("choice_jsd", "accuracy_mae") else delta <= 1e-12
              for key, delta in deltas.items()}
    guards["all_class_recall_positive"] = min(recall) > 0
    return write(output, dict(
        schema=SCHEMA, status="verified_ownTRAIN_CPU_screen", registration=bind(registration),
        source=bind(__file__), ownTRAIN_images=560, ownTRAIN_human_choices=11200, scores=scores,
        differences_candidate_minus_reference=deltas, candidate_recall=recall, guards=guards,
        changed_direct_choices=int(np.sum(choices["candidate"] != choices["reference"])),
        changed_rate_bins=int(np.sum(np.any(raw != transformed, axis=-1))),
        native_pilot_supported=all(guards.values()), cells=cells,
        new_native_paths=0, raw_human_rows_read=False, held_outcomes_read=False,
        optimizer_evaluations=0, human_fit_accepted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    reg = command.add_parser("register")
    reg.add_argument("--original-scope", type=Path, required=True)
    audit = command.add_parser("evaluate")
    audit.add_argument("--registration", type=Path, required=True)
    audit.add_argument("--sha256", required=True)
    for stage in (reg, audit):
        stage.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.original_scope, args.output) if args.command == "register"
          else evaluate(args.registration, args.sha256, args.output))

