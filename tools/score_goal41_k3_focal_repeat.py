"""Preregister and score a focal ownTRAIN repeat diagnostic for the protected t11 identity."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from tools import audit_goal41_k3_leader_mass_capacity as capacity
from tools.audit_goal40_k3_early_directional_conflict import inventory_repair, schema_repair
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


OUT = capacity.OUT
PRIOR = OUT / "k3_leader_mass_capacity_01.json"
PRIOR_SHA = "70d1f9a57599a2b1d846fbedd4cc12fd2d269aed0d6471fbd59a7a39752297a9"
SCHEMA = "goal41_K3_t11_focal_repeat_diagnostic_v1"
BANK_SCHEMA = "goal41_K3_t11_focal_repeat_native_bank_v1"
NEUTRAL = capacity.neutral
FRESH_REPEATS = tuple(range(3, 10))
DRAWS = 10000
SEED = 20261112
DOG = 1
SOURCE_FILES = (Path(__file__), *capacity.SOURCES)
POLICY = {
    "scope": "The exact 10 cow/.92 ownTRAIN images from archived t11 source_0 R3, plus seven fresh seed blocks.",
    "comparisons": "Report all five response categories, Dog and Horse differences, absolute accuracy error, "
                   "maximum named-response bias, tie and timeout shares, and image-wise Dog support. "
                   "Report R3, fresh R7, and combined R10 separately. Full-corpus acceptance is outside scope.",
    "weights": "Each image has equal weight. Each repeat within a bank has equal weight. "
               "No path is discarded for tie or timeout. Technical anchors and padding have zero weight.",
    "uncertainty": "Use paired source bootstraps for the observed ten-image bank. The original human cohort "
                   "is fixed and its per-image fractions follow the same source resample as native outcomes. "
                   "Resample the seven fresh physical seed blocks, keeping all ten slot outcomes together. "
                   "Report source-only, seed-only, and crossed source-by-seed percentile sensitivity ranges. "
                   "For combined R10, keep legacy R3 within each selected source fixed during seed resampling.",
    "limitations": "The archived R3 shares one seed across rotated slots and is conditional in the combined "
                   "intervals. Seven fresh seed blocks and ten images limit percentile uncertainty resolution. "
                   "Report distribution-free Hoeffding bounds for fresh Dog share on fixed sources as a "
                   "conservative check, assuming independent fresh seed blocks. In particular, a degenerate "
                   "bootstrap range is not evidence of zero uncertainty.",
    "interpretation": "Use the fresh Dog-share gap to the fixed human comparison and its paired uncertainty "
                      "to distinguish persistent observed scarcity from compatibility with finite-repeat "
                      "sparsity. Compatibility is not equivalence. No automatic fit or model change.",
}


def new_output(path):
    path = path.resolve()
    require(path.is_relative_to(OUT.resolve()) and path.parent.is_dir() and not path.exists(),
            "A fresh Goal41 output is required")
    return path


def original_scope():
    prior_ref = bind(PRIOR)
    require(prior_ref["sha256"] == PRIOR_SHA, "Original t11 capacity report changed")
    prior = read(checked(prior_ref))
    lock = read(checked(prior["registration"]))
    paired_ref = lock["inputs"]["paired_replay_registration"]
    paired = read(checked(paired_ref))
    refs = paired["inputs"]["archive"]
    ids, sources, labels, levels, _, folds = capacity.conflict.select_rows(
        refs["protocol"], paired["inputs"]["worker"], refs["ownTRAIN_membership"]
    )
    focal = [
        dict(index=int(i), source_id=str(source), label=int(label), noise_level=float(level), inner_fold=int(fold))
        for i, source, label, level, fold in zip(ids, sources, labels, levels, folds, strict=True)
        if label == 0 and level == .92
    ]
    require(prior["status"] == "ownTRAIN_empirical_capacity_audit_complete"
            and prior["archived_native_paths"] == 450 and prior["human_rows"] == 3000
            and prior["held_outcomes_read"] is False and len(focal) == 10
            and len({row["source_id"] for row in focal}) == 10
            and ids.tolist() == paired["image_indices"] and folds.tolist() == paired["grouped_folds"],
            "Original focal ownTRAIN membership changed")
    return prior_ref, prior, paired_ref, refs, focal


def register(output):
    output = new_output(output)
    prior_ref, _, paired, refs, focal = original_scope()
    return save_new(output, dict(
        schema=SCHEMA, status="sealed_before_fresh_native_scoring",
        sources=[bind(path) for path in SOURCE_FILES],
        capacity=prior_ref, paired_replay_registration=paired, target=refs["targets"],
        train_signature=capacity.scope.protected.SIGNATURE, focal_images=focal,
        prior_seed=NEUTRAL.SEED, new_repeats=list(FRESH_REPEATS), expected_archived_paths=30,
        expected_new_paths=70, expected_human_observations=200, technical_paths_counted=0,
        draws=DRAWS, bootstrap_seed=SEED, policy=POLICY, held_outcomes_allowed=False,
        target_values_opened=False, fresh_outcomes_opened=False, recorded_at=now(),
    ))


def encoded_choice(row):
    choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
    require(type(choice) is int and type(tie) is bool and type(timeout) is bool
            and ((0 <= choice < 3 and not (tie or timeout)) or (choice == -1 and tie != timeout)),
            "Invalid exact native response category")
    return 3 if tie else 4 if timeout else choice


def verified_grid(rows, focal):
    """Reconcile every registered science repeat and its physical seed and slot."""
    expected = {row["index"]: row for row in focal}
    records = {}
    streams = {}
    for row in rows:
        index, repeat = row["index"], row["repeat"]
        require(index in expected and repeat in FRESH_REPEATS and (index, repeat) not in records
                and all(row[key] == expected[index][key] for key in ("source_id", "label", "noise_level")),
                "Foreign, missing, or duplicate focal science record")
        path = row["physical"]
        seed, slot = path["seed"], path["slot"]
        require(type(seed) is int and 0 < seed < 2**32 and seed != NEUTRAL.SEED
                and type(slot) is int and 0 <= slot < 20 and path["version"] == 1,
                "Fresh physical stream or version is invalid")
        streams.setdefault(repeat, []).append((seed, slot))
        records[index, repeat] = encoded_choice(row["response"])
    require(set(records) == {(index, repeat) for index in expected for repeat in FRESH_REPEATS},
            "Expected seven distinct registered native repeats per focal image")
    seeds = []
    for repeat in FRESH_REPEATS:
        pairs = streams[repeat]
        group = {seed for seed, _ in pairs}
        require(len(group) == 1 and len(set(pairs)) == 10, "A fresh seed block repeats a slot")
        seeds.append(next(iter(group)))
    require(len(set(seeds)) == len(seeds), "A native seed block was reused")
    return np.asarray([[records[row["index"], r] for r in FRESH_REPEATS] for row in focal]), seeds


def choice_summary(native, human):
    model = np.eye(5, dtype=int)[native]
    counts = model.sum(axis=(0, 1))
    shares, target = counts / native.size, human.mean(axis=0)
    return dict(
        native_paths=native.size, response_counts=counts.tolist(), response_shares=shares.tolist(),
        human_shares=target.tolist(), response_share_gap=(shares-target).tolist(),
        dog_share=float(shares[DOG]), dog_gap=float(shares[DOG]-target[DOG]),
        images_with_dog_response=int(np.count_nonzero(model[:, :, DOG].any(axis=1))),
        max_named_response_bias=float(np.abs(shares[:3]-target[:3]).max()),
        focal_accuracy_error=float(abs(shares[0]-target[0])), tie_share=float(shares[3]),
        timeout_share=float(shares[4]), focal_choice_jsd=capacity.neutral.bound.archive.jsd(shares.tolist(), target.tolist()),
    )


def interval(draws, point):
    lo, hi = np.percentile(draws, (2.5, 97.5), axis=0)
    return dict(estimate=float(point), lower=float(lo), upper=float(hi))


def uncertainty(archived, fresh, human):
    """Resample sources and complete fresh-seed blocks without discarding any response state."""
    rng = np.random.default_rng(SEED)
    n, repeats = fresh.shape
    fixed_sources = np.arange(n)[None, :]
    fixed_seeds = np.arange(repeats)[None, :]
    sources = rng.integers(n, size=(DRAWS, n))
    seeds = rng.integers(repeats, size=(DRAWS, repeats))
    a, f, h = archived == DOG, fresh == DOG, human[:, DOG]
    a_point, f_point, h_point = a.mean(), f.mean(), h.mean()
    pooled_point = (a_point * a.shape[1] + f_point * repeats) / (a.shape[1] + repeats)
    families = {}
    for name, (s, r) in {
        "paired_source_only": (sources, fixed_seeds),
        "fresh_seed_blocks_only": (fixed_sources, seeds),
        "crossed_source_and_fresh_seed_blocks": (sources, seeds),
    }.items():
        old = a[s].mean(axis=(1, 2))
        new = f[s[:, :, None], r[:, None, :]].mean(axis=(1, 2))
        target = h[s].mean(axis=1)
        pooled = (old * a.shape[1] + new * repeats) / (a.shape[1] + repeats)
        families[name] = dict(
            archived_R3_dog_gap=interval(old-target, a_point-h_point),
            fresh_R7_dog_share=interval(new, f_point),
            fresh_R7_dog_gap=interval(new-target, f_point-h_point),
            fresh_minus_archived_dog_share=interval(new-old, f_point-a_point),
            combined_R10_dog_gap=interval(pooled-target, pooled_point-h_point),
        )
    radius = np.sqrt(np.log(2/.05)/(2*repeats))
    hoeffding = dict(estimate=float(f_point), lower=float(max(0., f_point-radius)),
                     upper=float(min(1., f_point+radius)), independent_fresh_seed_blocks=repeats,
                     human_rate=float(h_point))
    return families, hoeffding


def score(registration, digest, bank, bank_digest, output):
    output = new_output(output)
    start, wall = process_time(), perf_counter()
    registration_ref = bind(registration)
    lock = read(checked(registration_ref))
    prior_ref, prior, paired, refs, focal = original_scope()
    require(registration_ref["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "sealed_before_fresh_native_scoring"
            and lock["sources"] == [bind(path) for path in SOURCE_FILES]
            and lock["capacity"] == prior_ref and lock["paired_replay_registration"] == paired
            and lock["target"] == refs["targets"] and lock["focal_images"] == focal and lock["policy"] == POLICY
            and lock["train_signature"] == capacity.scope.protected.SIGNATURE
            and lock["new_repeats"] == list(FRESH_REPEATS) and lock["draws"] == DRAWS
            and lock["bootstrap_seed"] == SEED and lock["held_outcomes_allowed"] is False,
            "Exact preregistered focal scope is required")
    bank_ref = bind(bank)
    receipt = read(checked(bank_ref))
    require(bank_ref["sha256"] == bank_digest and receipt["schema"] == BANK_SCHEMA
            and receipt["status"] == "verified_exact_t11_focal_repeat_native_bank"
            and receipt["registration"] == registration_ref and receipt["science_paths"] == 70
            and receipt["technical_paths_counted"] == 0 and receipt["human_outcomes_read"] is False,
            "Independent exact-version native bank verification is required")
    checked(receipt["collector_source"])
    fresh, seeds = verified_grid(receipt["rows"], focal)
    with reserve(capacity.probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        with patch.object(NEUTRAL.Inventory, "__init__", inventory_repair.inventory_init), +                patch.object(NEUTRAL, "read_proof", schema_repair.compatible_read):
            sample, decisions, replay = NEUTRAL.physical(refs)
        require(len(decisions) == 450 and all(
            all(row[key] == sample[row["index"]][key] for key in ("source_id", "label", "noise_level")) for row in focal
        ), "Exact protected archive replay differs")
        ids = [row["index"] for row in focal]
        archived = np.asarray([[decisions[r, index] for r in range(3)] for index in ids])
        with np.load(checked(refs["targets"]), allow_pickle=False) as saved:
            full = saved["full"]
        allowed = np.flatnonzero(full.sum(1))
        require(full.shape == (540, 3) and len(allowed) == 420 and set(ids) <= set(allowed),
                "Human focal rows escaped original ownTRAIN support")
        selected = 20 * full[ids] / full[ids].sum(1, keepdims=True)
        np.testing.assert_allclose(selected, np.rint(selected), atol=1e-10, rtol=0.)
        count = np.rint(selected).astype(int)
        require(np.all(count >= 0) and np.all(count.sum(1) == 20), "Original 20 human choices per image required")
        human = np.pad(count / 20., ((0, 0), (0, 2)))
        require(abs(human[:, DOG].mean() - prior["results"]["human_cow92_dog"]) < 1e-12
                and abs((archived == DOG).mean() - prior["reference"]["cow92_dog"]) < 1e-12,
                "Focal R3 and human fractions differ from the prior diagnostic")
        combined = np.concatenate((archived, fresh), axis=1)
        summary = {name: choice_summary(values, human) for name, values in (
            ("archived_R3", archived), ("fresh_R7", fresh), ("combined_focal_R10", combined))}
        sensitivities, bounded = uncertainty(archived, fresh, human)
    return save_new(output, dict(
        schema=SCHEMA, status="verified_focal_ownTRAIN_diagnostic", registration=registration_ref,
        verified_bank=bank_ref, source=bind(__file__), archived_physical_replay=replay, classes=list(NEUTRAL.CLASSES),
        fresh_neural_seed_blocks=seeds, focal_images=10, human_observations=200,
        human_focal_response_counts=count.sum(axis=0).tolist(), summaries=summary,
        fresh_seed_block_dog_shares=(fresh == DOG).mean(axis=0).tolist(),
        source_outcomes=[
            dict(row, archived_Dog=int((old == DOG).sum()), fresh_Dog=int((new == DOG).sum()))
            for row, old, new in zip(focal, archived, fresh, strict=True)
        ], bootstrap_sensitivity=sensitivities, fresh_fixed_source_Hoeffding=bounded,
        held_outcomes_read=False, raw_human_rows_read=False, new_model_fits=0, model_promoted=False,
        technical_paths_counted=0, full_task_R10=False, human_fit_accepted=False, goal_complete=False,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    scoring = actions.add_parser("score")
    for action in (lock, scoring):
        action.add_argument("--output", required=True, type=Path)
    scoring.add_argument("--registration", required=True, type=Path)
    scoring.add_argument("--sha256", required=True)
    scoring.add_argument("--bank", required=True, type=Path)
    scoring.add_argument("--bank-sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else
          score(args.registration, args.sha256, args.bank, args.bank_sha256, args.output))
