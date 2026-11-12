"""Decompose archived K3 t11 TRAIN choice JSD without a fit or new neural paths."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import goal39_k3_archive as archive

import numpy as np
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = probe.WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal40_k3_exact_choice_jsd_chain_v1"
OLD_CELLS = probe.WORK / "pooled_human_fit_20261111_v38/K3_same_time_rival_bound_01.json"
OLD_CELLS_SHA = "ea5ea85e38cd1ac3bd78626e6fc7c4cae1351c7caf5a6095f46463a3059d59bb"
OPTIONS = (*archive.protected.CLASSES, "tie", "timeout")
METRICS = ("total_jsd", "correct_wrong_omission_jsd", "correct_vs_noncorrect_jsd",
           "omission_composition_jsd", "wrong_identity_jsd", "accuracy_mae", "accuracy_model_minus_human")
SOURCE_FILES = tuple(Path(module.__file__) for module in
                     (probe, archive, archive.protected, archive.raw_archive)) + (Path(__file__),)


def scope(output):
    require(output.resolve().is_relative_to(OUT.resolve()) and output.parent.is_dir() and not output.exists(),
            "A fresh Goal40 artifact path is required")


def register(output):
    scope(output)
    start = process_time()
    plan = archive.protected.load_plan(archive.REGISTRATION, archive.REGISTRATION_SHA256)
    old_cells = bind(OLD_CELLS)
    require(old_cells["sha256"] == OLD_CELLS_SHA, "Sealed t11 ownTRAIN cell reference differs")
    inputs = dict(archive_plan=bind(archive.ARCHIVE_REGISTRATION), t11_plan=bind(archive.REGISTRATION),
                  old_cell_reference=old_cells, t11_endpoints=plan["inputs"]["t11_endpoints"],
                  ownTRAIN_counts=plan["inputs"]["counts"], protocol=plan["inputs"]["protocol"])
    for ref in inputs.values():
        checked(ref)
    return save_new(output, dict(schema=SCHEMA, status="locked_before_decomposition", task="3class",
        identity="protected t11 source_0 ownTRAIN R0", original_images=420, original_human_rows=8400,
        classes=OPTIONS, levels=probe.LEVELS, ownTRAIN_signature=archive.protected.SIGNATURE,
        source_folds=[0, 1, 2], focal_cells=["cow@.92", "dog@.92"], inputs=inputs,
        sources=[bind(path) for path in SOURCE_FILES],
        primary="Equal-cell mean base-2 JSD, exactly split into JSD of correct/wrong/tie/timeout frequencies "
                "plus the weighted conditional wrong-option JSD; both terms are on the original JSD scale.",
        further_split="Frequency JSD is itself exactly split into correct versus noncorrect and the conditional "
                      "composition of wrong/tie/timeout. Preserve explicit ties and timeouts.",
        zero_mass="If either distribution has zero group mass, the within-group contribution is exactly zero. "
                  "All mismatch for that group is accounted for in the frequency term.",
        verification="Independent squared SciPy base-2 Jensen–Shannon and original locked 15-cell JSD, "
                     "accuracy MAE, option bias and omission counts. Report all original inner source folds separately.",
        interpretation="Decomposition of empirical same-cohort training cell frequencies. It does not measure "
                       "subjective confidence, infer missing rivals per image, or predict held sources. R0 is one "
                       "native draw per image. Descriptive component dominance cannot establish a causal mechanism.",
        held_outcomes_allowed=False, targets_loaded=False, native_replay_only=True,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def weighted_kl(values, mixture):
    positive = values > 0.
    return float(np.sum(values[positive] * np.log2(values[positive] / mixture[positive])))


def jsd(p, q):
    mid = .5 * (p + q)
    return .5 * (weighted_kl(p, mid) + weighted_kl(q, mid))


def conditional_jsd_contribution(p, q):
    left, right = float(p.sum()), float(q.sum())
    if left == 0. or right == 0.:
        return 0.
    mid = (p + q) / (left + right)
    return .5 * (left * weighted_kl(p / left, mid) + right * weighted_kl(q / right, mid))


def decompose(native, human, correct):
    p, q = native / native.sum(), human / human.sum()
    wrong = [option for option in range(3) if option != correct]
    p_group = np.array([p[correct], p[wrong].sum(), p[3], p[4]])
    q_group = np.array([q[correct], q[wrong].sum(), q[3], q[4]])
    total = jsd(p, q)
    frequency = jsd(p_group, q_group)
    correct_vs_noncorrect = jsd(np.array([p_group[0], p_group[1:].sum()]),
                                np.array([q_group[0], q_group[1:].sum()]))
    wrong_identity = conditional_jsd_contribution(p[wrong], q[wrong])
    omission_composition = conditional_jsd_contribution(p_group[1:], q_group[1:])
    reference = float(jensenshannon(p, q, base=2) ** 2)
    error = max(abs(total - reference), abs(total - frequency - wrong_identity),
                abs(frequency - correct_vs_noncorrect - omission_composition))
    require(error <= 1e-12 and min(total, frequency, wrong_identity, omission_composition) >= -1e-12,
            "Original JSD chain-rule identity did not hold")
    return dict(native_counts=native.astype(int).tolist(), human_counts=human.astype(int).tolist(),
                total_jsd=total, correct_wrong_omission_jsd=frequency,
                correct_vs_noncorrect_jsd=correct_vs_noncorrect, omission_composition_jsd=omission_composition,
                wrong_identity_jsd=wrong_identity, wrong_identity_share=wrong_identity / total if total > 0. else None,
                accuracy_mae=abs(float(p[correct] - q[correct])), accuracy_model_minus_human=float(p[correct] - q[correct]),
                native_wrong_given_wrong=(p[wrong] / p[wrong].sum()).tolist() if p[wrong].sum() > 0. else None,
                human_wrong_given_wrong=(q[wrong] / q[wrong].sum()).tolist() if q[wrong].sum() > 0. else None,
                wrong_option_names=[OPTIONS[j] for j in wrong], max_arithmetic_error=error)


def fixtures():
    # A mismatch in group frequency cannot manufacture a rival contribution from an absent group.
    missing = decompose(np.array([1, 0, 0, 0, 0]), np.array([1, 1, 0, 0, 0]), 0)
    require(missing["total_jsd"] > 0. and missing["wrong_identity_jsd"] == 0., "Missing wrong-group fixture failed")
    one_rival = decompose(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0]), 0)
    require(one_rival["total_jsd"] == one_rival["wrong_identity_jsd"] == .5
            and one_rival["correct_wrong_omission_jsd"] == 0., "Rival identity fixture failed")
    omit = decompose(np.array([1, 0, 0, 0, 1]), np.array([1, 1, 0, 0, 0]), 0)
    require(omit["total_jsd"] == omit["omission_composition_jsd"] == .5
            and omit["wrong_identity_jsd"] == 0., "Omission fixture failed")
    identical = decompose(np.array([1, 0, 0, 0, 0]), np.array([1, 0, 0, 0, 0]), 0)
    require(identical["total_jsd"] == 0. and identical["wrong_identity_share"] is None, "Zero-JSD fixture failed")


def summarize(native, human, labels, noise, subset):
    rows = []
    for label in range(3):
        for level in probe.LEVELS:
            indices = subset & (labels == label) & (noise == level)
            n = int(indices.sum())
            require(n > 0, "A class/noise cell is missing")
            n_count, h_count = native[indices].sum(0), human[indices].sum(0)
            require(n_count.sum() == n and h_count.sum() == 20*n, "Exact observed response mass differs")
            rows.append(dict(label=label, class_name=OPTIONS[label], noise=level, images=n,
                             human_observations=20*n, **decompose(n_count, h_count, label)))
    summary = {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}
    bias = native[subset, :3].mean(0) - human[subset, :3].mean(0) / 20.
    total, rival = summary["total_jsd"], summary["wrong_identity_jsd"]
    return dict(images=int(subset.sum()), cells=rows, **summary,
                wrong_identity_share=rival / total if total > 0. else None,
                max_response_bias=float(np.max(np.abs(bias))), model_minus_human_response=bias.tolist(),
                ties=int(native[subset, 3].sum()), timeouts=int(native[subset, 4].sum()),
                max_arithmetic_error=max(row["max_arithmetic_error"] for row in rows))


def verify_previous(summary, previous):
    require(len(previous["cells"]) == 15 and not previous["held_outcomes_read"], "Exact prior cell archive required")
    old = {(row["label"], row["noise"]): row for row in previous["cells"]}
    for row in summary["cells"]:
        ref = old[row["label"], row["noise"]]
        require(row["images"] == ref["images"] == 28 and row["human_observations"] == ref["human_observations"] == 560,
                "Old group coverage differs")
        for count, field in ((row["native_counts"], "baseline_counts"), (row["human_counts"], "human_counts")):
            require(count[:3] + [sum(count[3:])] == ref[field], "Prior response counts differ")
        np.testing.assert_allclose([row["total_jsd"], row["accuracy_mae"]],
                                   [ref["archived_jsd"], ref["archived_accuracy_mae"]], atol=1e-12, rtol=0.)
    baseline = previous["baseline"]
    np.testing.assert_allclose([summary["total_jsd"], summary["accuracy_mae"], summary["max_response_bias"]],
                               [baseline["choice_jsd"], baseline["accuracy_mae"], baseline["max_response_bias"]],
                               atol=1e-12, rtol=0.)
    require(summary["ties"] == baseline["ties"] == 0 and summary["timeouts"] == baseline["timeouts"] == 2,
            "Prior ties or timeouts differ")


def run(registration, digest, output):
    scope(output)
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
                and lock["status"] == "locked_before_decomposition" and not lock["held_outcomes_allowed"]
                and lock["sources"] == [bind(path) for path in SOURCE_FILES], "Exact prospective lock required")
        for ref in lock["inputs"].values():
            checked(ref)
        fixtures()
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            targets_opened = True
            data = archive.load()
            require(data["native_feature_names"][:5] == (*archive.NATIVE_NAMES[:3], "tie", "timeout")
                    and data["repeat_coverage"]["physical_paths"] == 420 and len(set(data["sources"])) == 84,
                    "Original protected t11 R0 source scope differs")
            native = data["native"][:, :5]
            pooled = data["full"] / data["full"].sum(1, keepdims=True) * 20.
            np.testing.assert_allclose(pooled, np.rint(pooled), rtol=0., atol=1e-12)
            human = np.pad(np.rint(pooled), ((0, 0), (0, 2)))
            require(np.all((native == 0.) | (native == 1.)) and (native.sum(1) == 1.).all(),
                    "Exact R0 decision, tie or timeout encoding required")
            labels, noise, inner = (data[name] for name in ("labels", "noise", "inner"))
            overall = summarize(native, human, labels, noise, np.ones(420, dtype=bool))
            verify_previous(overall, read(checked(lock["inputs"]["old_cell_reference"])))
            folds = [dict(fold=fold, sources=len(set(data["sources"][inner == fold])),
                          **summarize(native, human, labels, noise, inner == fold)) for fold in lock["source_folds"]]
            require(sum(row["images"] for row in folds) == 420 and sum(row["timeouts"] for row in folds) == 2,
                    "Inner source grouping lost coverage or omissions")
            focal = [row for row in overall["cells"] if row["noise"] == .92 and row["label"] in (0, 1)]
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_decomposition_complete",
            registration=bind(registration), overall=overall, original_inner_source_blocks=folds, focal_cells=focal,
            independent_prior_15_cell_replay=True, synthetic_zero_mass_and_pure_components_verified=True,
            interpretation=lock["interpretation"], ownTRAIN_targets_opened=True, held_outcomes_read=False,
            new_native_paths=0, new_fits=0, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
            recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, new_native_paths=0, new_fits=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    lock.add_argument("--output", type=Path, required=True)
    scoring = actions.add_parser("run")
    scoring.add_argument("--registration", type=Path, required=True)
    scoring.add_argument("--sha256", required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
