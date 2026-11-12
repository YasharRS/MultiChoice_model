"""Decompose exact protected four-choice W0 R10 ownTRAIN choice JSD."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits

from tools import audit_goal39_image_choice_localization as grouped
from tools import audit_goal40_k3_jsd_components as chain
from tools import goal39_k4_archive as archive
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = archive.WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal40_k4_exact_choice_jsd_chain_v1"
OPTIONS = (*archive.CLASSES, "tie", "timeout")
K = len(archive.CLASSES)
FOCAL = ((2, 3), (3, 2))
FOLDS = (0, 1, 2)
COMPONENTS = ("correct_vs_noncorrect_jsd", "wrong_identity_jsd", "omission_composition_jsd")
REFERENCES = {
    "original_folds": (archive.WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json",
                       "fae8433d794533819d7552194e5b712c3bef4e950eee6f59a43dcef754b9a3f9"),
    "prior_empirical_cells": (archive.WORK / "pooled_human_fit_20261112_v39/k4_aggregate_support_01.json",
                             "27b7741e40aed100a472e0677980e7112ac79bcbc9454614c94828d25d4381b8"),
    "prior_focal_and_omissions": (OUT / "k4_archived_option_support_01.json",
                                  "c286288fda260f1371f6b5cf82767b8aa8c79e9d44225d93ef0d5c16cd5c9e8b"),
}
SOURCE_FILES = (Path(__file__), Path(chain.__file__), Path(archive.__file__), Path(grouped.__file__),
                Path(grouped.inner_assignment.__code__.co_filename))


def scope(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use a fresh Goal40 work artifact")


def register(output):
    scope(output)
    start = process_time()
    inputs = {key: bind(path) for key, (path, _) in REFERENCES.items()}
    require(all(inputs[key]["sha256"] == digest for key, (_, digest) in REFERENCES.items()),
            "Exact prior W0 ownTRAIN archive references required")
    plan = read(checked(inputs["original_folds"]))
    require(plan["status"] == "locked_original_folds", "Original source and subject protocol required")
    inputs.update(protocol=plan["protocol"], native_bank=plan["native_bank"],
                  native_endpoints=plan["tasks"][archive.TASK]["endpoints"])
    require(inputs["protocol"]["sha256"] == archive.PROTOCOL_SHA256
            and inputs["native_bank"]["sha256"] == archive.BANK_SHA256
            and inputs["native_endpoints"]["sha256"] == archive.ENDPOINTS_SHA256,
            "Exact original protocol and verified W0 R10 identity required")
    for ref in inputs.values():
        checked(ref)
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_decomposition", task=archive.TASK,
        identity="protected visual-TRAIN W0 R10 with the original fixed causal readout",
        scope="Original source_0 ownTRAIN only. Same 560 stimuli, 112 sources, 11200 original responses "
              "and 5600 distinct archived native paths. No held endpoint values used.",
        classes=list(OPTIONS), levels=list(archive.LEVELS), source_folds=list(FOLDS),
        train_signature=archive.TRAIN_SIGNATURE, focal_cells=["cup@.92", "pear@.92"],
        sources=[bind(path) for path in SOURCE_FILES], inputs=inputs,
        primary="Equal-cell mean base-2 JSD. Partition exact response masses into correct, wrong, tie and timeout. "
                "Decompose first into response-group frequency and conditional wrong-option identity contributions, "
                "then split frequency into correct versus noncorrect and conditional wrong/tie/timeout composition.",
        zero_mass="A conditional group with zero mass in either distribution contributes zero internally. "
                  "Its mismatch remains in the corresponding group-frequency component.",
        verification="Check against independently squared SciPy base-2 Jensen–Shannon and all 20 protected W0 "
                     "empirical JSD and accuracy cell errors from the exact prior archive. "
                     "Reconcile pooled rejections and focal directional counts and source blocks.",
        interpretation="Descriptive decomposition of fixed aggregate TRAIN observations. Component shares are not "
                       "intervention effects. Different K3/K4 repeats, SNNs and connectors preclude a pure "
                       "number-of-choices comparison. A zero observed native choice count is not a latent zero.",
        held_outcomes_allowed=False, new_fits=0, new_native_paths=0,
        registration_process_seconds=process_time()-start, recorded_at=now(),
    ))


def decompose(native, human, correct):
    p, q = native / native.sum(), human / human.sum()
    wrong = np.flatnonzero((np.arange(K) != correct))
    p_groups = np.array([p[correct], p[wrong].sum(), p[K], p[K + 1]])
    q_groups = np.array([q[correct], q[wrong].sum(), q[K], q[K + 1]])
    total = chain.jsd(p, q)
    frequency = chain.jsd(p_groups, q_groups)
    accuracy = chain.jsd(np.array([p_groups[0], p_groups[1:].sum()]),
                         np.array([q_groups[0], q_groups[1:].sum()]))
    identity = chain.conditional_jsd_contribution(p[wrong], q[wrong])
    omission = chain.conditional_jsd_contribution(p_groups[1:], q_groups[1:])
    independent = float(jensenshannon(p, q, base=2) ** 2)
    error = max(abs(total - independent), abs(total - frequency - identity),
                abs(frequency - accuracy - omission), abs(total - accuracy - identity - omission))
    require(error <= 1e-12 and min(total, frequency, accuracy, identity, omission) >= -1e-12,
            "Choice JSD decomposition did not match its reference or exact chain rule")
    accuracy_difference = float(p[correct] - q[correct])
    return dict(
        native_counts=native.tolist(), human_counts=human.tolist(),
        total_jsd=total, correct_wrong_omission_jsd=frequency, correct_vs_noncorrect_jsd=accuracy,
        wrong_identity_jsd=identity, omission_composition_jsd=omission, accuracy_mae=abs(accuracy_difference),
        accuracy_model_minus_human=accuracy_difference,
        native_wrong_given_wrong=(p[wrong] / p_groups[1]).tolist() if p_groups[1] else None,
        human_wrong_given_wrong=(q[wrong] / q_groups[1]).tolist() if q_groups[1] else None,
        wrong_option_names=[OPTIONS[j] for j in wrong], max_arithmetic_error=error,
    )


def component_shares(summary):
    total = summary["total_jsd"]
    return {component: summary[component] / total if total > 0. else None for component in COMPONENTS}


def fixtures():
    chain.fixtures()
    correct = np.array([1, 0, 0, 0, 0, 0])
    two_wrong = np.array([1, 0, 1, 1, 0, 0])
    native_wrong = np.array([1, 1, 0, 0, 0, 0])
    omit = np.array([1, 0, 0, 0, 0, 1])
    require(decompose(correct, two_wrong, 0)["wrong_identity_jsd"] == 0.,
            "No conditional identity contribution is allowed for an empty wrong group")
    result = decompose(native_wrong, np.array([2, 0, 1, 1, 0, 0]), 0)
    require(result["total_jsd"] == result["wrong_identity_jsd"] == .5,
            "The third wrong option must be represented in the exact identity term")
    result = decompose(omit, native_wrong, 0)
    require(result["total_jsd"] == result["omission_composition_jsd"] == .5,
            "The timeout must be represented in the omission composition term")


def summarize(native, human, labels, noise, mask):
    cells = []
    for label in range(K):
        for level in archive.LEVELS:
            cell = mask & (labels == label) & (noise == level)
            n = int(cell.sum())
            native_cell, human_cell = native[cell].sum(0), human[cell].sum(0)
            require(n > 0 and native_cell.sum() == archive.NATIVE_REPEATS*n
                    and human_cell.sum() == archive.HUMANS_PER_IMAGE*n, "Exact cell coverage differs")
            row = decompose(native_cell, human_cell, label)
            cells.append(dict(label=label, class_name=OPTIONS[label], noise=level, images=n,
                              native_paths=archive.NATIVE_REPEATS*n, human_observations=archive.HUMANS_PER_IMAGE*n,
                              **row, component_shares=component_shares(row)))
    summary = {key: float(np.mean([row[key] for row in cells])) for key in chain.METRICS}
    n = int(mask.sum())
    bias = (native[mask, :K].sum(0) / (archive.NATIVE_REPEATS*n)
            - human[mask, :K].sum(0) / (archive.HUMANS_PER_IMAGE*n))
    return dict(
        images=n, native_paths=archive.NATIVE_REPEATS*n, human_observations=archive.HUMANS_PER_IMAGE*n,
        cells=cells, **summary, component_shares=component_shares(summary),
        max_response_bias=float(np.max(np.abs(bias))), model_minus_human_response=bias.tolist(),
        ties=int(native[mask, K].sum()), timeouts=int(native[mask, K+1].sum()),
        max_arithmetic_error=max(row["max_arithmetic_error"] for row in cells),
    )


def reconcile(overall, folds, prior, previous):
    require(prior["status"] == "ownTRAIN_observed_support_aggregate_bound_complete"
            and previous["status"] == "ownTRAIN_archived_union_verified"
            and not prior["held_outcomes_read"] and not previous["held_outcomes_read"]
            and prior["images"] == previous["images"] == overall["images"] == 560
            and prior["actual_paths"] == previous["protected_actual_paths"] == overall["native_paths"] == 5600
            and prior["human_rows"] == previous["human_rows"] == overall["human_observations"] == 11200,
            "Reference reports must use the same protected source_0 R10 data and metric")
    old_cells = {(row["label"], row["noise"]): row for row in prior["cells"]}
    require(len(old_cells) == K * len(archive.LEVELS), "Exact prior class/noise coverage required")
    for row in overall["cells"]:
        old = old_cells[row["label"], row["noise"]]
        require(row["images"] == 28, "Original balanced source_0 class/noise coverage differs")
        np.testing.assert_allclose([row["total_jsd"], row["accuracy_mae"]],
                                   [old["observed_jsd"], old["observed_accuracy_error"]], rtol=0., atol=1e-12)
    protected = previous["metrics"]["by_observed_support"]["protected"]
    np.testing.assert_allclose(
        [overall["total_jsd"], overall["accuracy_mae"]],
        [prior["metrics"]["observed_jsd"], prior["metrics"]["observed_accuracy_error"]], rtol=0., atol=1e-12)
    np.testing.assert_allclose(
        [overall["total_jsd"], overall["accuracy_mae"]],
        [protected["empirical_choice_jsd"], protected["empirical_accuracy_mae"]], rtol=0., atol=1e-12)
    require(overall["ties"] == protected["raw_ties"] and overall["timeouts"] == protected["raw_timeouts"],
            "Prior raw tie and timeout counts differ")
    focal = []
    for label, rival in FOCAL:
        row, = (cell for cell in overall["cells"] if cell["label"] == label and cell["noise"] == .92)
        old, = (cell for cell in previous["metrics"]["focal"]
                if cell["stimulus"] == OPTIONS[label] and cell["response"] == OPTIONS[rival])
        blocks = [next(cell for cell in fold["cells"] if cell["label"] == label and cell["noise"] == .92)
                  for fold in folds]
        counts = [cell["human_counts"][rival] for cell in blocks]
        require(row["human_counts"][rival] == old["human_trials"]
                and row["native_counts"][rival] == old["protected_paths"]
                and counts == old["human_by_source_group"], "Prior focal TRAIN cross-response counts differ")
        focal.append(dict(**row, focal_rival=OPTIONS[rival], human_focal_rival_by_inner_source_block=counts,
                          native_focal_rival_by_inner_source_block=[cell["native_counts"][rival] for cell in blocks]))
    return focal


def run(registration, digest, output):
    scope(output)
    start, wall = process_time(), perf_counter()
    train_values_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
                and lock["status"] == "locked_before_decomposition" and not lock["held_outcomes_allowed"]
                and lock["sources"] == [bind(path) for path in SOURCE_FILES], "Exact prior registration required")
        for ref in lock["inputs"].values():
            checked(ref)
        fixtures()
        with reserve(archive.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            train_values_opened = True
            data = archive.load()
            require(data["provenance"]["scope"] == "original source_0 ownTRAIN only"
                    and data["provenance"]["native_columns"] == list(OPTIONS)
                    and data["provenance"]["native_train_paths"] == 5600
                    and data["provenance"]["human_train_rows"] == 11200,
                    "Protected archived choice encoding or coverage changed")
            _, _, labels, _, inner, _ = grouped.prepare(data, K, archive.TRAIN_IMAGES)
            noise, sources = data["noise"], data["sources"]
            expected = data["native"] * archive.NATIVE_REPEATS
            native = np.rint(expected).astype(np.int64)
            np.testing.assert_allclose(native, expected, rtol=0., atol=1e-12)
            human = np.pad(data["full"], ((0, 0), (0, 2)))
            require(human.dtype.kind in "iu" and np.all(human.sum(1) == archive.HUMANS_PER_IMAGE)
                    and np.all(native.sum(1) == archive.NATIVE_REPEATS) and len(set(sources)) == 112,
                    "Exact observed count mass or source support changed")
            overall = summarize(native, human, labels, noise, np.ones(archive.TRAIN_IMAGES, dtype=bool))
            folds = [dict(fold=fold, sources=len(set(sources[inner == fold])),
                          **summarize(native, human, labels, noise, inner == fold)) for fold in FOLDS]
            for key in ("sources", "images", "native_paths", "human_observations", "ties", "timeouts"):
                require(sum(row[key] for row in folds) == (112 if key == "sources" else overall[key]),
                        "Inner folds lost exact coverage")
            previous = read(checked(lock["inputs"]["prior_empirical_cells"]))
            focal = reconcile(overall, folds, previous, read(checked(lock["inputs"]["prior_focal_and_omissions"])))
        return save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_decomposition_complete", registration=bind(registration),
            protected_W0_identity=data["provenance"], overall=overall, original_inner_source_blocks=folds,
            focal_cells=focal, original_margin_reference=previous["margin_reference"],
            independent_prior_20_cell_replay=True, focal_counts_and_original_inner_blocks_reconciled=True,
            synthetic_zero_mass_and_pure_components_verified=True, interpretation=lock["interpretation"],
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, new_fits=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now(),
        ))
    except Exception as error:
        save_new(output, dict(
            schema=SCHEMA, status="execution_failed", registration=bind(registration), error_type=type(error).__name__,
            error=str(error), ownTRAIN_targets_opened=train_values_opened, held_outcomes_read=False,
            new_native_paths=0, new_fits=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now(),
        ))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    registration = commands.add_parser("register")
    registration.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("run")
    replay.add_argument("--registration", type=Path, required=True)
    replay.add_argument("--sha256", required=True)
    replay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))

