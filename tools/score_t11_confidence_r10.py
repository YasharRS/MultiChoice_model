"""Freeze t11 confidence maps on archived R1, then score a verified exact R10 bank.

The original source_0 held M2 observer remains the primary analysis. The
five-fold panel cross-fits the observation map only: the upstream t11 head
and Wang parameters already used source_0 TRAIN outcomes (420 of 540 images).
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"

import numpy as np

from behavioral.research import incumbent_strength_observer as strength
from behavioral.research import mean_confidence_transfer as numeric
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools import audit_wang_confidence_random_controls as controls
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.fit_incumbent_strength_observer import ArchivedSchedules
from tools.prepare_goal47_regional_rates import ROOT, WORK, bind, checked, read, require
from tools.transfer_goal37_confidence import locked_predictions


TASK = "3class"
IMAGE_COUNT = 540
REPEATS = 10
ORIGINAL_OBSERVER = ROOT / "research/GOAL37_K3_CONFIDENCE_TRANSFER_20261111.json"
ORIGINAL_PREPARATION = controls.K3 / "preparation.json"
FROZEN_SCHEMA = "exact_t11_confidence_R10_observer_freeze_v1"
BANK_SCHEMA = "verified_exact_t11_full_confidence_R10_v1"
INPUT_TICKS = np.rint(np.linspace(50., 1050., 31) / .1).astype(int)
PAST_RULE = "log1p(total actual sensory Hz averaged before this repeat's crossing, within the sensory window)"
NATIVE_FIELDS = (
    "task", "setting", "threshold_hz", "readout_rule", "readout_dwell_ms", "readout_gate_fraction",
    "readout_margin_hz", "split", "source_id", "noise_level", "label",
)
R0_FIELDS = NATIVE_FIELDS + (
    "index", "repeat", "choice", "tie", "timeout", "L_s", "gap_hz", "physical_native_path",
)


def read_jsonl(reference):
    with checked(reference).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fields(row, names):
    return tuple(row[name] for name in names)


def load_original():
    original = read(ORIGINAL_OBSERVER)
    require(original["schema"] == "goal37_locked_K3_confidence_transfer_v1"
            and original["context"] == "source_0" and original["primary_family"] == "M2",
            "The original source_0 M2 registration is required")
    protocol = read(checked(original["protocol"]))
    candidate = original["arms"]["candidate"]
    archive = read_jsonl(candidate["endpoint"])
    folds = protocol["tasks"][TASK]["folds"]["source"]
    split = {source: fold["fold"] for fold in folds for source in fold["validation_ids"]}
    require(len(archive) == IMAGE_COUNT and {r["index"] for r in archive} == set(range(IMAGE_COUNT))
            and all(r["repeat"] == 0 and r["task"] == TASK for r in archive)
            and len(split) == 108 and set(split.values()) == set(range(5))
            and Counter(split[r["source_id"]] for r in archive) == {0: 120, 1: 105, 2: 105, 3: 105, 4: 105},
            "Archived native R1 or full original source groups changed")
    model = read(checked(candidate["M2"]))
    require(model["status"] == "converged" and model["family"] == "M2_past_strength"
            and model["human_TRAIN_signature"] == folds[0]["train_signature"],
            "Original t11 confidence observer changed")
    return original, protocol, candidate, sorted(archive, key=lambda row: row["index"]), folds, split


def schedules(candidate, archive):
    provider = ArchivedSchedules(read(checked(candidate["bank"])))
    by_index = np.full((len(archive), 30), np.nan)
    for row in sorted(archive, key=lambda row: (row["batch"], row["slot"])):
        actual = provider(row)
        require(actual["identity"] == strength.native_key(row), "Archived input identity changed")
        by_index[row["index"]] = actual["sensory_hz"][INPUT_TICKS[:-1]].sum(axis=1)
    require(np.isfinite(by_index).all() and np.all(by_index >= 0.), "Missing archived sensory rates")
    return by_index, provider.artifacts


def past_features(rows, bin_totals):
    """Vectorized exact tick integration of the frozen additional sensory drive."""
    values = np.full(len(rows), np.nan)
    keys = tuple(strength.native_key(row) for row in rows)
    proofs = []
    require(len(set(keys)) == len(keys), "Duplicate observer feature path")
    for i, row in enumerate(rows):
        if row["choice"] < 0:
            proofs.append({"status": "no_unique_decision_no_strength_report"})
            continue
        crossing = 50. + 1000. * row["L_s"]
        tick = round(crossing / .1)
        require(np.isfinite(crossing) and 500 <= tick < 30000 and abs(crossing - .1 * tick) <= 1e-8,
                "Actual crossing must lie on the frozen 0.1-ms clock")
        exposure = np.maximum(0, np.minimum(INPUT_TICKS[1:], tick) - INPUT_TICKS[:-1])
        total = exposure.sum()
        values[i] = np.log1p(np.dot(bin_totals[row["index"]], exposure) / total) if total else 0.
        proofs.append(dict(status="strictly_past_actual_input", crossing_time_ms=crossing,
                           input_start_ms=50., input_end_ms=1050.))
    return strength.StrengthFeatures(keys, values, tuple(proofs))


def freeze(output, *, crossfit=False):
    original, protocol, candidate, archive, folds, split = load_original()
    full_ref = bind(controls.FULL)
    full = read(checked(full_ref))["tasks"][TASK]
    require(full["endpoints"] == candidate["endpoint"], "Descriptive observer uses a different native bank")
    descriptive = read(checked(full["observer"]))["fit"]
    require(descriptive["confidence"]["kind"] == "parametric", "Expected the archived numeric descriptive map")
    data = protocol["dataset"]
    trials_ref = dict(path=data["trials_path"], sha256=data["trials_sha256"])
    sources = [
        Path(__file__), Path(controls.__file__), Path(strength.__file__), Path(numeric.__file__),
        Path(locked_predictions.__code__.co_filename), Path(ArchivedSchedules.__call__.__code__.co_filename),
    ]
    output.mkdir(parents=False, exist_ok=False)
    input_refs = dict(
        original_observer=bind(ORIGINAL_OBSERVER), original_preparation=bind(ORIGINAL_PREPARATION),
        archive=candidate["endpoint"], archive_bank=candidate["bank"], protocol=original["protocol"],
        trials=trials_ref, descriptive_registration=full_ref, descriptive_observer=full["observer"],
        programs=[bind(path) for path in sources],
    )
    intent = dict(schema=FROZEN_SCHEMA, inputs=input_refs, draws=controls.DRAWS, seed=controls.SEED,
                  primary="Locked source_0 M2 on the same original 120 held images; paired archived R0 and R10",
                  observer_secondary="Optional same M2 family by original source fold; source_0 old lock, other four maps fit on archived ownTRAIN R0",
                  observer_crossfit_requested=crossfit,
                  descriptive_secondary="Existing pooled full-corpus map applied without refitting; in-sample",
                  upstream_scope="t11 connector and parameter selection used source_0 TRAIN; 420/540 are not upstream held",
                  strength_definition=PAST_RULE, scoring_new_R10_used_for_fitting=False)
    save_new(output / "intent.json", intent)
    rates, proofs = schedules(candidate, archive)
    np.savez_compressed(output / "R0_actual_schedule_bin_totals.npz", total_sensory_hz=rates)
    input_refs["R0_actual_schedule_bin_totals"] = bind(output / "R0_actual_schedule_bin_totals.npz")
    input_refs["archived_input_proofs"] = save_new(output / "archived_input_proofs.json", proofs)
    calibration = {"0": candidate["M2"]}
    held = [r for r in archive if split[r["source_id"]] == 0]
    original_held = original_held_predictions()
    certify_original_held(dict(zip((r["index"] for r in held),
                                    m2_values(held, rates, read(checked(candidate["M2"]))), strict=True)),
                          original_held)
    if crossfit:
        calibration.update(freeze_fold_maps(output, folds[1:], split, trials_ref, archive, rates))
    if not crossfit:
        status = "original_and_descriptive_maps_frozen"
    elif len(calibration) == 5:
        status = "all_five_maps_frozen"
    else:
        status = "original_map_frozen_crossfit_incomplete"
    return save_new(output / "freeze.json", dict(
        intent, status=status, original_held_R0_reproduced=True,
        intent=bind(output / "intent.json"), calibrations=calibration,
        invalid_secondary_folds=sorted(set(range(5)) - set(map(int, calibration))) if crossfit else [],
    ))


def freeze_fold_maps(output, folds, split, trials_ref, archive, rates):
    calibration = {}
    trial_rows = [r for r in read_rows(checked(trials_ref)) if r["task"] == TASK]
    require(len(trial_rows) == 10800 and set(split) == {row["source_id"] for row in trial_rows},
            "Original human confidence cohort changed")
    for fold in folds:
        group = set(fold["train_ids"])
        training = [r for r in trial_rows if r["source_id"] in group]
        own_native = [r for r in archive if r["source_id"] in group]
        require(len(training) == fold["train_rows"] and training_signature(training) == fold["train_signature"]
                and set(group).isdisjoint(fold["validation_ids"]) and len(own_native) == 5 * len(group),
                "OwnTRAIN membership/outcomes changed")
        features = past_features(own_native, rates)
        target, native, support = strength.prepare(training, own_native, features, k=3,
                                                   norms=dict(fold["norms"], C=100.))
        name = str(fold["fold"])
        def progress(event):
            print(json.dumps(dict(source_fold=name, **event)), flush=True)

        with reserve(WORK / "cpu_fit_slots", timeout=120.):
            m1 = numeric.fit(target, native, "M1", progress=progress)
            m2 = (strength.fit(target, native, features, m1_model=m1, progress=progress)
                  if m1["status"] == "converged" else None)
        fold_report = dict(fold=fold["fold"], train_signature=fold["train_signature"], support=support,
                           validation_outcomes_used=False, m1=m1, m2=m2)
        ref = save_new(output / f"source_{name}.json", fold_report)
        if m2 is not None and m2["status"] == "converged":
            calibration[name] = ref
    return calibration


def verify_coverage(rows, archive, *, repeats=REPEATS):
    expected = {r["index"]: r for r in archive}
    groups = defaultdict(dict)
    physical = set()
    for row in rows:
        index, repeat = row["index"], row["repeat"]
        require(type(index) is int and type(repeat) is int and index in expected and 0 <= repeat < repeats
                and repeat not in groups[index] and fields(row, NATIVE_FIELDS) == fields(expected[index], NATIVE_FIELDS),
                "Duplicate, missing or foreign exact t11 stimulus/readout")
        require((repeat != 0 or fields(row, R0_FIELDS) == fields(expected[index], R0_FIELDS)),
                "Repeat zero is not the original archived neural path")
        path = row["physical_native_path"]
        slot, seed, batch = fields(path, ("slot", "seed", "batch"))
        key = fields(path, ("ref", "version", "batch", "slot"))
        require(isinstance(path["ref"], str) and path["ref"] and path["version"] == 1 and type(slot) is int
                and 0 <= slot < 20 and type(seed) is int and 0 < seed < 2**32 and type(batch) is int
                and batch >= 0 and key not in physical, "Duplicate/nonphysical exact t11 path")
        require((row.get("slot", slot), row.get("native_seed", seed), row.get("batch", batch)) == (slot, seed, batch),
                "Endpoint and physical stream disagree")
        choice, tie, timeout = fields(row, ("choice", "tie", "timeout"))
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < 3 and not (tie or timeout)) or (choice == -1 and tie != timeout)),
                "Native response category changed")
        if choice >= 0:
            require(all(np.isfinite(row[name]) and row[name] >= 0 for name in ("L_s", "gap_hz")),
                    "Unique decision has invalid neural quantities")
        groups[index][repeat] = row
        physical.add(key)
    require(set(groups) == set(expected), "Missing original image")
    for repeated in groups.values():
        require(set(repeated) == set(range(repeats)) and len({
            fields(r["physical_native_path"], ("seed", "slot")) for r in repeated.values()
        }) == repeats, "Incomplete neural repetitions or random-stream reuse")
    return groups


def values_by_image(rows, values):
    predictions = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        require(np.isfinite(value) == (row["choice"] >= 0),
                "Only actual unique decisions may receive an observation report")
        predictions[row["index"]].append(float(value))
    return {i: float(np.mean([v for v in vals if np.isfinite(v)]))
            if any(np.isfinite(vals)) else np.nan for i, vals in predictions.items()}


def m2_values(rows, rates, model):
    points = locked_predictions(rows, past_features(rows, rates), model)
    return points.mean(axis=1)


def original_held_predictions():
    prepared = read(ORIGINAL_PREPARATION)["arms"]["candidate"]
    rows = read(checked(prepared["native"]))
    with np.load(checked(prepared["predictions"]), allow_pickle=False) as data:
        return {r["index"]: m for r, m in zip(rows, data["M2"].mean(axis=1), strict=True)}


def certify_original_held(replayed, paired):
    require(len(replayed) == len(paired) == 120 and set(replayed) == set(paired), "Original held coverage changed")
    np.testing.assert_allclose([replayed[i] for i in sorted(paired)], [paired[i] for i in sorted(paired)],
                               rtol=0, atol=1e-10)


def render(output, results, analyses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 3, figsize=(11.5, 2.9 * len(results)), squeeze=False)
    for row, result, arrays in zip(axes, results, analyses, strict=True):
        a, b, c = row
        human, model, _, _, uniform, shuffled, grouped, _ = arrays
        a.scatter(human, model, s=11, alpha=.45, color="#007b72", linewidths=0)
        a.set(xlabel="Human confidence", ylabel="t11 confidence", xlim=(0, 100), ylim=(0, 100),
              title=f"{result['name']} · {len(human)} images")
        for distribution, label in ((uniform, "Uniform"), (shuffled, "Shuffled images")):
            b.hist(distribution, bins=35, density=True, alpha=.5, label=label)
        b.axvline(result["pearson"], color="#14283e", linewidth=2)
        b.set(xlabel="Pearson r", ylabel="Density", title=f"Raw correlation · {result['pearson']:.2f}")
        b.legend(frameon=False, fontsize=8)
        c.hist(grouped, bins=35, density=True, color="#74a6ad")
        c.axvline(result["within_class_noise_fold_pearson"], color="#14283e", linewidth=2)
        c.set(xlabel="Pearson r after removing cell means", ylabel="Density", title="Within class and noise")
        for ax in row:
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("t11 per-image confidence versus random and shuffled ratings", fontsize=15)
    fig.tight_layout()
    destination = output / "confidence_controls.png"
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)
    return bind(destination)


def score(freeze_path, bank_path, output):
    _, protocol, candidate, archive, _, split = load_original()
    frozen, bank = read(freeze_path), read(bank_path)
    require(frozen["schema"] == FROZEN_SCHEMA and frozen["inputs"]["archive"] == candidate["endpoint"]
            and frozen["calibrations"]["0"] == candidate["M2"] and not frozen["scoring_new_R10_used_for_fitting"]
            and frozen["draws"] == controls.DRAWS and frozen["seed"] == controls.SEED
            and frozen["original_held_R0_reproduced"] is True,
            "Missing unchanged prospective observer freeze")
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank["images"] == IMAGE_COUNT and bank["repeats_per_image"] == REPEATS
            and bank["native_paths"] == IMAGE_COUNT * REPEATS and bank["identical_frozen_input_schedules"] is True,
            "Verified identical full exact t11 R10 native bank required")
    for name, ref in frozen["inputs"].items():
        if name == "programs":
            for source in ref:
                checked(source)
        else:
            checked(ref)
    require(frozen["inputs"]["original_observer"] == bind(ORIGINAL_OBSERVER)
            and frozen["inputs"]["original_preparation"] == bind(ORIGINAL_PREPARATION),
            "The original held baseline changed")
    groups = verify_coverage(read_jsonl(bank["endpoints"]), archive)
    with np.load(checked(frozen["inputs"]["R0_actual_schedule_bin_totals"]), allow_pickle=False) as data:
        rates = data["total_sensory_hz"]
    require(rates.shape == (IMAGE_COUNT, 30) and np.isfinite(rates).all() and np.all(rates >= 0.),
            "Invalid archived rates")
    identity = {r["index"]: fields(r, ("label", "source_id", "noise_level")) for r in archive}
    rows = [row for i in sorted(groups) for _, row in sorted(groups[i].items())]
    held = [r for r in rows if split[r["source_id"]] == 0]
    old_model = read(checked(candidate["M2"]))
    m2_held = m2_values(held, rates, old_model)
    held_r0 = {r["index"]: v for r, v in zip(held, m2_held, strict=True) if r["repeat"] == 0}
    certify_original_held(held_r0, original_held_predictions())
    descriptions = [
        ("Locked held M2 · R10", "primary_unchanged_source_0_held_120", values_by_image(held, m2_held)),
        ("Locked held M2 · paired R0", "paired_R0_sensitivity_on_same_120", held_r0),
    ]
    if set(frozen["calibrations"]) == {str(i) for i in range(5)}:
        cross_fit = {}
        for fold in range(5):
            cohort = [r for r in rows if split[r["source_id"]] == fold]
            fit = read(checked(frozen["calibrations"][str(fold)]))
            model = fit if fold == 0 else fit["m2"]
            original_fold = protocol["tasks"][TASK]["folds"]["source"][fold]
            require(model["status"] == "converged" and model["human_TRAIN_signature"] == original_fold["train_signature"],
                    "Crossfit observation map did not use the original ownTRAIN fold")
            cross_fit.update(values_by_image(cohort, m2_values(cohort, rates, model)))
        descriptions.append(("Observer cross-fit · R10", "observer_only_crossfit_540", cross_fit))
    descriptive = read(checked(frozen["inputs"]["descriptive_observer"]))["fit"]
    decisions = [r for r in rows if r["choice"] >= 0]
    estimates = controls.confidence(descriptive, np.array([r["gap_hz"] for r in decisions]))
    vals = {(r["index"], r["repeat"]): v for r, v in zip(decisions, estimates, strict=True)}
    all_descriptive = values_by_image(rows, [vals.get((r["index"], r["repeat"]), np.nan) for r in rows])
    descriptions.append(("Full corpus descriptive · R10", "same_cohort_in_sample_all_540", all_descriptive))
    ratings = controls.load_humans(protocol, {TASK: identity})
    output.mkdir(parents=False, exist_ok=False)
    results, analyses, artifacts = [], [], {}
    for title, scope, predicted in descriptions:
        result, arrays = controls.analyze((title, TASK, predicted, identity, split, ratings))
        results.append(dict(result, scope=scope))
        analyses.append(arrays)
        path = output / f"{scope}.csv"
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("index", "source_id", "label", "noise_level", "native_paths",
                             "native_unique_decisions", "mean_human_confidence", "mean_model_confidence"))
            for i in sorted(predicted):
                label, source, noise = identity[i]
                paths = [groups[i][0]] if scope.startswith("paired_") else list(groups[i].values())
                human = np.asarray(list(ratings[TASK, i].values()), dtype=float)
                model = predicted[i]
                writer.writerow((i, source, label, noise, len(paths), sum(r["choice"] >= 0 for r in paths),
                                 np.nanmean(human) if np.isfinite(human).any() else "",
                                 model if np.isfinite(model) else ""))
        artifacts[scope] = bind(path)
    artifacts["figure"] = render(output, results, analyses)
    return save_new(output / "results.json", dict(
        status="confidence_contingency_scored", bank=bind(bank_path), freeze=bind(freeze_path), artifacts=artifacts,
        results=results, primary="Positive association after removing class/noise/fold means on original 120 held images",
        null="Shuffle full five-noise human profiles between sources within the original class and fold",
        secondary="Raw uniform/unrestricted shuffles, fixed range three-bin agreement, observer-only crossfit and full descriptive panel",
        draws=controls.DRAWS, random_seed=controls.SEED, all_paths=len(rows),
        unique_decisions=len(decisions), ties=sum(r["tie"] for r in rows), timeouts=sum(r["timeout"] for r in rows),
        human_disagreement_filter=False, maps_changed_at_score=False, confidence_only=True, goal_complete=False,
        scope="Same participants. Only original source_0 images were held upstream and from the original M2 map. "
              "Cross-fitting M2 elsewhere does not undo human-TRAIN supervision of t11. "
              "R10 extends physical sampling and uses the identical original R0 comparison; "
              "the follow-up is adaptive and is not an independent human cohort.",
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_command = commands.add_parser("freeze")
    freeze_command.add_argument("--output", type=Path, required=True)
    freeze_command.add_argument("--crossfit", action="store_true",
                                help="Also fit four optional observer-only maps on archived R0")
    score_command = commands.add_parser("score")
    score_command.add_argument("--freeze", type=Path, required=True)
    score_command.add_argument("--bank", type=Path, required=True)
    score_command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (freeze(args.output, crossfit=args.crossfit) if args.command == "freeze"
              else score(args.freeze, args.bank, args.output))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
