"""Test one early t11 sensory conflict cue on exact archived TRAIN repeat gaps."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal38_k3_same_time_rivals as timing
from tools import audit_goal38_k3_t11_archived_repeat_disagreement as neutral
from tools import audit_goal40_k3_regional_onset as scope
from tools import replay_goal38_k3_t11_archived_repeat_inventory as inventory_repair
from tools import replay_goal38_k3_t11_archived_repeat_legacy_schema as schema_repair

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K3_t11_early_directional_conflict_v1"
OLD_REPORT = neutral.OUT / "K3_t11_archived_repeat_disagreement_01.json"
OLD_REPORT_SHA = "c21288a1a98a77a5bd04d38a1d1fb0cf30ac940b3615cdc28aabe95344a5f1ff"
OLD_LOCK_SHA = "420de87282cd90239c190d36bd947557ea897a3d8470ca34c1fa25373294dee6"
OLD_REPAIR_SHA = "e2fcefdd6923d74404466f102c18e1a1148cf242db9890b0954db65947cda508"
NAMES = ("class_noise", "strength_margin", "strength_margin_plus_conflict")
ENDPOINTS = ("human_minus_native_pair_disagreement", "native_minus_human_correct_fraction")
SOURCES = (Path(__file__), *(Path(module.__file__) for module in
    (probe, timing, neutral, scope, scope.protected, inventory_repair, schema_repair)))


def physical_prefix(rule):
    require(rule == timing.RULE and rule["dt_ms"] == .1 and rule["onset_tick"] == 500
            and rule["availability_gate_tick"] == 3000 and rule["dwell_elapsed_ticks"] == 500,
            "Original t11 policy differs")
    onset, gate = rule["onset_tick"], rule["availability_gate_tick"]
    # This stricter cutoff precedes even the start of the first permitted dwell.
    full = np.rint(np.linspace(onset, onset + 10000, 31)).astype(int)
    prefix = full[full <= gate]
    require(len(prefix) >= 3 and prefix[-1] <= gate < full[len(prefix)], "Insufficient complete pre-gate evidence")
    return dict(boundary_ticks=prefix.tolist(), onset_tick=onset, first_dwell_start_tick=gate,
                first_possible_choice_tick=gate + rule["dwell_elapsed_ticks"], complete_bins=len(prefix)-1,
                final_simulation_ms=float(prefix[-1]*rule["dt_ms"]),
                exposure_ms=float((prefix[-1]-onset)*rule["dt_ms"]))


def group_profiles(sources, labels, noise, inner):
    groups = defaultdict(list)
    for source in sorted(set(sources)):
        rows = np.flatnonzero(sources == source)
        rows = rows[np.argsort(noise[rows])]
        require(tuple(noise[rows]) == probe.LEVELS and len(set(inner[rows])) == len(set(labels[rows])) == 1,
                "A five-noise source profile was broken")
        groups[int(labels[rows[0]]), int(inner[rows[0]])].append(rows)
    require(len(groups) == 9 and min(map(len, groups.values())) >= 1, "Each fold must retain every class/noise cell")
    return groups


def select_rows(protocol, worker, membership):
    ids, sources, labels, noise, cells, inner, _ = scope.stimulus_rows(protocol, worker)
    original = read(checked(membership))
    require(original["TRAIN_signature"] == scope.protected.SIGNATURE, "Original repeat-bank TRAIN scope differs")
    selected = np.isin(ids, original["pilot_image_indices"])
    rows = tuple(array[selected] for array in (ids, sources, labels, noise, cells, inner))
    require(len(rows[0]) == 150 and len(set(rows[1])) == 30 and set(rows[0]) == set(original["pilot_image_indices"]),
            "Exact archived R3 image identities required")
    np.testing.assert_array_equal(np.bincount(rows[4]), np.full(15, 10))
    return rows


def register(output):
    scope.source_scope(output)
    start = process_time()
    prior = bind(OLD_REPORT)
    require(prior["sha256"] == OLD_REPORT_SHA, "Original neutral-repeat proof differs")
    old = read(checked(prior))
    old_lock = old["registration"]
    require(old_lock["sha256"] == OLD_LOCK_SHA and old["exact_same_physical_identity"]
            and not old["held_outcomes_read"], "Only exact ownTRAIN neutral repeat paths may be reused")
    refs = read(checked(old_lock))["input_proofs"]
    t11_plan = scope.protected.load_plan(scope.archive.REGISTRATION, scope.archive.REGISTRATION_SHA256)
    require(t11_plan["inputs"]["protocol"] == refs["protocol"], "Reference protocol differs")
    failed = bind(scope.OUT / "k3_early_directional_conflict_01.json")
    first = read(checked(failed))
    first_source = bind(scope.OUT / "k3_early_directional_conflict_source_01.py")
    first_lock = read(checked(first["registration"]))
    require(first["status"] == "execution_failed" and first["error"] == "Bound project file escaped the workspace"
            and not first["ownTRAIN_targets_opened"] and first_lock["sources"][0]["sha256"] == first_source["sha256"]
            and first_lock["inputs"]["archive"] == refs, "Exact prior failed attempt is required")
    second_failure = bind(scope.OUT / "k3_early_directional_conflict_02.json")
    second = read(checked(second_failure))
    second_source = bind(scope.OUT / "k3_early_directional_conflict_source_02.py")
    second_lock = read(checked(second["registration"]))
    require(second["status"] == "execution_failed" and second["error"] == "'human_outputs/report.json'"
            and not second["ownTRAIN_targets_opened"] and second_lock["sources"][0]["sha256"] == second_source["sha256"],
            "Exact prior inventory schema failure is required")
    historical_repair = bind(neutral.OUT / "K3_t11_archived_repeat_disagreement_repair_execution_02.json")
    require(historical_repair["sha256"] == OLD_REPAIR_SHA, "Archived successful schema repair differs")
    accepted = read(checked(historical_repair))
    prior_schema = read(checked(accepted["registration"]))
    require(accepted["result"] == prior and accepted["unchanged_scientific_policy"]
            and prior_schema["first_adapter"]["sha256"] == bind(inventory_repair.__file__)["sha256"]
            and prior_schema["source"]["sha256"] == bind(schema_repair.__file__)["sha256"],
            "Must use byte-exact previously verified legacy adapters")
    checked_archive = dict(refs)
    for name in ("t11_jobs", "neutral_jobs"):
        # Those two old JSON pointers are in the original managed checkout. The
        # inherited replay verifier can read their byte-identical work mirrors.
        mirror = bind(scope.OUT / f"k3_early_directional_conflict_{name}_mirror_02.json")
        require(mirror["sha256"] == refs[name]["sha256"], "Old job-manifest mirror differs")
        checked_archive[name] = mirror
    inputs = dict(prior=prior, prior_registration=old_lock, worker=t11_plan["inputs"]["worker_plan"],
                  archive=checked_archive, first_failure=failed, first_source=first_source,
                  first_registration=first["registration"], second_failure=second_failure,
                  second_source=second_source, second_registration=second["registration"],
                  historical_successful_repair=historical_repair)
    ids, sources, labels, noise, _, inner = select_rows(refs["protocol"], inputs["worker"], refs["ownTRAIN_membership"])
    groups = group_profiles(sources, labels, noise, inner)
    predecision = physical_prefix(timing.RULE)
    require(predecision == first_lock["prefix"] and ids.tolist() == first_lock["image_indices"]
            and inner.tolist() == first_lock["grouped_folds"], "Technical repair must preserve the same assay")
    return save_new(output, dict(schema=SCHEMA, status="locked_before_scoring", sources=[bind(p) for p in SOURCES],
        inputs=inputs, context="protected t11 source_0 ownTRAIN archived neutral center R3",
        ownTRAIN_signature=scope.protected.SIGNATURE, target_scope=dict(images=150, sources=30, human_rows=3000,
        native_paths=450), image_indices=ids.tolist(), grouped_folds=inner.tolist(),
        grouped_source_counts={f"class_{c}_fold_{f}":len(group) for (c, f), group in sorted(groups.items())},
        prefix=predecision, arms=NAMES, endpoint_names=ENDPOINTS, ridge=probe.RIDGE,
        features="All from same complete pre-gate bins. Strength is time-averaged total additional Poisson Hz; margin "
                 "is the two largest time-averaged option Hz difference. Center each bin across the three options. "
                 "Directional conflict is 1 minus the norm of the time-weighted sum of centered vectors divided by "
                 "the time-weighted sum of their norms. Undefined zero directional mass is encoded as zero and counted. "
                 "No true label, reported answer, or noise level enters the features.",
        method="Original 3 source folds. In each complement, residualize predictors and targets by class/noise "
               "cell mean and RMS-scale predictors, then fixed ridge 1 with shared coefficients across all classes and "
               "noise conditions. Retain the two matched control columns at identical scaling in augmented model; "
               "clip residual-added predictions to physical [-1,1]. True class/noise used for diagnostic stratification only.",
        disagreement="Unbiased finite-denominator observed pair disagreement with all 5 response states. Human "
                     "disagreement minus exact native R3 disagreement. Separately model correct fraction minus human "
                     "correct fraction; tie/timeout is an accuracy error. No assigned response for omissions.",
        shuffle="499 fixed paired outcome permutations with seed zero, within class and original inner fold, "
                "moving all 5 levels of a source together. Tail fraction tests alignment against profile exchangeability, "
                "not a conditional independence test given baseline features. Three reused neural substreams and 30 "
                "sources limit precision. Report as descriptive ownTRAIN analysis only.",
        qualification="For each endpoint require positive pooled MSE gain and positive gain in all three folds "
                      "over both controls, positive augmented conflict coefficient in all three folds, and paired "
                      "shuffle tail at most .05 for both comparisons. A pass only motivates a separately registered "
                      "causal modulation control and provides no evidence that it preserves choice identity or omissions.",
        permutations=probe.PERMUTATIONS, seed=probe.SEED, new_model_fit=False, target_arrays_opened=False,
        held_outcomes_allowed=False, registration_process_seconds=process_time()-start, recorded_at=now()))


def directional_features(rates, durations):
    mean_rates = np.average(rates, axis=1, weights=durations)
    strength = mean_rates.sum(1)
    sorted_rates = np.sort(mean_rates, axis=1)
    margin = sorted_rates[:, -1] - sorted_rates[:, -2]
    centered = rates - rates.mean(2, keepdims=True)
    mass = np.linalg.norm(centered, axis=2) @ durations
    directed = np.linalg.norm(np.einsum("t,itk->ik", durations, centered), axis=1)
    require(np.all(directed <= mass + 1e-9) and np.isfinite(mass).all(), "Invalid centered vector triangle inequality")
    conflict = np.clip(1.-np.divide(directed, mass, out=np.ones_like(mass), where=mass > 0.), 0., 1.)
    return np.column_stack((strength, margin, conflict)), mass == 0.


def fixture():
    rates = np.array([[[4., 2., 0.], [0., 2., 4.]], [[4., 2., 0.], [4., 2., 0.]], [[0., 0., 0.], [0., 0., 0.]]])
    values, zero = directional_features(rates, np.ones(2))
    np.testing.assert_allclose(values, [[6.,0.,1.], [6.,2.,0.], [0.,0.,0.]], rtol=0., atol=1e-15)
    np.testing.assert_array_equal(zero, [False, False, True])
    shuffled, _ = directional_features(rates[:, :, [2, 0, 1]], np.ones(2))
    np.testing.assert_array_equal(values, shuffled)


def predictions(features, target_shuffles, cells, inner):
    y = target_shuffles
    predicted = {name: np.zeros_like(y) for name in NAMES}
    conflict_slopes = []
    for fold in range(3):
        train = np.flatnonzero(inner != fold)
        valid = np.flatnonzero(inner == fold)
        match = (cells[valid,None] == cells[None,train]).astype(float)
        self_match = (cells[train,None] == cells[None,train]).astype(float)
        require((match.sum(1) > 0.).all(), "Empty complementary TRAIN class/noise cell")
        match /= match.sum(1, keepdims=True)
        self_match /= self_match.sum(1, keepdims=True)
        y_train = y[:, train]
        reference = match @ y_train
        residual_y = y_train - self_match @ y_train
        predicted[NAMES[0]][:, valid] = reference
        residual_x = features[train] - self_match @ features[train]
        valid_x = features[valid] - match @ features[train]
        scale = np.sqrt(np.mean(residual_x ** 2, axis=0))
        require(np.all(scale > 1e-12), "A locked cue has no residual TRAIN variation")
        scale[:2] *= np.sqrt(2.)
        residual_x /= scale
        valid_x /= scale
        for width, arm in zip((2, 3), NAMES[1:], strict=True):
            x = residual_x[:, :width]
            gram = x.T @ x + probe.RIDGE * np.eye(width)
            weights = solve(gram, x.T, assume_a="pos") @ residual_y
            predicted[arm][:, valid] = np.clip(reference + valid_x[:, :width] @ weights, -1., 1.)
            if width == 3:
                conflict_slopes.append(weights[0, -1].tolist())
    return predicted, np.asarray(conflict_slopes)


def score(features, y, cells, inner, profiles):
    targets = y[probe.permutations(list(profiles.values()), len(y))]
    predicted, slopes = predictions(features, targets, cells, inner)
    results = {}
    for endpoint, name in enumerate(ENDPOINTS):
        losses = {arm: ((p-targets)**2)[..., endpoint] for arm, p in predicted.items()}
        candidate = losses[NAMES[2]]
        gains = {}
        for arm in NAMES[:2]:
            delta = losses[arm] - candidate
            pooled = delta.mean(1)
            gains[arm] = dict(pooled_MSE=float(pooled[0]), by_fold=[float(delta[0, inner == f].mean()) for f in range(3)],
                              paired_profile_shuffle_tail=float(np.mean(pooled >= pooled[0])))
        slopes_by_fold = slopes[:, endpoint].tolist()
        results[name] = dict(MSE={arm: float(loss[0].mean()) for arm, loss in losses.items()}, gains=gains,
            conflict_slopes_by_fold=slopes_by_fold, qualifies=bool(min(slopes_by_fold) > 0. and
            all(g["pooled_MSE"] > 0. and min(g["by_fold"]) > 0. and g["paired_profile_shuffle_tail"] <= .05
                for g in gains.values())))
    return results


def run(registration, digest, output):
    scope.source_scope(output)
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "locked_before_scoring"
                and not lock["held_outcomes_allowed"] and lock["sources"] == [bind(p) for p in SOURCES]
                and lock["prefix"] == physical_prefix(timing.RULE), "Exact prospective lock required")
        fixture()
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            inputs = lock["inputs"]
            refs = inputs["archive"]
            ids, sources, labels, noise, cells, inner = select_rows(refs["protocol"], inputs["worker"], refs["ownTRAIN_membership"])
            require(ids.tolist() == lock["image_indices"] and inner.tolist() == lock["grouped_folds"], "Locked groups differ")
            checked(inputs["historical_successful_repair"])
            with patch.object(neutral.Inventory, "__init__", inventory_repair.inventory_init), \
                    patch.object(neutral, "read_proof", schema_repair.compatible_read):
                sample, decisions, proof = neutral.physical(refs)
            require(len(decisions) == 450 and set(sample) == set(ids), "Exact R3 sample differs")
            for index, source, label, level in zip(ids, sources, labels, noise, strict=True):
                row = sample[index]
                require((row["source_id"], row["label"], row["noise_level"]) == (source, label, level), "R3 stimulus mismatch")
            with np.load(checked(refs["frozen_inputs"]), allow_pickle=False) as frozen:
                positions = {index: i for i, index in enumerate(frozen["index"])}
                selected = [positions[index] for index in ids]
                n = lock["prefix"]["complete_bins"]
                rates = frozen["physical_additional_rates_Hz"][selected, :n]
                lengths = frozen["bin_lengths_seconds"][:n]
            np.testing.assert_array_equal(np.rint(lengths / .0001).astype(int), np.diff(lock["prefix"]["boundary_ticks"]))
            require(np.isfinite(rates).all() and (rates >= 0.).all(), "Physical rate domain differs")
            features, zero = directional_features(rates, lengths)
            targets_opened = True
            with np.load(checked(refs["targets"]), allow_pickle=False) as targets:
                full = targets["full"]
            own_ids = np.flatnonzero(full.sum(1))
            require(full.shape == (540, 3) and len(own_ids) == 420 and set(ids) <= set(own_ids), "OwnTRAIN targets differ")
            exact = 20. * full[ids] / full[ids].sum(1, keepdims=True)
            np.testing.assert_allclose(exact, np.rint(exact), rtol=0., atol=1e-10)
            human = np.pad(np.rint(exact), ((0,0), (0,2)))
            native = np.eye(5)[[[decisions[repeat,index] for repeat in range(3)] for index in ids]].sum(1)
            disagreements = neutral.disagreement(human, native)
            prior = read(checked(inputs["prior"]))["results"]["all_150"]["macro"]
            np.testing.assert_allclose(disagreements[:, :2].mean(0), [prior["human_human"], prior["model_model"]], atol=1e-12, rtol=0.)
            row = np.arange(len(ids))
            correctness = native[row, labels]/3. - human[row, labels]/20.
            y = np.column_stack((disagreements[:, 4], correctness))
            results = score(features, y, cells, inner, group_profiles(sources, labels, noise, inner))
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_assay_complete", registration=bind(registration),
            metrics=results, qualifies_for_separate_causal_control=all(x["qualifies"] for x in results.values()),
            covered_native_paths=450, covered_images=150, human_rows=3000, original_source_fold_sizes=np.bincount(inner).tolist(),
            physical_replay=proof, prefix=lock["prefix"], zero_directional_mass_images=int(zero.sum()),
            pair_disagreement=dict(human=prior["human_human"], native=prior["model_model"]),
            mean_native_minus_human_correct_fraction=float(correctness.mean()), ties=int(native[:,3].sum()),
            timeouts=int(native[:,4].sum()), new_model_fit=False, new_native_paths=0, held_outcomes_read=False,
            ownTRAIN_targets_opened=True, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
            recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, new_native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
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
