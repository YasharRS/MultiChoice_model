"""Check whether relative regional first-spike timing predicts K3 human rival choices."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_k3_regional_increment as incremental
from tools import audit_goal39_raw_regional_signal as raw
from tools import audit_goal39_human_image_signal as human
from tools import goal39_k3_archive as archive
from tools import screen_goal37_k3_residual_information as protected

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from bridge import frozen_case_data
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


TASK = "3class"
OUT = probe.WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal40_k3_relative_regional_first_spike_onset_v1"
ARMS = ("class_noise", "regional_counts", "regional_counts_plus_onset")
HALF_SPLITS = 20
WRONG_PSEUDOCOUNT = .5
SOURCE_FILES = (Path(__file__), Path(probe.__file__), Path(incremental.__file__),
                Path(raw.__file__), Path(human.__file__), Path(archive.__file__),
                Path(protected.__file__), Path(frozen_case_data.__file__))


def participant_splits():
    rng = np.random.default_rng(0)
    return [rng.permutation(20).tolist() for _ in range(HALF_SPLITS)]


def source_scope(output):
    require(output.resolve().is_relative_to(OUT.resolve()) and output.parent.is_dir()
            and not output.exists(), "Use a fresh Goal40 path")


def register(output):
    source_scope(output)
    start = process_time()
    plan = protected.load_plan(archive.REGISTRATION, archive.REGISTRATION_SHA256)
    human_ref = bind(probe.OUT / "human_image_signal_registration_01.json")
    human_plan = read(checked(human_ref))
    protocol = plan["inputs"]["protocol"]
    require(human_plan["protocol"] == protocol and not human_plan["held_outcomes_allowed"],
            "Existing ownTRAIN trial and protocol provenance differs")
    manifest = bind(probe.WORK / "iterative_human_fit/20261031t201300z/frozen_case_analysis_3class/verified/comparison.json")
    digest, checkpoint = raw.MANIFESTS[TASK]
    require(manifest["sha256"] == digest and read(checked(manifest))["cases"]["trained"]["checkpoint_sha256"] == checkpoint,
            "Frozen pre-RFF first-event cache differs")
    inputs = dict(protected_plan=bind(archive.REGISTRATION), protocol=protocol,
                  worker=plan["inputs"]["worker_plan"], human_plan=human_ref,
                  trials=human_plan["trials"], visual_manifest=manifest)
    for ref in inputs.values():
        checked(ref)
    return save_new(output, dict(schema=SCHEMA, status="locked_before_scoring", task=TASK,
        context="source_0 ownTRAIN", sources=[bind(path) for path in SOURCE_FILES], inputs=inputs,
        ownTRAIN_signature=protected.SIGNATURE, participants=20, images=420, original_human_rows=8400,
        participant_half_orders=participant_splits(), participant_order="lexically sorted original ID, never exported",
        inner_assignment="original grouped source_0 three source folds, all five noises kept together",
        features="For each spatial region sum original first events across 400 channels per bin. Counts control: "
                 "three original physically weighted cumulative epochs and full-window presence flags. One fixed "
                 "relative onset: first-spike-count-weighted mean physical bin midpoint in each region minus the "
                 "image-wide first-event mean midpoint, expressed as fraction of evidence window. Empty regions "
                 "have relative onset zero; region presence is included in both arms. Feature construction is outcome blind.",
        arms=ARMS, kernel="Complementary TRAIN class/noise centering and RMS, unit mean diagonal per feature block. "
                          "The augmented kernel adds the normalized timing block while keeping the count block's "
                          "coefficient fixed at one. Ridge 1, same learner and clips in all feature arms.",
        scoring="Disjoint 10-person halves in both directions for every frozen order and disjoint source folds. "
                "Wrong-choice Brier weighted by held-half wrong response count, with 0.5 TRAIN prior count per "
                "wrong alternative. Difficulty guard is unweighted per-image squared correct-choice-fraction error.",
        gate="Positive pooled and all three source-fold wrong-choice Brier gains versus BOTH class/noise and "
             "matched counts. Pooled difficulty Brier may not worsen versus either. No held outcomes, GPU or native replay.",
        interpret="Uses true class only for offline stratification and endpoint definition. Full-window onset is "
                  "an offline diagnostic; any follow-up would require class-blind causal prefix qualification. "
                  "Overlapping participant splits are descriptive, not independent tests.",
        held_outcomes_allowed=False, targets_loaded=False, registration_process_seconds=process_time()-start,
        recorded_at=now()))


def stimulus_rows(protocol_ref, worker_ref):
    protocol = read(checked(protocol_ref))["tasks"][TASK]
    outer = protocol["folds"]["source"][0]
    worker = read(checked(worker_ref))
    original = next(row for row in worker["contexts"] if row["name"] == "source_0")
    allowed = set(outer["train_ids"])
    require(outer["fold"] == 0 and outer["train_signature"] == original["train_signature"] == protected.SIGNATURE
            and outer["train_rows"] == original["train_rows"] == 8400 and len(allowed) == 84
            and allowed.isdisjoint(outer["validation_ids"])
            and tuple(protocol["classes"]) == tuple(worker["features"]["classes"]) == protected.CLASSES,
            "Original source_0 TRAIN ownership differs")
    samples = worker["features"]["samples"]
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in allowed])
    selected = [samples[i] for i in ids]
    sources = np.array([row["source_id"] for row in selected])
    labels = np.array([row["label"] for row in selected])
    noise = np.array([row["noise_level"] for row in selected])
    require(len(samples) == 540 and len(ids) == 420 and set(sources) == allowed, "Wrong exact stimulus coverage")
    inner_map = probe.inner_assignment([dict(source_id=src, true_label_vision=int(label))
                                        for src, label in zip(sources, labels, strict=True)], "source", 3)
    inner = np.array([inner_map[src] for src in sources])
    cells = labels * len(probe.LEVELS) + np.array([probe.LEVELS.index(n) for n in noise])
    for src in allowed:
        mask = sources == src
        require(tuple(sorted(noise[mask])) == probe.LEVELS and len(set(labels[mask])) == 1,
                "Complete grouped five-noise stimulus profile required")
    for fold, saved in enumerate(original["inner_partitions"]):
        require(saved["fold"] == fold and saved["train_rows"] == int((inner != fold).sum()) * 20
                and saved["validation_rows"] == int((inner == fold).sum()) * 20,
                "Original inner source support differs")
    np.testing.assert_array_equal(np.bincount(cells), np.full(15, 28))
    return ids, sources, labels, noise, cells, inner, allowed


def relative_onset(events, midpoints):
    mass = events.sum(axis=1)
    moment = np.einsum("itr,t->ir", events, midpoints)
    global_mass = mass.sum(1, keepdims=True)
    global_mean = np.divide(moment.sum(1, keepdims=True), global_mass,
                            out=np.zeros_like(global_mass), where=global_mass > 0.)
    regional_mean = np.divide(moment, mass, out=np.zeros_like(mass), where=mass > 0.)
    return np.where(mass > 0., regional_mean - global_mean, 0.)


def spatial_features(verified, ids, sources, labels, noise):
    loaded = frozen_case_data.load_case(verified, "trained", "test_noisy", "regional_sum")
    require(tuple(loaded["classes"]) == protected.CLASSES, "Frozen visual class order differs")
    for index, src, label, level in zip(ids, sources, labels, noise, strict=True):
        row = loaded["rows"][index]
        require((row["row_index"], row["source_id"], row["label"], row["noise_level"]) ==
                (index, src, label, level), "Regional cache and human image identity differ")
    event_rows = (ids[:, None] * 30 + np.arange(30)).ravel()
    feature_columns = np.arange(3600)
    spatial_pool = sparse.csr_matrix((np.ones(3600), (feature_columns, feature_columns % 9)), shape=(3600, 9))
    selected = loaded["matrices"]["times"][event_rows]
    events = (selected @ spatial_pool).toarray().reshape(len(ids), 30, 9)
    require(np.all(events >= 0.) and np.array_equal(events, np.rint(events))
            and np.array_equal(events.ravel().reshape(-1, 9).sum(1), np.asarray(selected.sum(axis=1)).ravel()),
            "Spatial pooling must conserve exact first-event counts in every ordered bin")
    del loaded, selected
    # The protected t11 50–1050 ms input has 30 bins rounded to dt=.1 ms.
    boundaries = np.rint(np.linspace(50., 1050., 31) / .1)
    lengths = np.diff(boundaries)
    midpoints = (.5 * (boundaries[:-1] + boundaries[1:]) - boundaries[0]) / (boundaries[-1] - boundaries[0])
    cumulative = events.cumsum(axis=1)
    active = events.sum(1) > 0.
    counts = np.concatenate([np.average(cumulative[:, a:b], weights=lengths[a:b], axis=1)
                             for a, b in probe.EPOCHS] + [active], axis=1)
    timing = relative_onset(events, midpoints)
    np.testing.assert_allclose((timing * events.sum(1)).sum(1), 0., atol=1e-9, rtol=0.)
    require(np.all(timing[~active] == 0.) and np.any(timing != 0.), "Empty region or degenerate timing feature")
    return counts, timing, {str(float(level)): dict(images=int((noise == level).sum()),
        inactive_regions=int((~active[noise == level]).sum()), empty_images=int((~active[noise == level].any(1)).sum()))
        for level in probe.LEVELS}


def split_operators(counts, timing, labels, cells, inner):
    for label in range(3):
        for fold in range(3):
            train = np.flatnonzero((labels == label) & (inner != fold))
            valid = np.flatnonzero((labels == label) & (inner == fold))
            prior = (cells[valid, None] == cells[None, train]).astype(float)
            require((prior.sum(1) > 0).all(), "Empty complementary TRAIN class/noise cell")
            prior /= prior.sum(1, keepdims=True)
            train_cells = (cells[train, None] == cells[None, train]).astype(float)
            train_cells /= train_cells.sum(1, keepdims=True)
            count_kernel = incremental.normalized_kernels(counts, train, valid, prior, train_cells)
            timing_kernel = incremental.normalized_kernels(timing, train, valid, prior, train_cells)
            combined = tuple(a + b for a, b in zip(count_kernel, timing_kernel, strict=True))
            yield label, fold, train, valid, prior, train_cells, (count_kernel, combined)


def scores(counts, timing, labels, cells, inner, choices, orders):
    operators = list(split_operators(counts, timing, labels, cells, inner))
    shape = (2 * len(orders), 3)
    wrong_errors = {arm: np.zeros(shape) for arm in ARMS}
    difficulty_errors = {arm: np.zeros(shape) for arm in ARMS}
    wrong_mass = np.zeros(shape)
    image_mass = np.zeros(shape)
    for partition, order in enumerate(orders):
        first = choices[order[:10]].sum(0)
        second = choices[order[10:]].sum(0)
        for direction, (learn, evaluate) in enumerate(((first, second), (second, first))):
            index = 2 * partition + direction
            for label, fold, train, valid, prior, train_cells, kernels in operators:
                alternatives = np.flatnonzero(np.arange(3) != label)
                wrong_learn = learn[train][:, alternatives]
                wrong_evaluate = evaluate[valid][:, alternatives]
                mass_learn = wrong_learn.sum(1)
                mass_evaluate = wrong_evaluate.sum(1)
                used = mass_learn > 0.
                require(used.any(), "Missing wrong trials in the predicting half")
                train_wrong_prior = train_cells @ wrong_learn
                valid_wrong_prior = prior @ wrong_learn
                base_learn = ((train_wrong_prior[:, 0] + WRONG_PSEUDOCOUNT) /
                              (train_wrong_prior.sum(1) + 2 * WRONG_PSEUDOCOUNT))
                base_wrong = ((valid_wrong_prior[:, 0] + WRONG_PSEUDOCOUNT) /
                              (valid_wrong_prior.sum(1) + 2 * WRONG_PSEUDOCOUNT))
                learn_wrong = wrong_learn[used, 0] / mass_learn[used]
                evaluate_wrong = np.divide(wrong_evaluate[:, 0], mass_evaluate,
                                            out=np.zeros(len(valid)), where=mass_evaluate > 0.)
                learn_correct = learn[train, label] / 10.
                evaluate_correct = evaluate[valid, label] / 10.
                base_correct = prior @ learn_correct
                correct_residual = learn_correct - train_cells @ learn_correct
                predictions = [(base_wrong, base_correct)]
                for gram, cross in kernels:
                    wrong_matrix = gram[np.ix_(used, used)].copy()
                    wrong_matrix.flat[::len(wrong_matrix)+1] += probe.RIDGE * mass_learn[used].mean() / mass_learn[used]
                    wrong_residual = solve(wrong_matrix, learn_wrong - base_learn[used], assume_a="pos")
                    correct_matrix = gram.copy()
                    correct_matrix.flat[::len(gram)+1] += probe.RIDGE
                    correct_adjustment = solve(correct_matrix, correct_residual, assume_a="pos")
                    predictions.append((np.clip(base_wrong + cross[:, used] @ wrong_residual, 0., 1.),
                                        np.clip(base_correct + cross @ correct_adjustment, 0., 1.)))
                for arm, (p_wrong, p_correct) in zip(ARMS, predictions, strict=True):
                    wrong_errors[arm][index, fold] += np.sum(2 * mass_evaluate * (p_wrong - evaluate_wrong) ** 2)
                    difficulty_errors[arm][index, fold] += np.sum((p_correct - evaluate_correct) ** 2)
                wrong_mass[index, fold] += mass_evaluate.sum()
                image_mass[index, fold] += len(valid)
    require((wrong_mass > 0).all() and (image_mass > 0).all(), "Participant-half scoring coverage differs")
    require(np.array_equal(image_mass.sum(1), np.full(shape[0], len(labels))), "Each image must score once per direction")
    wrong = {arm: float(err.sum() / wrong_mass.sum()) for arm, err in wrong_errors.items()}
    difficulty = {arm: float(err.sum() / image_mass.sum()) for arm, err in difficulty_errors.items()}
    candidate = ARMS[2]
    gains = {}
    for control in ARMS[:2]:
        delta = wrong_errors[control] - wrong_errors[candidate]
        gains[control] = dict(pooled_wrong_Brier=wrong[control]-wrong[candidate],
            source_fold_wrong_Brier=(delta.sum(0) / wrong_mass.sum(0)).tolist(),
            positive_split_directions=int(np.count_nonzero(delta.sum(1) > 0)),
            pooled_difficulty_Brier=difficulty[control]-difficulty[candidate])
    qualified = all(g["pooled_wrong_Brier"] > 0. and min(g["source_fold_wrong_Brier"]) > 0.
                    and g["pooled_difficulty_Brier"] >= 0. for g in gains.values())
    return dict(wrong_choice_Brier=wrong, difficulty_Brier=difficulty, gain_over_control=gains,
                wrong_response_mass_by_fold=wrong_mass.sum(0).astype(int).tolist(), split_directions=shape[0],
                qualifies_class_blind_causal_followup=qualified)


def run(registration, digest, output):
    source_scope(output)
    start = process_time()
    wall = perf_counter()
    targets_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
                and lock["status"] == "locked_before_scoring" and lock["sources"] == [bind(p) for p in SOURCE_FILES]
                and lock["participant_half_orders"] == participant_splits() and not lock["held_outcomes_allowed"],
                "Exact prospective registration and fixed participant splits required")
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            refs = lock["inputs"]
            ids, sources, labels, noise, cells, inner, allowed = stimulus_rows(refs["protocol"], refs["worker"])
            counts, timing, occupancy = spatial_features(checked(refs["visual_manifest"]), ids, sources, labels, noise)
            targets_opened = True
            choices = human.responses(checked(refs["trials"]), TASK, ids, sources, noise, labels, allowed)
            metrics = scores(counts, timing, labels, cells, inner, choices, lock["participant_half_orders"])
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_diagnostic_complete",
            registration=bind(registration), metrics=metrics, occupancy_by_noise=occupancy,
            count_features=counts.shape[1], timing_features=timing.shape[1], images=len(ids),
            human_rows=len(ids)*20, ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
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
