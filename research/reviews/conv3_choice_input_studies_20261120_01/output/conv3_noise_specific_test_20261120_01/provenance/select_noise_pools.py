"""Select complementary, positive Conv3 neuron pools separately at every TEST noise.

The delivered pools are descriptive fits to the requested TEST images. Five
object-held folds rerun the complete selection as a separate diagnostic.
"""
from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "work/joint_conv3_wang_20261114_v3"
OUTPUT = ROOT / "output/conv3_noise_specific_test_20261120_01"
LEVELS = (.68, .74, .80, .86, .92)
MAX_SIZE = 128
SWAP_ROUNDS = 2
SWAP_REMOVALS = 4
TOL = 1e-12


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_key(aucs):
    return float(np.min(aucs)), float(np.mean(aucs))


def better(a, b):
    return a[0] > b[0] + TOL or (abs(a[0]-b[0]) <= TOL and a[1] > b[1] + TOL)


def equal(a, b):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1])) <= TOL


def pair_aucs(scores, labels, target, k):
    own = scores[labels == target]
    output = []
    for rival in range(k):
        if rival == target:
            continue
        other = scores[labels == rival]
        difference = own[:, None] - other[None, :]
        output.append(float(((difference > 0) + .5*(difference == 0)).mean()))
    return np.asarray(output)


def all_addition_aucs(scores, matrix, labels, target, k):
    """Exact AUC of score + every binary candidate, without a candidate shortlist.

    Only pairs whose integer score difference is -1, 0, or +1 can change rank.
    For differences 0, +1, -1 the change in twice the concordance is respectively
    a-b, -(1-a)b, and a(1-b), where a/b are target/rival candidate events.
    Matrix products evaluate these identities for every candidate at once.
    """
    own_mask = labels == target
    own = matrix[own_mask]
    own_score = scores[own_mask]
    output = []
    for rival in range(k):
        if rival == target:
            continue
        other_mask = labels == rival
        other = matrix[other_mask]
        difference = own_score[:, None] - scores[other_mask][None, :]
        zero, plus, minus = (difference == v for v in (0, 1, -1))
        base = int((2*(difference > 0) + (difference == 0)).sum())
        cross = (plus.astype(np.float32)-minus.astype(np.float32)) @ other
        gain = ((zero.sum(1)+minus.sum(1)).astype(np.float32) @ own
                - (zero.sum(0)+plus.sum(0)).astype(np.float32) @ other
                + np.sum(own*cross, axis=0))
        # These are exact integer sums in float32, well below 2**24.
        assert np.all(gain == np.rint(gain))
        output.append((base+gain.astype(np.float64))/(2*len(own)*len(other)))
    return np.stack(output, axis=1)


def ordered_candidates(binary, labels, target, k):
    means = np.stack([binary[labels == c].mean(0) for c in range(k)])
    other = np.delete(means, target, axis=0)
    margin = means[target]-other.max(0)
    singleton = .5+.5*(means[target, :, None]-other.T)
    low, average = singleton.min(1), singleton.mean(1)
    ids = np.arange(binary.shape[1])
    ranking = np.lexsort((ids, -means[target], -average, -low))
    best = int(ranking[0])
    positive = ranking[margin[ranking] > TOL]
    if not len(positive):
        positive = np.array([best])
    # Remove redundant event patterns. Ranking determines the representative.
    _, first = np.unique(np.packbits(binary[:, positive].T, axis=1), axis=0, return_index=True)
    candidates = positive[np.sort(first)]
    assert int(candidates[0]) == best
    return candidates, best, means, singleton, int(np.count_nonzero(margin > TOL))


def choose_addition(scores, matrix, labels, target, k, support, candidates, means):
    aucs = all_addition_aucs(scores, matrix, labels, target, k)
    low, average = aucs.min(1), aucs.mean(1)
    allowed = np.ones(len(candidates), dtype=bool)
    allowed[support] = False
    if not allowed.any():
        return None
    ids = np.flatnonzero(allowed)
    max_low = low[ids].max()
    ids = ids[np.abs(low[ids]-max_low) <= TOL]
    max_mean = average[ids].max()
    ids = ids[np.abs(average[ids]-max_mean) <= TOL]
    # Equal-AUC choices use greater response to the intended class, then ID.
    if len(ids) > 1:
        own = means[target, candidates[ids]]
        ids = ids[np.abs(own-own.max()) <= TOL]
    chosen = int(ids[np.argmin(candidates[ids])])
    return chosen, aucs[chosen]


def fit_pool(binary, labels, target, k):
    candidates, seed, means, singletons, positive_count = ordered_candidates(binary, labels, target, k)
    matrix = np.ascontiguousarray(binary[:, candidates], dtype=np.float32)
    support = [0]
    scores = matrix[:, 0].astype(np.int16)
    aucs = pair_aucs(scores, labels, target, k)
    trace = [dict(action="best_single_neuron", neuron_id_0=seed, size=1,
                  worst_rival_auc=float(aucs.min()), mean_rival_auc=float(aucs.mean()))]
    cap_reached = False

    def add_until_local_maximum():
        nonlocal scores, aucs, cap_reached
        while len(support) < MAX_SIZE:
            candidate = choose_addition(scores, matrix, labels, target, k, support, candidates, means)
            if candidate is None or not better(metric_key(candidate[1]), metric_key(aucs)):
                return
            add, aucs = candidate
            support.append(add)
            scores = scores + matrix[:, add].astype(np.int16)
            trace.append(dict(action="conditional_add", neuron_id_0=int(candidates[add]), size=len(support),
                              worst_rival_auc=float(aucs.min()), mean_rival_auc=float(aucs.mean())))
        cap_reached = True

    def prune():
        nonlocal scores, aucs
        changed = True
        while changed and len(support) > 1:
            changed = False
            for remove in list(reversed(support[1:])):
                trial = scores-matrix[:, remove].astype(np.int16)
                trial_auc = pair_aucs(trial, labels, target, k)
                if better(metric_key(trial_auc), metric_key(aucs)) or equal(metric_key(trial_auc), metric_key(aucs)):
                    support.remove(remove)
                    scores, aucs = trial, trial_auc
                    trace.append(dict(action="remove_redundant", neuron_id_0=int(candidates[remove]), size=len(support),
                                      worst_rival_auc=float(aucs.min()), mean_rival_auc=float(aucs.mean())))
                    changed = True

    add_until_local_maximum()
    prune()
    for _ in range(SWAP_ROUNDS):
        if len(support) <= 1 or equal(metric_key(aucs), (1., 1.)):
            break
        drops = []
        for remove in support[1:]:
            trial = scores-matrix[:, remove].astype(np.int16)
            drops.append((metric_key(pair_aucs(trial, labels, target, k)), remove))
        drops.sort(reverse=True)
        winner = None
        for _, remove in drops[:SWAP_REMOVALS]:
            base = scores-matrix[:, remove].astype(np.int16)
            remaining = [s for s in support if s != remove]
            replacement = choose_addition(base, matrix, labels, target, k, remaining, candidates, means)
            if replacement is None:
                continue
            add, trial_auc = replacement
            if better(metric_key(trial_auc), metric_key(aucs)) and (winner is None or better(metric_key(trial_auc), metric_key(winner[2]))):
                winner = remove, add, trial_auc, base
        if winner is None:
            break
        remove, add, aucs, base = winner
        support.remove(remove)
        support.append(add)
        scores = base+matrix[:, add].astype(np.int16)
        trace.append(dict(action="conditional_swap", removed_neuron_id_0=int(candidates[remove]),
                          neuron_id_0=int(candidates[add]), size=len(support),
                          worst_rival_auc=float(aucs.min()), mean_rival_auc=float(aucs.mean())))
        add_until_local_maximum()
        prune()
    # Final all-candidate audit; pruning can expose an improving addition.
    for _ in range(2*MAX_SIZE):
        add_until_local_maximum()
        prune()
        audit = choose_addition(scores, matrix, labels, target, k, support, candidates, means)
        no_improving_addition = audit is None or not better(metric_key(audit[1]), metric_key(aucs))
        if no_improving_addition or len(support) >= MAX_SIZE:
            break
    assert no_improving_addition or cap_reached
    neurons = candidates[support]
    assert seed in neurons and len(np.unique(neurons)) == len(neurons)
    np.testing.assert_array_equal(scores, binary[:, neurons].sum(1))
    direct = pair_aucs(scores, labels, target, k)
    np.testing.assert_allclose(aucs, direct, atol=TOL, rtol=0)
    for index, rival in enumerate(c for c in range(k) if c != target):
        keep = (labels == target) | (labels == rival)
        np.testing.assert_allclose(aucs[index], roc_auc_score(labels[keep] == target, scores[keep]), atol=TOL, rtol=0)
    return dict(neurons=neurons, best_single=seed, means=means, singletons=singletons,
        positive_count=positive_count, distinct_positive_patterns=len(candidates), aucs=aucs,
        singleton_aucs=singletons[seed], trace=trace, size_cap_reached=cap_reached,
        no_improving_single_addition_in_entire_positive_layer=no_improving_addition)


def verify_formula():
    rng = np.random.default_rng(20261120)
    for k in (3, 4):
        labels = np.repeat(np.arange(k), np.arange(k)+3)
        matrix = rng.integers(0, 2, (len(labels), 47), dtype=np.int16).astype(np.float32)
        for target in range(k):
            for _ in range(3):
                scores = rng.integers(0, 6, len(labels), dtype=np.int16)
                analytic = all_addition_aucs(scores, matrix, labels, target, k)
                brute = np.stack([pair_aucs(scores+matrix[:, j], labels, target, k) for j in range(matrix.shape[1])])
                np.testing.assert_allclose(analytic, brute, rtol=0, atol=TOL)
    print(json.dumps(dict(check="exact_all_candidate_auc_formula", status="passed")), flush=True)


def coordinate(neuron):
    return dict(neuron_id_0=int(neuron), neuron_id_1=int(neuron)+1,
                channel_0=int(neuron)//225, row_0=int(neuron)%225//15, column_0=int(neuron)%15,
                channel_1=int(neuron)//225+1, row_1=int(neuron)%225//15+1, column_1=int(neuron)%15+1)


def input_data(task):
    sys.path.insert(0, str(ROOT / "tools"))
    from joint_fit_connector import load_data
    old_rows, bank = load_data(ROOT, task, "neuron", SOURCE)
    path = SOURCE / "extraction" / f"first_bin_{task}.json"
    manifest = read(path)
    with np.load(SOURCE / f"conv3_first_bin_{task}.npz", allow_pickle=False) as arrays:
        assert arrays["manifest_sha256"].item() == digest(path)
    assert manifest["checkpoint"] == bank.provenance["checkpoint"]
    assert len(old_rows) == len(manifest["rows"]) == {"3class":540,"4class":720}[task]
    data_root = ROOT / "work/conv3_stdp_validated_selectivity/eth_animal_v32"
    folder = data_root / {"3class":"3-class_sim/3-class_sim", "4class":"4-class/4-class"}[task] / "test_noisy"
    image_rows = []
    for row, reference in zip(manifest["rows"], old_rows):
        assert row["source_id"] == reference["source_id"] and row["label"] == reference["label"]
        assert row["noise"] == reference["noise_level"] and row["image_sha256"] == reference["input"]["image_sha256"]
        image = folder / row["relative_path"]
        assert digest(image) == row["image_sha256"]
        obj = row["source_id"].split("-", 1)[0]
        image_rows.append(dict(task=task, index=row["index"], source_id=row["source_id"], object_id=obj,
            class_id=row["label"], class_name=manifest["checkpoint"]["classes"][row["label"]],
            noise=row["noise"], image_sha256=row["image_sha256"], image_path=str(image)))
    labels = np.array([row["class_id"] for row in image_rows])
    noise = np.array([row["noise"] for row in image_rows])
    objects = np.array([row["object_id"] for row in image_rows])
    classes = manifest["checkpoint"]["classes"]
    assert all(np.count_nonzero((labels==c)&(noise==lv)) == 36 for c in range(len(classes)) for lv in LEVELS)
    assert all(len({row["noise"] for row in image_rows if row["source_id"]==source})==5 for source in set(row["source_id"] for row in image_rows))
    provenance = dict(**bank.provenance, extraction_manifest=str(path), extraction_manifest_sha256=digest(path),
        all_original_image_hashes_verified=True, original_noisy_test_images=len(image_rows),
        first_event_features=90000, geometry=[30,400,15,15], full_gpu_inference_already_archived=True,
        fresh_full_inference_this_analysis=False,
        local_cpu_benchmark_used_for_selection=False)
    return bank.first_bin, labels, noise, objects, classes, image_rows, provenance


def object_folds(labels, objects, k):
    assignments = np.full(len(labels), -1, dtype=int)
    memberships = []
    for c in range(k):
        group = np.unique(objects[labels==c])
        assert len(group) >= 5
        for fold, held in enumerate(np.array_split(group, 5)):
            assignments[np.isin(objects, held)] = fold
            memberships.append(dict(class_id=c, fold=fold, held_objects=held.tolist()))
    assert (assignments >= 0).all()
    return assignments, memberships


def pool_statistics(binary, labels, neurons, target, classes):
    fractions = binary[:, neurons].mean(1)
    means = [float(fractions[labels==c].mean()) for c in range(len(classes))]
    aucs = pair_aucs(fractions, labels, target, len(classes))
    other = [means[c] for c in range(len(classes)) if c != target]
    return dict(worst_rival_auc=float(aucs.min()), mean_rival_auc=float(aucs.mean()),
        auc_by_rival={classes[c]:float(a) for c,a in zip((c for c in range(len(classes)) if c!=target), aucs)},
        mean_fraction_by_image_class=dict(zip(classes, means)),
        own_minus_strongest_rival_mean=means[target]-max(other))


def bin_counts(first, neurons):
    values = first[:, neurons].astype(np.int32)
    offsets = 31*np.arange(len(first), dtype=np.int32)[:, None]
    result = np.bincount((values+offsets).ravel(), minlength=len(first)*31).reshape(len(first),31)[:,1:]
    assert np.all(result.sum(1) <= len(neurons))
    return result.astype(np.uint16)


def run(task):
    started = time.monotonic()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / task
    destination.mkdir(exist_ok=True)
    first, labels, noise, objects, classes, image_rows, provenance = input_data(task)
    binary = first > 0
    k = len(classes)
    assignment, memberships = object_folds(labels, objects, k)
    csv_write(destination / "all_test_images.csv", image_rows)
    write(destination / "input_provenance.json", provenance)
    write(destination / "held_object_memberships.json", memberships)
    final, selected_rows, summaries, cv_rows, cv_models = [], [], [], [], []
    specific_counts = np.zeros((len(first),30,k), dtype=np.uint16)
    specific_fraction = np.zeros((len(first),30,k), dtype=np.float32)
    held_scores = np.zeros((len(first),k), dtype=np.float32)
    for level in LEVELS:
        positions = np.flatnonzero(noise == level)
        local, y = binary[positions], labels[positions]
        for target, name in enumerate(classes):
            fit = fit_pool(local, y, target, k)
            neurons = fit["neurons"]
            stats = pool_statistics(local, y, neurons, target, classes)
            single_stats = pool_statistics(local, y, np.array([fit["best_single"]]), target, classes)
            entry = dict(class_id=target, class_name=name, noise=level, n_images=len(local), n_own_images=36,
                neuron_count=len(neurons), best_single_neuron=coordinate(fit["best_single"]),
                neuron_ids_0=neurons.tolist(), equal_weight_per_neuron=1./len(neurons),
                metrics=stats, best_single_metrics=single_stats,
                eligible_positive_neurons=fit["positive_count"], distinct_positive_activity_patterns=fit["distinct_positive_patterns"],
                no_improving_single_addition_in_entire_positive_layer=fit["no_improving_single_addition_in_entire_positive_layer"],
                size_cap_reached=fit["size_cap_reached"], search_trace=fit["trace"])
            for rank, neuron in enumerate(neurons,1):
                means = fit["means"][:,neuron]
                selected_rows.append(dict(task=task, class_name=name, noise_percent=int(round(100*level)),
                    selection_order=rank, **coordinate(neuron), is_best_single=int(neuron)==fit["best_single"],
                    own_event_probability=float(means[target]),
                    strongest_rival_event_probability=float(np.delete(means,target).max()),
                    worst_rival_single_neuron_auc=float(fit["singletons"][neuron].min()),
                    equal_pool_weight=1./len(neurons),
                    **{f"event_probability_{c}":float(v) for c,v in zip(classes,means)}))
            counts = bin_counts(first[positions], neurons)
            specific_counts[positions,:,target] = counts
            specific_fraction[positions,:,target] = counts/len(neurons)
            numerator = np.zeros(k-1)
            denominator = np.zeros(k-1, dtype=int)
            fold_sizes = []
            for fold in range(5):
                train = assignment[positions] != fold
                held = ~train
                assert set(objects[positions[train]]).isdisjoint(set(objects[positions[held]]))
                crossfit = fit_pool(local[train], y[train], target, k)
                support = crossfit["neurons"]
                score = local[held][:,support].mean(1)
                held_scores[positions[held],target] = score
                held_auc = pair_aucs(score, y[held], target, k)
                pair_counts = np.array([np.count_nonzero(y[held]==target)*np.count_nonzero(y[held]==rival)
                                        for rival in range(k) if rival!=target])
                assert (pair_counts > 0).all()
                numerator += held_auc*pair_counts
                denominator += pair_counts
                fold_sizes.append(len(support))
                cv_rows.append(dict(task=task, class_name=name, noise_percent=int(round(100*level)), fold=fold,
                    training_images=int(train.sum()), held_images=int(held.sum()), neuron_count=len(support),
                    held_worst_rival_auc=float(held_auc.min()), held_mean_rival_auc=float(held_auc.mean()),
                    **{f"held_auc_{classes[rival]}":float(v) for rival,v in zip((rival for rival in range(k) if rival!=target),held_auc)}))
                cv_models.append(dict(class_name=name, noise=level, fold=fold,
                    best_single_neuron_id_0=crossfit["best_single"] if "best_single" in crossfit else None,
                    neuron_ids_0=support.tolist(), held_row_indices=positions[held].tolist(),
                    selected_only_from_training_objects=True,
                    size_cap_reached=crossfit["size_cap_reached"]))
            held_auc = numerator/denominator
            entry["held_object_diagnostic"] = dict(folds=5, weighted_within_fold_pair_auc_by_rival={classes[rival]:float(v) for rival,v in zip((rival for rival in range(k) if rival!=target),held_auc)},
                worst_rival_auc=float(held_auc.min()), mean_rival_auc=float(held_auc.mean()),
                fold_pool_sizes=fold_sizes, selection_recomputed_in_every_fold=True,
                interpretation="Held objects for pool selection only; the frozen SNN previously saw other views of these objects.")
            final.append(entry)
            summary = dict(task=task, class_name=name, noise_percent=int(round(100*level)), neuron_count=len(neurons),
                best_single_neuron_id_0=fit["best_single"], best_single_worst_rival_auc=single_stats["worst_rival_auc"],
                pool_worst_rival_auc=stats["worst_rival_auc"], pool_mean_rival_auc=stats["mean_rival_auc"],
                held_object_worst_rival_auc=float(held_auc.min()), held_object_mean_rival_auc=float(held_auc.mean()),
                own_mean_fraction=stats["mean_fraction_by_image_class"][name],
                strongest_rival_mean_fraction=max(v for c,v in stats["mean_fraction_by_image_class"].items() if c!=name),
                full_layer_addition_audit_passed=fit["no_improving_single_addition_in_entire_positive_layer"])
            summaries.append(summary)
            progress = dict(task=task, stage="noise_specific_pools_and_object_held_validation", completed=len(final), total=5*k,
                            last_result=summary, elapsed_s=round(time.monotonic()-started,2))
            write(HERE / f"selection_progress_{task}.json", progress)
            write(destination / "per_noise_pools.partial.json", final)
            print(json.dumps(progress), flush=True)
    write(destination / "per_noise_pools.json", final)
    write(destination / "held_object_models.json", cv_models)
    csv_write(destination / "selected_neurons.csv", selected_rows)
    csv_write(destination / "noise_summary.csv", summaries)
    # Fold CSVs have target-specific columns, so use the union of all field names.
    fields = list(dict.fromkeys(key for row in cv_rows for key in row))
    csv_write(destination / "held_object_fold_metrics.csv", [{key:row.get(key,"") for key in fields} for row in cv_rows])
    unions, union_summary = [], []
    union_counts = np.zeros_like(specific_counts)
    union_fraction = np.zeros_like(specific_fraction)
    weight_arrays = {}
    for target,name in enumerate(classes):
        groups = [entry for entry in final if entry["class_id"] == target]
        union = np.unique(np.concatenate([entry["neuron_ids_0"] for entry in groups]))
        best = {str(entry["noise"]):entry["best_single_neuron"]["neuron_id_0"] for entry in groups}
        assert set(best.values()).issubset(set(union.tolist()))
        weights = np.zeros((5,len(union)),dtype=np.float64)
        for j,entry in enumerate(groups):
            weights[j,np.isin(union,entry["neuron_ids_0"])] = 1./entry["neuron_count"]
            assert np.isclose(weights[j].sum(),1.)
        weight_arrays[f"{name}_neuron_ids_0"] = union
        weight_arrays[f"{name}_weights_by_noise"] = weights
        counts = bin_counts(first,union)
        union_counts[:,:,target] = counts
        union_fraction[:,:,target] = counts/len(union)
        evaluations = []
        for level in LEVELS:
            positions = noise == level
            stats = pool_statistics(binary[positions],labels[positions],union,target,classes)
            evaluations.append(dict(noise=level,**stats))
            union_summary.append(dict(task=task,class_name=name,noise_percent=int(round(100*level)),
                union_neuron_count=len(union),uniform_union_worst_rival_auc=stats["worst_rival_auc"],
                uniform_union_mean_rival_auc=stats["mean_rival_auc"]))
        unions.append(dict(class_name=name,neuron_count=len(union),neuron_ids_0=union.tolist(),
            best_single_neuron_id_0_by_noise=best,includes_best_single_for_every_noise=True,
            neurons=[dict(**coordinate(neuron),selected_at_noise=[entry["noise"] for entry in groups if int(neuron) in entry["neuron_ids_0"]]) for neuron in union],
            uniform_union_metrics_by_noise=evaluations,
            weights_file="pool_weights.npz",noise_specific_weights_key=f"{name}_weights_by_noise"))
    write(destination / "class_unions.json",unions)
    csv_write(destination / "uniform_union_summary.csv",union_summary)
    np.savez_compressed(destination / "pool_weights.npz", levels=np.array(LEVELS),classes=np.array(classes),
        checkpoint_sha256=provenance["checkpoint"]["checkpoint_sha256"],
        activation_sha256=provenance["checkpoint"]["activation_sha256"],
        geometry=np.array([30,400,15,15]), **weight_arrays)
    np.savez_compressed(destination / "pool_activity_all_test.npz", classes=np.array(classes),noise=noise,labels=labels,
        source_id=np.array([row["source_id"] for row in image_rows]), object_id=objects,fold=assignment,
        specific_pool_first_event_counts=specific_counts,specific_pool_fraction_by_bin=specific_fraction,
        uniform_union_first_event_counts=union_counts,uniform_union_fraction_by_bin=union_fraction,
        held_object_score_fraction=held_scores)
    # Replay released masks independently of the bin-count export.
    for level_index,level in enumerate(LEVELS):
        positions=noise==level
        for target,name in enumerate(classes):
            ids=weight_arrays[f"{name}_neuron_ids_0"]
            expected=binary[positions][:,ids] @ weight_arrays[f"{name}_weights_by_noise"][level_index]
            np.testing.assert_allclose(specific_fraction[positions,:,target].sum(1),expected,rtol=0,atol=2e-7)
    receipt=dict(schema="conv3_noise_specific_test_pool_selection_v1",status="complete_verified",task=task,
        model_case="frozen_trained_K8_with_saved_channel_thresholds",classes=classes,
        original_noisy_test_images=len(first),noise_levels=list(LEVELS),n_class_noise_pools=len(final),
        union_neuron_counts={entry["class_name"]:entry["neuron_count"] for entry in unions},
        all_original_image_sha256_verified=True,all_spatial_rows_match_archived_gpu_pooled_counts=True,
        all_neurons_searched=90000,selection_uses_requested_test_labels=True,
        delivered_pool_performance="descriptive_in_sample_TEST_selection",
        validation="Five physical-object folds rerun the identical complete pool-selection algorithm; no held labels enter selection.",
        frozen_snn_object_history="Frozen SNN previously saw other views of these physical objects.",
        main_objective="Lexicographically maximize minimum pairwise class-vs-rival AUROC, then mean pairwise AUROC.",
        pooling="Equal nonnegative weights, first-event presence over 30 ordered latency bins.",
        search="All 90000 neurons ranked; positive worst-rival-margin candidates deduplicated by event pattern; exact all-candidate conditional forward AUC; prune; two swap rounds over four leave-one-out removal candidates.",
        optimality="Best found under the stated greedy/swap search; global combinatorial optimality is not claimed.",
        maximum_pool_size_guard=MAX_SIZE,any_size_cap_reached=any(entry["size_cap_reached"] for entry in final),
        all_full_layer_single_addition_audits_passed=all(entry["no_improving_single_addition_in_entire_positive_layer"] for entry in final),
        union_contains_best_single_for_every_noise=all(entry["includes_best_single_for_every_noise"] for entry in unions),
        noise_specific_readout_requires_noise_level=True,uniform_union_does_not_require_noise_level=True,
        snn_training=False,wang_simulated=False,human_behavior_used=False,
        response_units="Fraction of selected neurons emitting one first event; temporal bins are not milliseconds and counts are not Hz.",
        formula_check="Passed random unequal-class-size comparisons against brute-force pair concordance.",
        scipy_sklearn_auc_recheck="Every full-data final pool checked against sklearn.metrics.roc_auc_score.",
        mask_activity_reconstruction="All released per-noise masks reproduce exported temporal response fractions.",
        input_provenance_sha256=digest(destination/"input_provenance.json"),code_sha256=digest(__file__),
        files=[dict(name=path.name,sha256=digest(path),bytes=path.stat().st_size) for path in destination.iterdir()
               if path.is_file() and not path.name.endswith(".partial.json") and path.name!="selection_receipt.json"],
        elapsed_s=time.monotonic()-started)
    write(destination / "selection_receipt.json",receipt)
    print(json.dumps({k:receipt[k] for k in ("task","status","original_noisy_test_images","union_neuron_counts","elapsed_s")}),flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=("3class","4class"))
    parser.add_argument("--check-formula",action="store_true")
    args=parser.parse_args()
    if args.check_formula:
        verify_formula()
    if args.task:
        run(args.task)
