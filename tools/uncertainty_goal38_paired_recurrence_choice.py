"""Estimate separate source, subject, and physical-stream uncertainty for paired choices."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import score_goal38_paired_recurrence_choice as choice
import numpy as np
from scipy.special import rel_entr

from behavioral.research.pooled_observation import endpoint_valid
from behavioral.research.pooled_protocol import NOISES
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import rows


DRAWS = 200
SEED = 20261111
GROUPINGS = ("source", "subject")
ARMS = (*choice.ARMS, "ownTRAIN_noise_only")
CONTRASTS = (("OFF", "ON"), ("ON", "direct_sensory_dose"), ("OFF", "direct_sensory_dose"),
             ("ON", "protected_reference_R3"), ("OFF", "protected_reference_R3"),
             ("ON", "ownTRAIN_noise_only"), ("OFF", "ownTRAIN_noise_only"))
RESAMPLING = ("human_source", "human_subject", "human_source_and_subject", "neural_physical_stream")


def cluster_counts(rng, strata, group_size, draws):
    """Sample entire original clusters within fixed, disjoint strata."""
    weights = np.zeros((draws, group_size))
    for stratum in strata:
        members = np.asarray(stratum, dtype=int)
        choice.require(len(members) > 0, "Every resampling stratum needs original clusters")
        weights[:, members] = rng.multinomial(len(members), np.full(len(members), 1. / len(members)), size=draws)
    return weights


def normalize_repeats(cluster_weights, slots):
    """Each stimulus retains mass one while correlated slots share cluster weights."""
    local = cluster_weights[:, slots]
    return local / local.sum(axis=-1, keepdims=True)


def human_frequencies(grid, source_mass, subject_mass):
    numerators = np.einsum("ds,hsnr->dhnr", source_mass, grid, optimize=True)
    denominators = numerators.sum(axis=-1, keepdims=True)
    by_subject = np.divide(numerators, denominators, out=np.zeros_like(numerators), where=denominators > 0)
    active = np.einsum("dh,dhn->dn", subject_mass, denominators[..., 0] > 0, optimize=True)
    choice.require(np.all(active > 0), "A resample lost every valid human choice in a condition")
    return np.einsum("dh,dhnr->dnr", subject_mass, by_subject, optimize=True) / active[..., None]


def native_frequencies(grid, source_mass, repeat_mass):
    stimulus = np.einsum("dsnl,asnlr->dasnr", repeat_mass, grid, optimize=True)
    denominator = source_mass.sum(axis=1)
    choice.require(np.all(denominator > 0), "A resample lost an original source class")
    return np.einsum("ds,dasnr->danr", source_mass, stimulus, optimize=True) / denominator[:, None, None, None]


def metrics(target, predicted, k):
    midpoint = (target + predicted) / 2.
    label = np.arange(target.shape[-2]) % k
    correct = np.arange(target.shape[-2]), label
    return np.stack((
        np.mean(np.sum(.5*(rel_entr(target, midpoint)+rel_entr(predicted, midpoint)), axis=-1), axis=-1)/np.log(2),
        np.mean(np.abs(target[..., correct[0], correct[1]] - predicted[..., correct[0], correct[1]]), axis=-1),
        np.max(np.abs(np.mean(predicted-target, axis=-2)[..., :k]), axis=-1),
        np.mean(predicted[..., k], axis=-1),
        np.mean(predicted[..., k+1], axis=-1),
    ), axis=-1)


def grids(task, trial_path, pairs, locked_views, protocol):
    """Create cell grids with one person/source/noise row and three paired native repeats."""
    k = int(task[0])
    sources = sorted({row["source_id"] for row in locked_views})
    source_index = {key: i for i,key in enumerate(sources)}
    labels = np.full(len(sources), -1)
    image_slots = np.full((len(sources), len(NOISES), len(choice.REPEATS)), -1)
    native_grid = np.zeros((len(choice.ARMS), *image_slots.shape, k+2), dtype=bool)
    identities = {(p["index"], p["repeat"]): p for p in pairs}
    choice.require(len(identities) == len(pairs) == len(locked_views), "Incomplete native path identity")
    clusters = sorted({(p["original_ON"]["seed"], p["original_ON"]["slot"]) for p in pairs})
    cluster_index = {key: i for i,key in enumerate(clusters)}
    for row in locked_views:
        pair = identities[row["index"], row["repeat"]]
        on, off = pair["original_ON"], pair["OFF_physical"]
        s, n, rep = source_index[row["source_id"]], NOISES.index(row["noise_level"]), row["repeat"]
        choice.require(all(row[key] == pair[key] for key in ("source_id", "noise_level", "label"))
                       and on["seed"] == off["seed"] and on["slot"] == off["slot"]
                       and on["version"] == off["version"] == 1 and image_slots[s,n,rep] == -1
                       and labels[s] in (-1, row["label"]), "Pair identity, physical cluster or source label differs")
        labels[s] = row["label"]
        image_slots[s,n,rep] = cluster_index[on["seed"], on["slot"]]
        for a, name in enumerate(choice.ARMS):
            outcome = choice.validated_response(row["outcomes"][name], k)
            col = outcome["choice"] if outcome["choice"] >= 0 else k if outcome["tie"] else k+1
            native_grid[a,s,n,rep,col] = True
    choice.require(np.all(image_slots >= 0) and np.all(np.diff(np.sort(image_slots, axis=-1), axis=-1) > 0),
                   "A stimulus is missing a distinct original physical repeat stream")
    selected = choice.human_subset(trial_path, task, "source", set(sources))
    subjects = sorted({row["subject_id"] for row in selected})
    subject_index = {key: i for i,key in enumerate(subjects)}
    choice.require(len(selected) == protocol["human_rows"] == len(subjects)*len(sources)*len(NOISES)
                   and len(subjects) == 20, "Original person/source/noise coverage differs")
    human_grid = np.zeros((len(subjects), len(sources), len(NOISES), k+2), dtype=bool)
    seen = set()
    for row in selected:
        h,s,n = subject_index[row["subject_id"]], source_index[row["source_id"]], NOISES.index(row["noise_level"])
        choice.require((h,s,n) not in seen and labels[s] == row["true_label_vision"], "Original human stimulus identity differs")
        seen.add((h,s,n))
        if endpoint_valid(row, "choice"):
            c = row["choice_vision"]
            choice.require(0 <= c < k, "Human choice outside registered categories")
            human_grid[h,s,n,c] = True
    return native_grid, human_grid, image_slots, labels, sources, subjects, clusters


def fold_groups(identities, fold_specs):
    lookup = {key: i for i,key in enumerate(identities)}
    folds = [[lookup[key] for key in spec["validation_ids"]] for spec in fold_specs]
    choice.require(sorted(i for group in folds for i in group) == list(range(len(identities))),
                   "Original fold cluster memberships must partition this cohort")
    return folds


def evaluate_fold(native, human, streams, labels, sm, hm, cm, no_image):
    k = int(labels.max())+1
    repeat_mass = normalize_repeats(cm, streams)
    humans, predictions = [], []
    for label in range(k):
        members = labels == label
        humans.append(human_frequencies(human[:, members], sm[:, members], hm))
        predictions.append(native_frequencies(native[:, members], sm[:, members], repeat_mass[:, members]))
    ht = np.stack(humans, axis=2).reshape(len(sm), len(NOISES)*k, k+2)
    pr = np.stack(predictions, axis=3).reshape(len(sm), len(choice.ARMS), len(NOISES)*k, k+2)
    full = np.concatenate((pr, np.broadcast_to(no_image, (len(sm), 1, len(NOISES)*k, k+2))), axis=1)
    return ht, full, metrics(ht[:, None], full, k)


def percentile_draws(points, grouping, per_family):
    result = {}
    for family in RESAMPLING:
        runs = per_family[family]
        contrasts = {}
        for left,right in CONTRASTS:
            a,b = ARMS.index(left), ARMS.index(right)
            differences = runs[:,a]-runs[:,b]
            limits = np.percentile(differences, (2.5, 97.5), axis=0)
            contrasts[f"{left}_minus_{right}"] = {
                name:dict(estimate=float(points[a,i]-points[b,i]), lower=float(limits[0,i]), upper=float(limits[1,i]))
                for i,name in enumerate(choice.METRICS)
            }
        result[family] = contrasts
    return dict(fold_grouping=grouping, estimand="Unweighted mean of the five original held-fold error contrasts",
                repeats_per_interval=DRAWS, families=result)


def task_intervals(task, bank, lock, held, protocol, trial_path):
    rng = np.random.default_rng(SEED+int(task[0]))
    native, human, streams, labels, source_ids, subjects, clusters = grids(
        task, trial_path, rows(bank["pairs"]), lock["views"], protocol)
    source_folds = fold_groups(source_ids, protocol["folds"]["source"])
    subject_folds = fold_groups(subjects, protocol["folds"]["subject"])
    all_sources, all_subjects = np.arange(len(source_ids)), np.arange(len(subjects))
    class_strata = [all_sources[labels == label] for label in range(int(task[0]))]
    source_all_draws = cluster_counts(rng, class_strata, len(source_ids), DRAWS)
    subject_all_draws = cluster_counts(rng, [all_subjects], len(subjects), DRAWS)
    # A positive Bayesian cluster bootstrap preserves every stimulus with only three repeats.
    # The identical physical stream weight applies to every use of that stream and every arm.
    neural = rng.dirichlet(np.ones(len(clusters)), size=DRAWS)
    ones = tuple(np.ones((DRAWS, n)) for n in (len(source_ids), len(subjects), len(clusters)))
    result = {}
    point_max_delta = 0.
    for grouping in GROUPINGS:
        sums = {family:np.zeros((DRAWS,len(ARMS),len(choice.METRICS))) for family in RESAMPLING}
        point_sum = np.zeros((len(ARMS),len(choice.METRICS)))
        for fold in range(5):
            context = f"{grouping}_{fold}"
            if grouping == "source":
                available = np.asarray(source_folds[fold])
                strata = [available[labels[available] == i] for i in range(int(task[0]))]
                s_draw = cluster_counts(rng, strata, len(source_ids), DRAWS)
                h_draw = subject_all_draws
                src_mask, sub_mask = np.isin(all_sources, available), np.ones(len(subjects))
            else:
                available = np.asarray(subject_folds[fold])
                s_draw = source_all_draws
                h_draw = cluster_counts(rng, [available], len(subjects), DRAWS)
                src_mask, sub_mask = np.ones(len(source_ids)), np.isin(all_subjects, available)
            s_base, h_base, c_base = ones[0]*src_mask, ones[1]*sub_mask, ones[2]
            fit = lock["folds"][context]["ownTRAIN_noise_only"]
            fixed = np.array([fit[str(noise)] for noise in NOISES for _ in range(int(task[0]))])
            human_point, native_point, point = evaluate_fold(
                native, human, streams, labels, s_base[:1], h_base[:1], c_base[:1], fixed)
            stored = held["folds"][context]
            point_max_delta = max(point_max_delta,
                                  float(np.max(np.abs(human_point[0]-stored["human_response_matrix"]))))
            for a, name in enumerate(ARMS):
                replay = np.array([stored["arms"][name]["metrics"][m] for m in choice.METRICS])
                point_max_delta = max(point_max_delta, float(np.max(np.abs(point[0,a]-replay))),
                                      float(np.max(np.abs(native_point[0,a]-stored["arms"][name]["response_matrix"]))))
            point_sum += point[0]/5
            for name, weights in zip(RESAMPLING, ((s_draw,h_base,c_base), (s_base,h_draw,c_base),
                                                  (s_draw,h_draw,c_base), (s_base,h_base,neural)), strict=True):
                sums[name] += evaluate_fold(native, human, streams, labels, *weights, fixed)[2]/5
        result[grouping] = percentile_draws(point_sum, grouping, sums)
    choice.require(point_max_delta < 1e-12, "Independent grouped grids do not reproduce the frozen held result")
    return dict(groupings=result, maximum_point_replay_error=point_max_delta,
                unique_original_physical_streams=len(clusters), unique_original_native_seeds=len({seed for seed,_ in clusters}),
                original_subjects=len(subjects), original_source_groups=len(source_ids))


def run(held_path, digest, output):
    held_path = Path(held_path).resolve()
    held = read(held_path)
    choice.require(sha(held_path) == digest and held["schema"] == "goal38_paired_recurrence_fixed_clock_choice_result_v1"
                   and held["status"] == "paired_held_choice_comparison"
                   and held["source"] == bind(choice.__file__) and held["held_used_for_fitting"] is False
                   and held["choice_parameters_fitted"] == 0 and held["final_R10"] is False,
                   "Exact completed fixed-clock held choice comparison required")
    lock = read(choice.checked(held["TRAIN_lock"]))
    choice.require(lock["schema"] == choice.LOCK_SCHEMA
                   and lock["status"] == "locked_ownTRAIN_before_held_choice_scoring"
                   and lock["source"] == bind(choice.__file__) and lock["held_outcomes_used"] is False,
                   "Exact original ownTRAIN lock required")
    registration, bank = lock["registration"], lock["bank"]
    _, verified, original = choice.inputs(choice.checked(registration), registration["sha256"],
                                         choice.checked(bank), bank["sha256"])
    trial_path = choice.checked(original["trials"])
    protocol = read(choice.checked(original["protocol"]))["tasks"]
    tasks = {task:task_intervals(task, verified["tasks"][task], lock["tasks"][task], held["tasks"][task],
                                 protocol[task], trial_path) for task in choice.TASKS}
    return choice.artifact(output, dict(
        schema="goal38_paired_recurrence_choice_uncertainty_v1", status="verified_paired_percentile_intervals",
        recorded_at=now(), source=bind(__file__), held_comparison=bind(held_path), registration=registration,
        original_human_human_margins_unchanged=True, held_used_to_fit=False, resampling_draws=DRAWS, seed=SEED,
        source_clusters="Source image, stratified within true class and original held-source fold, all noises and paired "
                        "native predictions retained. In subject-held evaluation each shared source uses one mass across folds.",
        subject_clusters="Whole original person, within original subject-held fold where applicable. "
                         "In source-held evaluation each shared person uses one mass across folds.",
        neural_clusters="Positive shared Bayesian masses for each original (seed, physical slot), normalized over the three "
                        "distinct replicas available for each stimulus. ON and OFF use identical weights. "
                        "This estimates sensitivity to dependent replay streams within the one observed seed and R3 support.",
        limitations="Intervals condition on frozen models, original folds and existing same-cohort adaptive experiments. "
                    "They do not represent refitting, independent population validation or seed-level replication. "
                    "Human-cluster and neural-stream intervals are separate and not added.",
        tasks=tasks, new_fits=0, new_native_paths=0, final_R10=False, goal_complete=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--held-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.held, args.held_sha256, args.output)))

