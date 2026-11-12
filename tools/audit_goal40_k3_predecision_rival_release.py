"""A fixed K3 pre-decision rival-release test across masks of the same TRAIN source."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as original
from tools import audit_goal39_human_image_signal as human
from tools import goal39_k3_archive as archive
import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = original.WORK / "pooled_human_fit_20261112_v40"
PREVIOUS = original.WORK / "pooled_human_fit_20261111_v38"
SCHEMA = "goal40_K3_predecision_rival_release_v1"
TASK = "3class"
LEVELS = original.LEVELS
SPLITS = 20
PSEUDO = .5
WINDOWS_MS = ((0, 100), (100, 200))
RIDGE = 1.
PAIR = np.array([[0., 1., -1.], [1., 0., -1.], [1., -1., 0.]])
PLAN = dict(
    scope="Original source_0 ownTRAIN only. All 84 sources and 420 stimuli are revalidated. "
          "Scoring uses 336 higher members of all four adjacent noise transitions, grouped by source.",
    physiological_feature="For each same stimulus, signed log(1+wrong-rival Hz) difference in "
          "100–200 ms minus that in 0–100 ms after onset. The sorted wrong pair is diagnostic only. "
          "Both windows precede t11's 250-ms availability gate. Subtract this value for the previous "
          "noise member of the same source. Use exactly this signed feature at both stages.",
    primary="Preavailability physical Wang count-derived Hz. Predict the signed change in the "
            "conditional human wrong-option share between both masks of the same source. Compare "
            "to a class/noise-transition-only prediction fitted on complementary TRAIN sources "
            "and participants. Score twice squared change error, with the smaller of both "
            "test-half wrong-choice masses as weight. This paired contrast loss is not a full "
            "choice Brier score, and earlier test human responses are never predictor inputs.",
    secondary="Fixed matched Poisson sensory input Hz, same contrast and fitting protocol; this is "
              "descriptive and supplies no second route to qualification.",
    source_and_person="Use the original three inner source folds and 20 seed-0 balanced participant "
            "splits in both directions. Every variant of each source and every person are disjoint "
            "between the relevant inner fit and assessment.",
    correction="One nonnegative ridge coefficient across all classes and noises in each inner fit. "
               "Center within class/noise on the fit sources, divide by fit-source RMS, keep the "
               "same fixed ridge 1, prior pseudocounts equivalent to one zero-change observation, "
               "and [-1,1] clipping throughout.",
    shuffle="Use original seed-0 499 whole-five-noise source-profile shuffles within true class "
            "and inner source fold, the identical permutations for both participant halves and "
            "both stages. Refit each shuffled arm and score the pooled gain.",
    gate="Positive pooled primary gain, nonnegative gain in all three original inner source folds "
         "and one-sided permutation p <= .05. A pass licenses separate R3 trace stability "
         "and class-blind full choice/accuracy/bias guards, not a simulation or acceptance.",
    limitation="Archives have one physical noise image per source and level. This test identifies "
               "matched mask-level covariation, not a causal effect of noise amplitude. The t11 head "
               "previously used the pooled original outer ownTRAIN responses. Native association "
               "is descriptive conditional on this selected head. No new neural repetitions.",
)


def fresh(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use a fresh Goal 40 diagnostic file")
    return path


def register(output):
    links = dict(
        prior=bind(original.OUT / "image_choice_localization_01.json"),
        prior_early_Hz=bind(PREVIOUS / "K3_early_strength_information_01.json"),
        repeat_support=bind(PREVIOUS / "K3_t11_archived_repeat_disagreement_01.json"),
        human_scope=bind(original.OUT / "human_image_signal_registration_01.json"),
        unscored_initial_lock=bind(OUT / "k3_predecision_rival_release_registration_01.json"),
        unscored_initial_source=bind(OUT / "k3_predecision_rival_release_source_unscored_01.py"),
    )
    prior = read(checked(links["prior"]))
    early = read(checked(links["prior_early_Hz"]))
    repeat = read(checked(links["repeat_support"]))
    require(prior["status"] == "ownTRAIN_image_association_complete" and not prior["held_outcomes_read"]
            and early["status"] == "closed_conditional_information_gate_failed_no_fit"
            and repeat["exact_same_physical_identity"] and not repeat["held_outcomes_read"]
            and repeat["results"]["all_150"]["actual_native_paths"] == 450,
            "Use the exact preceding K3 diagnostics and verified repeat support")
    return save_new(fresh(output), dict(
        schema=SCHEMA, status="locked_before_K3_rival_release_scoring", source=bind(__file__),
        helpers=[bind(module.__file__) for module in (original, archive, human)],
        inputs=links, plan=PLAN, temporal_windows_ms=WINDOWS_MS,
        preregistration_correction="Initial unscored registration used current-mask wrong share. "
                                   "Lock the true within-source paired target before any analysis.",
        splits=SPLITS, permutations=original.PERMUTATIONS, pseudo=PSEUDO, ridge=RIDGE,
        held_outcomes_allowed=False, new_native_paths=0, recorded_at=now()))


def signals(data, labels):
    """Extract two 100 ms averages before t11 availability, using immutable activity."""
    positions = {int(index): i for i, index in enumerate(data["ids"])}
    provenance = data["provenance"]
    policy = archive.raw_archive.POLICY
    require(policy["gate_fraction"] == .25 and archive.ONSET_MS == 50
            and archive.DT_MS == .1 and archive.POOL_NEURONS == 240, "Exact causal K3 clock required")
    batches = archive.rows_by_batch(checked(provenance["t11_endpoints"]), set(positions))
    native = np.full((len(positions), 2, 3), np.nan)
    for batch, rows in batches.items():
        name = f"human_outputs/batches/batch_{batch:04d}/activity.npz"
        path = checked(provenance["artifact_files"][name])
        slots = [row["slot"] for row in rows]
        with np.load(path, allow_pickle=False) as payload:
            counts = payload["pool_counts"][slots]
        require(counts.shape == (len(rows), 3, 30000) and counts.dtype.kind in "iu",
                "Raw full-neuron population count geometry differs")
        for j, (lo, hi) in enumerate(WINDOWS_MS):
            start, stop = (round((archive.ONSET_MS + t) / archive.DT_MS) for t in (lo, hi))
            require(stop < archive.raw_archive.ORIGINAL_GATE_TICK, "Diagnostic would observe a decision")
            native[[positions[row["index"]] for row in rows], j] = (
                counts[:, :, start:stop].sum(axis=-1, dtype=np.int64) / (archive.POOL_NEURONS * (hi - lo) / 1000.)
            )
    boundaries = np.r_[0., np.cumsum(data["lengths"])] * 1000.
    sensory = np.empty_like(native)
    for i, (lo, hi) in enumerate(WINDOWS_MS):
        width = np.maximum(0., np.minimum(boundaries[1:], hi) - np.maximum(boundaries[:-1], lo))
        np.testing.assert_allclose(width.sum(), hi - lo, atol=1e-8, rtol=0.)
        sensory[:, i] = np.einsum("ntk,t->nk", data["rates"], width) / (hi-lo)
    require(np.isfinite(native).all() and np.isfinite(sensory).all(), "Missing original rate window")
    return {name: np.einsum("nk,nk->n", np.log1p(values[:, 1])-np.log1p(values[:, 0]), PAIR[labels])
            for name, values in (("Wang", native), ("sensory", sensory))}


def adjacent(data):
    groups = defaultdict(list)
    for i, source in enumerate(data["sources"]):
        groups[source].append(i)
    later, earlier = [], []
    for rows in groups.values():
        by_level = sorted(rows, key=lambda i: data["noise"][i])
        require(tuple(data["noise"][i] for i in by_level) == LEVELS, "An original five-noise profile changed")
        earlier.extend(by_level[:-1])
        later.extend(by_level[1:])
    require(len(later) == len(set(later)) == 336 and len(groups) == 84, "Original K3 source profile count changed")
    return np.array(earlier), np.array(later)


def aggregated_counts(choices, index, perms, first_wrong, second_wrong):
    outcomes = choices.sum(0)[perms[:, index]]
    a = outcomes[:, np.arange(len(index)), first_wrong]
    b = outcomes[:, np.arange(len(index)), second_wrong]
    return a, a+b


def groups_to_score(cell, inner):
    for fold in range(3):
        train, val = np.flatnonzero(inner != fold), np.flatnonzero(inner == fold)
        train_group = np.array([cell[train] == key for key in np.unique(cell)])
        require(train_group.any(1).all(), "Complementary source partition lost a diagnostic condition")
        cell_id = {key: i for i, key in enumerate(np.unique(cell))}
        train_pos = np.array([cell_id[key] for key in cell[train]])
        val_pos = np.array([cell_id[key] for key in cell[val]])
        yield train, val, train_group.astype(float), train_pos, val_pos


def prepared_feature(feature, train, val, train_group, train_pos, val_pos):
    group_mean = (train_group @ feature[train]) / train_group.sum(1)
    x = feature[train] - group_mean[train_pos]
    v = feature[val] - group_mean[val_pos]
    rms = np.sqrt(np.mean(np.square(x)))
    require(np.isfinite(rms) and rms > 0., "Fixed physical contrast lacks within-condition variation")
    return x / rms, v / rms


def compare(features, choices, label, cells, inner, earlier, later, permutations):
    first_wrong = PAIR[label[later]].argmax(1)
    second_wrong = PAIR[label[later]].argmin(1)
    choices_per_source = np.asarray(choices, dtype=float)
    models = {name: [] for name in features}
    grouping = list(groups_to_score(cells[later], inner[later]))
    for name, values in features.items():
        delta = values[later] - values[earlier]
        models[name] = [prepared_feature(delta, *fold) for fold in grouping]

    trials = np.zeros((3, len(permutations)))
    baseline = np.zeros_like(trials)
    loss = {name: np.zeros_like(trials) for name in features}
    rng = np.random.default_rng(0)
    for _ in range(SPLITS):
        perm = rng.permutation(len(choices_per_source))
        halves = []
        for people in (perm[:10], perm[10:]):
            a1, m1 = aggregated_counts(choices_per_source[people], later, permutations, first_wrong, second_wrong)
            a0, m0 = aggregated_counts(choices_per_source[people], earlier, permutations, first_wrong, second_wrong)
            halves.append((a1 / np.maximum(1., m1) - a0 / np.maximum(1., m0), np.minimum(m0, m1)))
        for (target, weight), (test_target, test_weight) in (halves, halves[::-1]):
            for f, (train, val, train_group, train_pos, val_pos) in enumerate(grouping):
                m = weight[:, train]
                p = ((target[:, train]*m) @ train_group.T) / (m @ train_group.T + 2*PSEUDO)
                observed = test_target[:, val]
                null = p[:, val_pos]
                base_sq = np.square(null - observed)
                count = test_weight[:, val]
                baseline[f] += 2. * np.sum(count*base_sq, axis=1)
                trials[f] += count.sum(1)
                residue = m*(target[:, train] - p[:, train_pos])
                for name, prepared in models.items():
                    x, v = prepared[f]
                    denominator = m @ (x*x) + RIDGE*m.sum(1)
                    require((denominator > 0.).all(), "Wrong-choice counts lost in a shuffle")
                    beta = np.maximum(0., (residue @ x)/denominator)
                    fitted = np.clip(null + beta[:, None]*v, -1., 1.)
                    loss[name][f] += 2. * np.sum(count*np.square(fitted-observed), axis=1)
    require((trials > 0.).all(), "An assessment fold lost all wrong-response mass")
    results = {}
    for name, value in loss.items():
        gain = (baseline-value).sum(0)/trials.sum(0)
        results[name] = dict(
            paired_choice_contrast_loss_no_image=float(baseline[:, 0].sum()/trials[:, 0].sum()),
            paired_choice_contrast_loss_candidate=float(value[:, 0].sum()/trials[:, 0].sum()),
            pooled_gain=float(gain[0]), source_fold_gains=((baseline-value)[:, 0]/trials[:, 0]).tolist(),
            permutation_tail=float((1+np.sum(gain[1:] >= gain[0]))/len(gain)),
            null_gain_q95=float(np.quantile(gain[1:], .95)))
    return results


def run(registration, digest, output):
    reg = read(registration)
    require(bind(registration)["sha256"] == digest and reg["schema"] == SCHEMA
            and reg["status"] == "locked_before_K3_rival_release_scoring"
            and reg["source"] == bind(__file__) and reg["plan"] == PLAN
            and reg["temporal_windows_ms"] == [list(item) for item in WINDOWS_MS]
            and reg["helpers"] == [bind(module.__file__) for module in (original, archive, human)]
            and reg["held_outcomes_allowed"] is False, "Use the exact preregistered diagnostic")
    for ref in reg["inputs"].values():
        checked(ref)
    scope = read(checked(reg["inputs"]["human_scope"]))
    fold = read(checked(scope["protocol"]))["tasks"][TASK]["folds"]["source"][0]
    start_cpu, start_wall = process_time(), perf_counter()
    with reserve(original.WORK / "cpu_fit_slots", timeout=30):
        data = archive.load()
        _, target, labels, cell, inner, blocks = original.prepare(data, 3, 420)
        require(fold["train_signature"] == archive.protected.SIGNATURE, "Original source_0 ownTRAIN identity differs")
        earlier, later = adjacent(data)
        features = signals(data, labels)
        observed = human.responses(checked(scope["trials"]), TASK, data["ids"], data["sources"],
                                   data["noise"], labels, set(fold["train_ids"]))
        np.testing.assert_allclose(observed.mean(0), target, rtol=0., atol=1e-12)
        metrics = compare(features, observed, labels, cell, inner, earlier, later,
                          original.permutations(blocks, 420))
    primary = metrics["Wang"]
    gate = primary["pooled_gain"] > 0. and min(primary["source_fold_gains"]) >= 0. and primary["permutation_tail"] <= .05
    return save_new(fresh(output), dict(schema=SCHEMA, status="ownTRAIN_fixed_K3_rival_release_complete",
        registration=bind(registration), original_images_checked=420, original_human_rows_checked=8400,
        scored_noise_transitions=336, distinct_source_profiles=84, metrics=metrics, primary_gate=gate,
        new_neural_paths=0, held_outcomes_read=False, model_promoted=False,
        process_seconds=process_time()-start_cpu, wall_seconds=perf_counter()-start_wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="action", required=True)
    lock = stages.add_parser("register")
    score = stages.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for cmd in (lock, score):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))

