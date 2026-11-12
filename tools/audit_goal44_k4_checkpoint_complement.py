"""Measure complementarity of two frozen K4 Conv3 checkpoints on ownTRAIN."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve

from tools import audit_goal39_k3_regional_increment as kernels
from tools import audit_goal42_k4_physical_initial_rival_signal as archived
from tools import audit_goal44_k4_first_event_latency as matched


p = archived.previous
probe = p.probe
layer = p.layer
OUT = p.archive.WORK / "pooled_human_fit_20261112_v44"
PAST = archived.OUT / "k4_physical_initial_rival_signal_01.json"
PAST_SHA = "fb418f49d06ccb2a0e58d3438c60bc58994343635f5fc19075e19250dd490a38"
SCHEMA = "goal44_K4_frozen_checkpoint_complement_v1"
CANDIDATE = "equal_checkpoint_kernel"
CONTROLS = ("class_noise", "trained", "physical_initial")


def fresh(path):
    path = path.resolve()
    p.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal44 output")
    return path


def plan():
    ref = p.bind(PAST)
    history = p.read(p.archive.bound(ref, PAST_SHA))
    lock = p.read(p.checked(history["registration"]))
    p.require(history["status"] == "ownTRAIN_diagnostic_complete"
              and history["original_and_W0_comparators_reproduced"]
              and history["held_outcomes_read"] is False
              and history["exact_JPEGs"] == 560 and history["ownTRAIN_sources"] == 112
              and history["ownTRAIN_observations"] == 11200
              and lock["models"]["trained"]["channel_threshold_sha256"]
              == lock["models"]["physical_initial"]["channel_threshold_sha256"]
              and lock["models"]["trained"]["checkpoint_sha256"]
              != lock["models"]["physical_initial"]["checkpoint_sha256"],
              "Verified threshold-matched archives required")
    return dict(schema=SCHEMA, status="locked_before_features_or_scoring",
                prior=ref, archived_registration=history["registration"],
                source_files=[p.bind(path) for path in (
                    __file__, archived.__file__, p.__file__, layer.__file__, layer.raw.__file__,
                    probe.__file__, kernels.__file__, matched.__file__, archived.early.__file__)],
                models=lock["models"], context="source_0", observations=11200,
                method="Original three temporal epochs of regional first-event counts on all 560 exact ownTRAIN "
                       "stimuli. Within each complementary-source group and true-class analysis stratum, "
                       "form the two separately noise-centered, TRAIN RMS- and width-normalized kernels. "
                       "Use one fixed equal-weight kernel average. Match ridge and 499 whole-source shuffles "
                       "to trained, physical_initial and class/noise singleton controls.",
                inference="The class and noise labels define diagnostic strata. These conditional regression "
                          "predictions never drive Wang. No choice of checkpoint weights, gate tuning or held access.",
                gate="Improve pooled and all three source-group conditional wrong-option Briers, both reciprocal "
                     "Cup/Pear losses, and paired profile shuffle tail <= .05 against each control. "
                     "Pooled and .68/.74 difficulty Brier must be nonworse against each control.",
                fixed_weight=.5, ridge=probe.RIDGE, shuffles=probe.PERMUTATIONS,
                targets_opened=False, held_outcomes_allowed=False, new_native_paths=0)


def fit_operators(trained, old, labels, cells, groups):
    first = probe.prediction_operators(trained, labels, cells, groups)
    second = probe.prediction_operators(old, labels, cells, groups)
    for (train, valid, fallback, w0), (i, j, baseline, archive) in zip(first, second, strict=True):
        np.testing.assert_array_equal(train, i)
        np.testing.assert_array_equal(valid, j)
        np.testing.assert_array_equal(fallback, baseline)
        cell_means = (cells[train, None] == cells[None, train]).astype(float)
        cell_means /= cell_means.sum(axis=1, keepdims=True)
        g0, b0 = kernels.normalized_kernels(trained, train, valid, fallback, cell_means)
        g1, b1 = kernels.normalized_kernels(old, train, valid, fallback, cell_means)
        gram = .5 * (g0 + g1)
        gram.flat[::len(train)+1] += probe.RIDGE
        transfer = solve(gram, (.5 * (b0 + b1)).T, assume_a="pos").T
        combined = fallback + transfer - transfer @ cell_means
        np.testing.assert_allclose(combined @ cell_means, fallback, atol=1e-12, rtol=0.)
        yield train, valid, fallback, dict(trained=w0, physical_initial=archive,
                                            equal_checkpoint_kernel=combined)


def predict(operators, target):
    result = {arm: np.empty_like(target) for arm in (*CONTROLS, CANDIDATE)}
    for train, valid, fallback, arms in operators:
        fitting = target[:, train]
        no_image = fallback @ fitting
        result["class_noise"][:, valid] = no_image
        for arm, operator in arms.items():
            result[arm][:, valid] = probe.probabilities(operator @ fitting, no_image)
    return result


def score(predictions, target, labels, noise, groups):
    losses = {name: probe.losses(pred, target, labels) for name, pred in predictions.items()}
    wrong = losses["class_noise"][2]
    wrong_mass = wrong.sum(axis=1)
    p.require(np.all(wrong_mass > 0.), "No observed alternatives")
    easy = np.isin(noise, (.68, .74))
    scores = {}
    for name, (difficulty, alternative, _) in losses.items():
        focal = {}
        for true, rival in ((2, 3), (3, 2)):
            subset = (labels == true) & (noise == .92)
            weight = wrong[0, subset]
            p.require(subset.sum() == 28 and weight.sum() > 0., "Original reciprocal scope changed")
            actual = np.divide(target[0, subset, rival], weight, out=np.zeros_like(weight), where=weight > 0.)
            pred = predictions[name][0, subset]
            denominator = 1. - pred[:, true]
            shares = np.divide(pred[:, rival], denominator, out=np.full_like(weight, 1./3.),
                               where=denominator > 1e-12)
            focal[p.archive.CLASSES[true] + "_to_" + p.archive.CLASSES[rival]] = float(
                np.average((shares - actual)**2, weights=weight))
        scores[name] = dict(wrong_Brier=float(alternative[0].sum()/wrong_mass[0]),
                            difficulty_Brier=float(difficulty[0].mean()),
                            easy_difficulty_Brier=float(difficulty[0, easy].mean()), focal=focal)
    paired = {}
    candidate = scores[CANDIDATE]
    for control in CONTROLS:
        difference = losses[control][1] - losses[CANDIDATE][1]
        gains = difference.sum(axis=1) / wrong_mass
        paired[control] = dict(pooled_gain=float(gains[0]),
            source_group_gains=[float(difference[0, groups == g].sum()/wrong[0, groups == g].sum())
                                for g in range(3)],
            shuffle_tail=float((1 + np.count_nonzero(gains[1:] >= gains[0])) / len(gains)),
            difficulty_protected=all(candidate[k] <= scores[control][k]
                                     for k in ("difficulty_Brier", "easy_difficulty_Brier")),
            both_focal_improve=all(v < scores[control]["focal"][k] for k, v in candidate["focal"].items()))
    qualifies = all(a["pooled_gain"] > 0. and min(a["source_group_gains"]) > 0.
                    and a["shuffle_tail"] <= .05 and a["difficulty_protected"] and a["both_focal_improve"]
                    for a in paired.values())
    return scores, paired, qualifies


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem + "_pretarget.json"))
    receipt = p.bind(registration)
    lock = p.read(p.archive.bound(receipt, digest))
    opened = False
    try:
        p.require({k: v for k, v in lock.items() if k != "recorded_at"} == plan(),
                  "The prospective complement lock changed")
        with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=60), p.threadpool_limits(limits=1):
            past = p.read(p.checked(lock["prior"]))
            old_lock = p.read(p.checked(lock["archived_registration"]))
            layer_lock = p.read(p.checked(old_lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known, refs = layer.source_plan(
                layer_lock, lock["models"]["trained"])
            p.require(refs == old_lock["original_source_scope"]
                      and cache["cases"]["physical_initial"] == lock["models"]["physical_initial"]
                      and metadata["targets"] == refs["ownTRAIN_target"], "Frozen source scope differs")
            labels, noise, cells, groups, sources, shuffles = layer.partition(samples, ids, protocol)
            features, row_hashes, chunks = p.matched_epochs(cache, rows, ids, lengths, old_lock["jpeg_manifest"])
            features["physical_initial"], row_hashes["physical_initial"] = archived.physical_epochs(
                chunks, ids, lengths)
            sealed = p.read(p.checked(past["pretarget"]))
            p.require(len(chunks) == 20 and row_hashes == sealed["selected_raw_row_sha256_in_order"],
                      "Exact archived regional rows changed")
            feature_hash = lambda a: sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
            p.require({arm:feature_hash(a) for arm,a in features.items()} == sealed["feature_design_sha256"],
                      "Exact temporal feature design changed")
            operators = list(fit_operators(features["trained"], features["physical_initial"], labels, cells, groups))
            proof = p.save_new(pretarget, dict(registration=receipt, ownTRAIN_targets_opened=False,
                exact_jpegs=len(ids), source_groups=len(set(groups)), cached_feature_hashes=row_hashes,
                fitting_stimulus_ids_sha256=[feature_hash(np.asarray(ids, dtype=np.int64)[train])
                                              for train,_,_,_ in operators],
                operator_sha256=[{arm:feature_hash(a) for arm,a in row[-1].items()} for row in operators],
                chunks_rehashed=len(chunks), shuffle_sha256=feature_hash(shuffles), recorded_at=p.now()))
            opened = True
            target, observations = archived.early.own_train_targets(metadata["targets"], ids)
            y = target[shuffles]
            scores, paired, qualifies = score(predict(operators, y), y, labels, noise, groups)
            for model in ("trained", "physical_initial", "class_noise"):
                source = model if model != "class_noise" else "trained"
                key = "probe_loss" if model != "class_noise" else "baseline_loss"
                for endpoint, metric in (("wrong_alternative", "wrong_Brier"), ("difficulty", "difficulty_Brier")):
                    np.testing.assert_allclose(scores[model][metric], past["scores"][source][endpoint][key],
                                               atol=1e-12, rtol=0.)
            np.testing.assert_allclose(scores["trained"]["wrong_Brier"],
                                       known["wrong_alternative"]["probe_loss"], atol=1e-12, rtol=0.)
        return p.save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_complement_diagnostic",
            registration=receipt, pretarget=proof, images=len(ids), sources=len(sources), observations=observations,
            scores=scores, paired=paired, exact_singleton_controls_reproduced=True,
            qualifies_separate_connector_check=qualifies, ownTRAIN_targets_opened=True, held_outcomes_opened=False,
            native_qualified=False, human_fit_accepted=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=p.now()))
    except Exception as error:
        p.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=receipt,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened,
            held_outcomes_opened=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=p.now()))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register, execute = actions.add_parser("register"), actions.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(p.save_new(fresh(args.output), dict(**plan(), recorded_at=p.now())))
    else:
        print(run(args.registration, args.sha256, args.output))


if __name__ == "__main__":
    main()

