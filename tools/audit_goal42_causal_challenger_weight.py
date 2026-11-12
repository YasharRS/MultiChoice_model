"""Test one bounded, causal reweighting of protected sensory input on ownTRAIN."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal40_k4_global_sensory_signal as k4_groups
from tools import audit_goal41_k4_early_spatial_cue as k4_counts
from tools import audit_goal41_k4_static_visual_head as k4_scope
from tools import audit_goal42_k3_conv2_increment as k3
from tools import audit_goal42_temporal_rank_feasibility as temporal

import numpy as np
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = k3.OUT
SCHEMA = "goal42_causal_challenger_temporal_weight_screen_v1"
AMOUNT = .5
REFERENCE_HZ = 40.
STAGES = ("protected", "time_matched", "adaptive")
ARCHIVE = "cb404085bbd0d40a3070a754e5f9f790be11f97983fa18198fba903ec43386fc"
SHARED = "c3606d0ad3c939c91e93e6514e147fd9a34ba08e7b280fc6c93cdbb1dd7143c9"
DESIGN = dict(
    trigger="At each exact bin start, find the unique leader of the unmodified duration-weighted strictly earlier delivered Hz. "
            "Use h=(current maximum minus current rate of that past leader)/(40Hz+current maximum), or zero without a unique past leader.",
    transform="Multiply every current option by 1+0.5h. Current scheduled rates are available at bin start. "
              "Shared across stimuli and classes, fixed coefficient, no labels, noise, future, or image identity. Preserve zero input and "
              "within-bin option ratios. This can change integrated mass, and is not per-image normalization.",
    comparator="Unmodified protected rates, class/noise comparator for behavioral diagnostics, and the matching fixed temporal gain "
               "averaged by physical total rates in each bin on complementary ownTRAIN source groups. "
               "The matched control has the same total per-bin dose across the complementary TRAIN images as the adaptive arm.",
    clocks="250ms after onset primary, 1000ms sensitivity. Exact partial-bin durations. "
           "No selection among windows, strengths or transforms.",
    outcomes="Three original source groups, fixed residual ridge1 and 499 whole-source shuffles within class and group "
             "preserving all five noise conditions. Diagnostic features are the per-option duration-weighted mean Hz up to the clock; "
             "hard direct dose rank and calibrated probabilities are separate. t11 supervision makes K3 null descriptive.",
    gates="Adaptive pooled and all three group wrong-alternative Brier improve versus protected, matched temporal and class/noise; "
          "paired shuffle tail <= .05 versus the matched temporal control; pooled and easy difficulty and easy wrong alternatives nonworse; "
          "both conditional focal Brier and unconditioned direct dose rival-share error improve in every focal direction. "
          "Hard early dose choice JSD and accuracy improve and pooled bias, ties and zeros do not increase versus both physical controls.",
    interpretation="This is a feasibility screen on fixed input and ownTRAIN targets. Neither probabilities nor class/noise variables feed Wang. "
                   "A pass permits a separately registered paired native test; no native choices or accepted fit are produced here.")


def plan():
    prior = k3.fixed(OUT / "temporal_rank_feasibility_01.json", ARCHIVE)
    shared = k3.fixed(OUT / "shared_temporal_weights_01.json", SHARED)
    prior_value = read(checked(prior))
    require(prior_value["all_certificates_independently_replayed"] == 7000
            and not prior_value["held_outcomes_opened"], "Exact archived per-image reach required")
    k4_refs, _, _, _ = k4_scope.registration_inputs()
    return dict(schema=SCHEMA, status="locked_before_new_schedule_or_counts", design=DESIGN,
                previous_rank_report=prior, shared_rank_report=shared, input_lock=prior_value["registration"],
                targets={"3class": k3.inputs()["sealed_ownTRAIN_counts"], "4class": k4_refs["targets"]},
                sources=[bind(p) for p in (__file__, probe.__file__, temporal.__file__, k3.__file__,
                                          k4_scope.__file__, k4_groups.__file__, k4_counts.__file__)],
                held_outcomes_allowed=False, raw_human_rows_allowed=False)


def register(output):
    return save_new(k3.fresh(output), dict(**plan(), recorded_at=now()))


def challenger_gain(rates, widths):
    """Use the current announced rates and only unmodified past bins for the leader."""
    require(rates.ndim == 3 and rates.shape[1] == len(widths) and np.isfinite(rates).all()
            and np.all(rates >= 0.) and np.all(widths > 0.), "Invalid sensory program")
    accumulated = np.cumsum(rates * widths[None, :, None], axis=1)
    past = np.concatenate((np.zeros_like(accumulated[:, :1]), accumulated[:, :-1]), axis=1)
    past_max = past.max(axis=2)
    leader = past.argmax(axis=2)
    unique = (past == past_max[:, :, None]).sum(axis=2) == 1
    current_best = rates.max(axis=2)
    incumbent = np.take_along_axis(rates, leader[:, :, None], axis=2)[:, :, 0]
    contrast = np.where(unique, (current_best - incumbent) / (REFERENCE_HZ + current_best), 0.)
    return 1. + AMOUNT * contrast


def static_gains(rates, gains, inner):
    total = rates.sum(axis=2)
    controls = {}
    for group in range(3):
        train = inner != group
        strength = total[train].sum(axis=0)
        joint = (total[train] * gains[train]).sum(axis=0)
        profile = np.divide(joint, strength, out=np.ones_like(joint), where=strength > 0.)
        np.testing.assert_allclose(strength * profile, joint, rtol=1e-14, atol=1e-12)
        controls[group] = profile
    return controls


def project(rates, multiplier, widths):
    return np.einsum("ntk,nt,t->nk", rates, np.broadcast_to(multiplier, rates.shape[:2]), widths) / widths.sum()


def grouping(data, task, input_lock):
    if task == "3class":
        samples, ids, saved = k3.scope_metadata(k3.inputs())
        labels, noise, cells, inner, shuffles = k3.group_rows(samples, ids)
    else:
        inspection = read(checked(input_lock["k4_visual_inspection"]))
        protocol = read(checked(input_lock["original_protocol"]))
        samples = inspection["features"]["samples"]
        ids = data["ids"]
        labels, noise, cells, inner, _, shuffles = k4_groups.partition(samples, ids.tolist(), protocol)
        saved = None
    np.testing.assert_array_equal(ids, data["ids"])
    np.testing.assert_array_equal(labels, data["labels"])
    np.testing.assert_array_equal(noise, data["noise"])
    return labels, noise, cells, inner, shuffles, saved


def forecast(features, y, labels, cells, inner):
    """Fixed matched ridge, with the sham schedule built anew on each training complement."""
    base = np.empty_like(y)
    out = {stage: np.empty_like(y) for stage in STAGES}
    for fold in range(3):
        for label in np.unique(labels):
            train = np.flatnonzero((inner != fold) & (labels == label))
            valid = np.flatnonzero((inner == fold) & (labels == label))
            train_center = cells[train, None] == cells[None, train]
            valid_center = cells[valid, None] == cells[None, train]
            require(np.all(valid_center.sum(axis=1) > 0), "An original class/noise cell is missing")
            train_center = train_center / train_center.sum(axis=1, keepdims=True)
            valid_center = valid_center / valid_center.sum(axis=1, keepdims=True)
            baseline = valid_center @ y[:, train]
            base[:, valid] = baseline
            for stage in STAGES:
                x = features[stage][fold]
                kernel = k3.kernel(x, train, valid, train_center, valid_center)
                operator = k3.operator(*kernel, train_center, valid_center)
                out[stage][:, valid] = probe.probabilities(operator @ y[:, train], baseline)
    return {**out, "class_noise": base}


def rank_metrics(scores, y, labels, noise, cells, task):
    k = scores.shape[1]
    peak = scores.max(axis=1)
    unique = (scores == peak[:, None]).sum(axis=1) == 1
    rank = np.where(peak == 0., k + 1, np.where(unique, scores.argmax(axis=1), k))
    model = np.stack([np.bincount(rank[cells == c], minlength=k + 2) / np.sum(cells == c) for c in np.unique(cells)])
    human = np.stack([y[cells == c].mean(axis=0) for c in np.unique(cells)])
    human = np.pad(human, ((0, 0), (0, 2)))
    correct = (np.arange(len(model)), np.unique(cells) // len(probe.LEVELS))
    metrics = dict(choice_jsd=float(np.mean(jensenshannon(model, human, base=2, axis=1)**2)),
                   accuracy_mae=float(np.mean(abs(model[correct] - human[correct]))),
                   max_response_bias=float(abs((model-human).mean(axis=0)[:k]).max()),
                   ties=int(np.sum(rank == k)), zeros=int(np.sum(rank == k+1)))
    focal = {}
    for true, other in temporal.FOCAL[task]:
        use = (labels == true) & (noise == .92)
        predicted, observed = float(np.mean(rank[use] == other)), float(y[use, other].mean())
        name = temporal.CHOICES[task][true] + "_to_" + temporal.CHOICES[task][other]
        focal[name] = dict(n=int(np.sum(use)), direct_wins=int(np.sum(rank[use] == other)),
                           human_share=observed, direct_share=predicted, absolute_error=abs(predicted-observed))
    return dict(metrics=metrics, focal=focal)


def evaluate(projections, targets, group, task):
    labels, noise, cells, inner, shuffles, _ = group
    y = targets[shuffles]
    predicted = forecast(projections, y, labels, cells, inner)
    loss = {arm: probe.losses(value, y, labels) for arm, value in predicted.items()}
    wrong = loss["adaptive"][2]
    require(np.all(wrong.sum(axis=1) > 0.), "Wrong-target weights missing")
    primary = (loss["time_matched"][1] - loss["adaptive"][1]).sum(axis=1) / wrong.sum(axis=1)
    tail = float((1 + np.sum(primary[1:] >= primary[0])) / len(primary))
    easy = np.isin(noise, (.68, .74))
    def summary(arm, mask):
        difficulty, alternatives, _ = loss[arm]
        return dict(difficulty=float(difficulty[0, mask].mean()),
                    wrong_alternative=float(alternatives[0, mask].sum() / wrong[0, mask].sum()))

    scores, ranks = {}, {}
    for arm in predicted:
        scores[arm] = dict(pooled=summary(arm, np.ones_like(easy)),
                           folds=[summary(arm, inner == fold) for fold in range(3)],
                           easy=summary(arm, easy), focal={})
        for true, other in temporal.FOCAL[task]:
            use = (labels == true) & (noise == .92)
            scores[arm]["focal"][temporal.CHOICES[task][true] + "_to_" +
                                 temporal.CHOICES[task][other]] = summary(arm, use)
    for arm in STAGES:
        cross_fitted = np.empty_like(projections[arm][0])
        for fold in range(3):
            cross_fitted[inner == fold] = projections[arm][fold][inner == fold]
        ranks[arm] = rank_metrics(cross_fitted, targets, labels, noise, cells, task)

    controls = ("protected", "time_matched", "class_noise")
    physical_controls = ("protected", "time_matched")
    adaptive, rank = scores["adaptive"], ranks["adaptive"]
    rival = "wrong_alternative"
    gates = dict(
        pooled_rival=all(adaptive["pooled"][rival] < scores[a]["pooled"][rival] for a in controls),
        grouped_rival=all(x[rival] < b[rival] for a in controls for x, b in
                          zip(adaptive["folds"], scores[a]["folds"], strict=True)),
        paired_shuffled_increment=tail <= .05,
        difficulty_and_easy=all(adaptive[scope][endpoint] <= scores[a][scope][endpoint] + 1e-12
                                for a in controls for scope, endpoint in
                                (("pooled", "difficulty"), ("easy", "difficulty"), ("easy", rival))),
        focal_calibrated=all(adaptive["focal"][name][rival] < scores[a]["focal"][name][rival]
                             for a in controls for name in adaptive["focal"]),
        focal_direct=all(rank["focal"][name]["absolute_error"] < ranks[a]["focal"][name]["absolute_error"]
                         for a in physical_controls for name in rank["focal"]),
        direct_choice_metrics=all(rank["metrics"][metric] < ranks[a]["metrics"][metric] for a in physical_controls
                                  for metric in ("choice_jsd", "accuracy_mae")),
        direct_bias_and_rejects=all(rank["metrics"][metric] <= ranks[a]["metrics"][metric] + 1e-12
                                     for a in physical_controls for metric in ("max_response_bias", "ties", "zeros")))
    return dict(probe=scores, direct_rank=ranks, paired_rival_gain_vs_matched_clock=float(primary[0]),
                paired_shuffle_tail=tail, gates=gates, eligible=all(gates.values()))


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = k3.fresh(output)
    pretarget = k3.fresh(output.with_name(output.stem + "_pretarget.json"))
    ref = k3.fixed(registration, digest)
    require({k:v for k,v in read(checked(ref)).items() if k != "recorded_at"} == plan(),
            "Prospective adaptive rule lock differs")
    lock = read(checked(ref))
    input_lock = read(checked(lock["input_lock"]))
    with reserve(OUT.parent / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        ticks, tasks = temporal.physical_inputs(input_lock)
        prepared, proof = {}, {}
        for task, data in tasks.items():
            rates = data["rates"]
            groups = grouping(data, task, input_lock)
            inner = groups[3]
            mult = challenger_gain(rates, np.diff(ticks))
            require(np.all(mult >= 1.) and np.all(mult <= 1. + AMOUNT)
                    and float((rates * mult[:, :, None]).max()) <= 10000., "Poisson rate domain changed")
            sham = static_gains(rates, mult, inner)
            projections = {}
            for horizon in temporal.CLOCKS:
                widths = temporal.window_overlap(ticks, horizon)
                projected = {name: {} for name in STAGES}
                for fold in range(3):
                    for name, gain in (("protected", 1.), ("time_matched", sham[fold]), ("adaptive", mult)):
                        projected[name][fold] = project(rates, gain, widths)
                projections[str(horizon)] = projected
            prepared[task] = (groups, projections)
            proof[task] = dict(ids=k3.seal_array(data["ids"]), gain=k3.seal_array(mult),
                               fold_profiles={str(k):v.tolist() for k,v in sham.items()},
                               active_gain_bins=int(np.sum(mult > 1.)), max_gain=float(mult.max()),
                               shuffled_groups=k3.seal_array(groups[4]))
        freeze = save_new(pretarget, dict(registration=ref, feature_proof=proof, targets_opened=False,
                                         recorded_at=now()))
        results = {}
        for task, (groups, projections) in prepared.items():
            ids = tasks[task]["ids"]
            if task == "3class":
                target = k3.own_train_targets(lock["targets"][task], ids, groups[3], groups[5])
            else:
                target, observations = k4_counts.own_train_targets(lock["targets"][task], ids)
                require(observations == 11200, "Original K4 ownTRAIN counts differ")
            results[task] = {h: evaluate(p, target, groups, task) for h,p in projections.items()}
    return save_new(output, dict(schema=SCHEMA, status="verified_ownTRAIN_causal_rule_screen", registration=ref,
                                pretarget=freeze, results=results, primary_window_ms=250,
                                qualifies_bounded_native_test={k:v["250"]["eligible"] for k,v in results.items()},
                                raw_human_rows_opened=False, held_outcomes_opened=False, new_native_paths=0,
                                new_connector_or_wang_fits=0, human_fit_accepted=False, recorded_at=now(),
                                process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", type=Path, required=True)
        if command == "run":
            sub.add_argument("--registration", type=Path, required=True)
            sub.add_argument("--sha256", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print(register(**args) if command == "register" else run(digest=args.pop("sha256"), **args))


if __name__ == "__main__":
    main()

