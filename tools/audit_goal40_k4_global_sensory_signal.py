"""Compare protected K4 W0 and one archived causal sensory representation on ownTRAIN."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal40_k4_reservoir_input_scope as scope
from tools import goal39_k4_archive as archive

import numpy as np
from threadpoolctl import threadpool_limits

from bridge import kernel_capsule
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K4_archived_global_sensory_signal_v1"
CASE = "reference-global-temporal"
ARMS = ("protected_W0", CASE)
CAPSULE = archive.WORK / "iterative_human_fit/20261031t201300z/kernel_capsule/manifest.json"
CAPSULE_SHA = "0e1982d8554555aa02740b60ff40f6997c99bb33ce446ef93751ccf8761c1fe4"
CHECKPOINT = "62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7"
MAPPING = "6c1afc2a0faf5cbfce58f5ba5ef5c29e1d4ef567361240bb5c73e8d663f223f5"
NOISY = "a7791a1dfa2b3c6debd76d88b994e9776dc1103b56e706b0bfd5af518189488e"
PRIOR = probe.OUT / "image_choice_localization_01.json"
SOURCES = (Path(__file__), Path(probe.__file__), Path(scope.__file__), Path(archive.__file__),
           Path(kernel_capsule.__file__))


def check_output(path):
    require(path.resolve().parent == scope.OUT.resolve() and not path.exists(), "Use a new Goal40 output path")


def register(output):
    check_output(output)
    start = process_time()
    stage = read(probe.ROOT / "research/GOAL39_EXECUTION_20261112.json")["references"]["image_choice_localization_01"]
    require(checked(stage) == PRIOR.resolve(), "Original K4 sensory diagnostic differs")
    original = read(checked(stage))
    source = read(checked(original["registration"]))
    require(original["status"] == "ownTRAIN_image_association_complete" and original["held_outcomes_read"] is False
            and source["fixed_ridge"] == probe.RIDGE and source["permutations"] == probe.PERMUTATIONS
            and source["adapters"][archive.TASK] == bind(archive.__file__),
            "Original sensory scorer and identity required")
    provenance = original["tasks"][archive.TASK]["provenance"]
    inspection, expected = scope.FILES["visual_inspection"]
    require(bind(inspection)["sha256"] == expected and provenance["source_inspection"] == bind(inspection),
            "Exact protected W0 inspection required")
    capsule = bind(CAPSULE)
    require(capsule["sha256"] == CAPSULE_SHA, "Archived global temporal capsule changed")
    baseline = read(checked(capsule))
    task = baseline["tasks"][archive.TASK]
    alt = task["cases"][CASE]
    require(task["checkpoint_sha256"] == CHECKPOINT and alt["mapping_sha256"] == MAPPING
            and alt["splits"]["test_noisy"]["sha256"] == NOISY and baseline["human_data_included"] is False,
            "Unexpected alternative checkpoint or representation")
    return save_new(output, dict(schema=SCHEMA, status="locked_before_scoring",
        sources=[bind(path) for path in SOURCES], prior=stage, original_inspection=bind(inspection),
        protocol=provenance["protocol"], trials=provenance["trials"], targets=provenance["targets"],
        alternative_capsule=capsule, alternative_mapping=MAPPING, alternative_noisy=NOISY,
        protected_mapping=archive.MAPPING_SHA256, original_source_train_signature=archive.TRAIN_SIGNATURE,
        images=archive.TRAIN_IMAGES, human_rows=archive.TRAIN_IMAGES * archive.HUMANS_PER_IMAGE,
        physical_gain_multiplier=archive.GAIN, epochs=probe.EPOCHS, fixed_ridge=probe.RIDGE,
        seed=probe.SEED, permutations=probe.PERMUTATIONS,
        exploratory_scope="Only exact archived physical Hz and visual metadata were inspected before this lock. "
                          "A change in physical Cup/Pear gaps nominated one archived global-temporal comparator.",
        comparison="Same exact 30-bin clock and frozen gain multiplier with each case's independent visual-TRAIN q95. "
                   "This compares checkpoint, thresholds, representation and learned mapping together. "
                   "The global mapping is frozen and applies to every class; no focal-class gate or human inputs.",
        primary="Conditional wrong-alternative Brier. Both arms use the exact Goal39 class/noise residual model "
                "and 499 shared whole-source shuffles within class and inner fold. Reproduce the W0 Hz endpoint.",
        guards="Positive pooled and all three fold gains against both W0 and class/noise; candidate shuffle "
               "tail at most .05 against class/noise; nonworse pooled difficulty against both controls.",
        direct_diagnostics="Uncalibrated physical mean-input argmax frequencies and accuracy by class/noise. "
                           "Report ties as a separate input-only category. These are sensory diagnostics.",
        targets_loaded=False, held_outcomes_allowed=False, registration_process_seconds=process_time()-start,
        recorded_at=now()))


def partition(samples, ids, protocol):
    fold = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    train = set(fold["train_ids"])
    label = np.array([samples[i]["label"] for i in ids])
    noise = np.array([samples[i]["noise_level"] for i in ids])
    sources = np.array([samples[i]["source_id"] for i in ids])
    require(fold["train_rows"] == 11200 and fold["train_signature"] == archive.TRAIN_SIGNATURE
            and len(train) == 112 and len(ids) == archive.TRAIN_IMAGES and set(sources) == train,
            "Original ownTRAIN source and observation counts differ")
    assignments = probe.inner_assignment([dict(source_id=s, true_label_vision=int(c))
                                            for s, c in zip(sources, label, strict=True)], "source", 4)
    inner = np.array([assignments[s] for s in sources])
    cell = label * len(archive.LEVELS) + np.array([archive.LEVELS.index(level) for level in noise])
    np.testing.assert_array_equal(np.bincount(cell), np.full(20, 28))
    blocks = defaultdict(list)
    for source in sorted(train):
        rows = np.flatnonzero(sources == source)
        rows = rows[np.argsort(noise[rows])]
        require(tuple(noise[rows]) == archive.LEVELS and len(set(label[rows])) == len(set(inner[rows])) == 1,
                "A source profile crosses a class, noise or inner-fold boundary")
        blocks[int(label[rows[0]]), int(inner[rows[0]])].append(rows)
    require(len(blocks) == 12 and min(map(len, blocks.values())) >= 2, "Incomplete grouped shuffle support")
    indices = probe.permutations(list(blocks.values()), len(ids))
    require(np.all(cell[indices] == cell) and np.all(inner[indices] == inner), "Shuffle left the source block")
    return label, noise, cell, inner, train, indices


def sensory(lock, inspection, protocol):
    evidence, gain, samples, ids, ticks = scope.frozen_inputs(inspection, protocol)
    features = inspection["features"]
    phi = np.load(archive.bound(features["phi"], archive.PHI_SHA256), mmap_mode="r", allow_pickle=False)
    prior = np.load(archive.bound(features["prior"]), allow_pickle=False)
    with np.load(archive.bound(features["fixed_visual_mapping"], archive.MAPPING_SHA256), allow_pickle=False) as m:
        np.testing.assert_array_equal(prior, m["weights"])
    require(phi.shape == (720, 30, 256) and prior.shape == (256, 4)
            and phi.dtype == prior.dtype == np.float64, "Protected W0 mapping geometry differs")
    np.testing.assert_allclose(np.maximum(phi[ids] @ prior, 0.), evidence[ids], atol=1e-10, rtol=1e-10)
    lengths = np.asarray(features["lengths_s"])
    np.testing.assert_array_equal(lengths, np.diff(ticks * scope.DT_MS) / 1000.)
    capsule = checked(lock["alternative_capsule"])
    global_view = kernel_capsule.KernelEvidenceCapsule(capsule.parent, CAPSULE_SHA, archive.TASK, CHECKPOINT)
    case = global_view.cases[CASE]
    require(case["mapping_sha256"] == MAPPING and case["splits"]["test_noisy"]["sha256"] == NOISY
            and case["training_scope"] == "clean_and_noisy_visual_TRAIN_only"
            and tuple(global_view.classes) == archive.CLASSES, "Unexpected global temporal case")
    rows = [{key: row[key] for key in archive.SOURCE_FIELDS} for row in global_view.samples["test_noisy"]]
    require(rows == samples, "Exact original K4 stimuli differ between the cached sensory arms")
    alternatives = global_view.arrays[CASE]["test_noisy"][ids]
    alternative_gain = global_view.gain_hz(CASE, archive.GAIN)
    rates = {ARMS[0]: evidence[ids]*gain, ARMS[1]: alternatives*alternative_gain}
    require(all(r.shape == (560, 30, 4) and np.isfinite(r).all() and (r >= 0.).all() for r in rates.values()),
            "Input rates differ from the physical nonnegative shape")
    provenance = {ARMS[0]: dict(checkpoint=archive.CHECKPOINT_SHA256, mapping=archive.MAPPING_SHA256,
                               clean_visual_TRAIN_q95=archive.SCALE95, gain_hz=gain),
                  ARMS[1]: dict(checkpoint=CHECKPOINT, mapping=MAPPING, noisy=NOISY,
                               clean_visual_TRAIN_q95=case["positive_scale95"], gain_hz=alternative_gain)}
    return rates, lengths, samples, ids, provenance


def direct_diagnostic(rates, lengths, counts, labels, noise):
    mean = np.average(rates, axis=1, weights=lengths)
    top = mean == mean.max(1, keepdims=True)
    unique = (top.sum(1) == 1) & (mean.max(1) > 0.)
    wins = np.where(unique, top.argmax(1), len(archive.CLASSES))
    rows, errors = [], []
    for label, target in enumerate(archive.CLASSES):
        for level in archive.LEVELS:
            use = (labels == label) & (noise == level)
            model = np.bincount(wins[use], minlength=5)
            human = counts[use].sum(0)
            model_accuracy = model[label] / use.sum()
            human_accuracy = human[label] / human.sum()
            errors.append(abs(model_accuracy - human_accuracy))
            rows.append(dict(class_name=target, noise_level=level, images=int(use.sum()),
                visual_argmax_counts=model.tolist(), human_choice_counts=human.tolist(),
                visual_argmax_accuracy=float(model_accuracy), human_accuracy=float(human_accuracy),
                visual_minus_human_response_share=(model[:4]/model.sum()-human/human.sum()).tolist(),
                median_total_input_hz=float(np.median(mean[use].sum(1)))))
    human_share = counts.sum(0) / counts.sum()
    model_share = np.bincount(wins, minlength=5) / len(wins)
    return dict(cells=rows, macro_accuracy_MAE=float(np.mean(errors)),
                max_abs_pooled_response_bias=float(np.max(np.abs(model_share[:4]-human_share))),
                pooled_visual_response_share=model_share.tolist(), pooled_human_response_share=human_share.tolist(),
                input_only_tie_or_zero=int((~unique).sum()))


def contrasts(scores):
    metrics = {}
    for endpoint in probe.COMPONENTS:
        base, alt = (scores[arm][endpoint] for arm in ARMS)
        np.testing.assert_allclose(base["baseline_loss"], alt["baseline_loss"], rtol=0., atol=1e-12)
        metrics[endpoint] = dict(
            pooled_gain_vs_protected=base["probe_loss"]-alt["probe_loss"],
            pooled_gain_vs_class_noise=alt["gain"],
            fold_gains_vs_protected=[a-b for a, b in zip(alt["fold_gains"], base["fold_gains"], strict=True)],
            fold_gains_vs_class_noise=alt["fold_gains"], shuffle_tail_vs_class_noise=alt["permutation_tail_fraction"])
    primary, difficulty = metrics["wrong_alternative"], metrics["difficulty"]
    guard = dict(pooled_wrong_Brier_positive_vs_both=min(primary["pooled_gain_vs_protected"],
        primary["pooled_gain_vs_class_noise"]) > 0.,
        all_fold_wrong_Brier_positive_vs_both=min(primary["fold_gains_vs_protected"] +
            primary["fold_gains_vs_class_noise"]) > 0.,
        shuffle_tail_vs_class_noise_at_most_05=primary["shuffle_tail_vs_class_noise"] <= .05,
        difficulty_nonworse_vs_both=min(difficulty["pooled_gain_vs_protected"],
            difficulty["pooled_gain_vs_class_noise"]) >= -1e-12)
    return metrics, guard


def run(registration, expected, output):
    check_output(output)
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == expected and lock["schema"] == SCHEMA
                and lock["status"] == "locked_before_scoring" and lock["sources"] == [bind(p) for p in SOURCES]
                and lock["held_outcomes_allowed"] is False, "Exact registered sensory analysis required")
        prior = read(checked(lock["prior"]))["tasks"][archive.TASK]["stages"]["sensory_Hz"]
        inspection = read(checked(lock["original_inspection"]))
        protocol = read(archive.bound(lock["protocol"], archive.PROTOCOL_SHA256))
        require(protocol["dataset"]["trials_sha256"] == lock["trials"]["sha256"], "Human dataset identity differs")
        with reserve(probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            rates, lengths, samples, ids, provenance = sensory(lock, inspection, protocol)
            labels, noise, cell, inner, train, permutations = partition(samples, ids, protocol)
            targets_opened = True
            original = archive.original_targets(checked(lock["trials"]), samples, train)
            with np.load(checked(lock["targets"]), allow_pickle=False) as saved:
                target = saved["full"]
            np.testing.assert_array_equal(np.flatnonzero(original.sum(1)), ids)
            np.testing.assert_array_equal(original[ids].sum(1), np.full(560, 20))
            np.testing.assert_allclose(target, original / original.sum(), rtol=0., atol=1e-12)
            y = (original[ids]/20)[permutations]
            scores = {}
            direct = {}
            for arm, r in rates.items():
                x = np.concatenate([np.average(r[:, a:b], axis=1, weights=lengths[a:b])
                                    for a, b in probe.EPOCHS], axis=1)
                scores[arm] = probe.evaluate_stage(x, y, labels, cell, inner)
                direct[arm] = direct_diagnostic(r, lengths, original[ids], labels, noise)
        for endpoint in probe.COMPONENTS:
            for field in ("gain", "probe_loss", "baseline_loss", "fold_gains", "null_q95", "permutation_tail_fraction"):
                np.testing.assert_allclose(scores[ARMS[0]][endpoint][field], prior[endpoint][field], atol=1e-12, rtol=0.)
        comparison, guards = contrasts(scores)
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_diagnostic_complete",
            registration=bind(registration), images=len(ids), sources=len(train), original_human_rows=int(original.sum()),
            prior_W0_sensory_metrics_reproduced=True, identity=provenance, scores=scores,
            comparison=comparison, guards=guards, supports_sensory_followup=all(guards.values()),
            direct_visual_argmax_diagnostics=direct, held_outcomes_read=False, native_paths=0, new_GPU_jobs=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    execute = sub.add_parser("run")
    for command in (lock, execute):
        command.add_argument("--output", required=True, type=Path)
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
