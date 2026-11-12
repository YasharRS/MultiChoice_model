"""Test early, count-conditioned K4 first-event timing on original source_0 TRAIN."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools import audit_goal39_k3_regional_increment as kernels
from tools import audit_goal43_k4_exact_w0_early_cue as prior

p = prior.p
layer = prior.layer
probe = p.probe
OUT = p.archive.WORK / "pooled_human_fit_20261112_v44"
SCHEMA = "goal44_K4_first_event_latency_residual_v1"
PREFIX = 7
WEIGHT = .10
ARMS = ("W0", "matched_count", "count_and_timing")
CONTROLS = ("class_noise", "W0", "matched_count")


def fresh(path):
    path = path.resolve()
    p.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal44 path")
    return path


def plan():
    ref = prior.design_base.record(p.OUT / "k4_original_conv3_rival_signal_01.json",
                                   prior.design_base.ORIGINAL_REPORT_SHA)
    history = p.read(p.checked(ref))
    lock = p.read(p.checked(history["registration"]))
    p.require(history["exact_W0_comparator_reproduced"] and not history["held_outcomes_read"],
              "Exact original K4 ownTRAIN scope required")
    return dict(
        schema=SCHEMA, status="locked_before_features_or_scoring", prior=ref,
        layer_registration=lock["inputs"]["layer_registration"], trained=lock["models"]["trained"],
        scope=lock["expected_scope"], sources=[p.bind(path) for path in
            (__file__, prior.__file__, p.__file__, layer.__file__, layer.raw.__file__,
             probe.__file__, prior.design_base.early.__file__, kernels.__file__)],
        timing="Sum exact regional events per channel in the first seven complete archived 0.1-ms-clock "
               "bins, ending 233.3 ms after input onset. Use count and a count-weighted physical midpoint "
               "moment about the prefix center. Within each fitting complement only, subtract the per-channel "
               "through-origin least-squares projection of moment on count. Blank channels remain zero.",
        matched_comparison="Protected regional Conv3 three-epoch features unchanged. Compare no added kernel, "
                           ".10 normalized early-count kernel, and equal total kernel weight with .05 counts "
                           "and .05 count-residualized timing. Identical ridge, sources and 499 profile shuffles. "
                           "The diagnostic baseline conditions on class/noise, not the feature construction.",
        acceptance="Wrong-option Brier improves pooled and in all three source folds against all controls. "
                   "Both reciprocal 92% conditional Briers improve and pooled/easy difficulty does not worsen. "
                   "The paired source-profile shuffle tail is at most .05 against every control.",
        prefix_bins=PREFIX, augmentation_weight=WEIGHT, ridge=probe.RIDGE, shuffles=probe.PERMUTATIONS,
        held_outcomes_allowed=False, targets_opened=False, new_native_paths=0,
    )


def feature_bank(cache, frozen_rows, ids, lengths):
    """Rebuild the protected raw regional feature and early summaries in one stream."""
    index = {sample: position for position, sample in enumerate(ids)}
    ticks = np.rint(np.linspace(50., 1050., 31) / .1)
    np.testing.assert_array_equal(lengths, np.diff(ticks * .1) / 1000.)
    p.require(ticks[PREFIX] == 2833 and ticks[PREFIX + 1] == 3167, "Original complete-bin prefix differs")
    midpoint = (ticks[:PREFIX] + ticks[1:PREFIX+1] - ticks[0] - ticks[PREFIX]) / (2 * (ticks[PREFIX] - ticks[0]))
    base = np.empty((len(ids), layer.FEATURES))
    count = np.empty((len(ids), 400))
    moment = np.empty_like(count)
    seen, chunks = set(), []
    for chunk in cache["chunks"]:
        rows_ref = layer.source_ref(chunk, "rows")
        rows = p.read(p.checked(rows_ref))
        selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in index]
        if not selected:
            continue
        p.require(len(rows) == chunk["n"], "Raw regional chunk row count changed")
        offsets, samples = zip(*selected, strict=True)
        p.require(not seen.intersection(samples) and len(set(samples)) == len(samples), "Duplicate selected row")
        for offset, sample in selected:
            actual, expected = rows[offset], frozen_rows[sample]
            p.require(all(actual[key] == expected[key] for key in (*p.archive.SOURCE_FIELDS, "input")),
                      "Selected row lost frozen stimulus identity")
        seen.update(samples)
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(p.checked(array_ref), allow_pickle=False) as data:
            raw = data["trained__regional_sum"]
            p.require(raw.dtype == np.uint8 and raw.shape == (len(rows), 30, 400, 3, 3),
                      "Exact original Conv3 regional event geometry required")
            events = raw[np.asarray(offsets)]
        positions = [index[sample] for sample in samples]
        matrix = sparse.csr_matrix(events.reshape(-1, 3600), dtype=np.float64)
        base[positions] = layer.raw.raw_epochs(matrix, np.arange(len(samples)), lengths)
        early = events[:, :PREFIX].sum(axis=(3, 4), dtype=np.float64)
        count[positions] = early.sum(axis=1)
        moment[positions] = np.einsum("ntc,t->nc", early, midpoint)
        chunks.append(dict(rows=rows_ref, array=array_ref, selected=len(positions)))
    p.require(seen == set(ids) and np.isfinite(base).all() and np.isfinite(moment).all()
              and np.all(moment[count == 0] == 0) and np.any(moment != 0), "Incomplete or invalid feature bank")
    return base, count, moment, chunks


def fit_operators(base, count, moment, labels, cells, groups):
    """Freeze fold-only residualization and prediction operators before target access."""
    for train, valid, fallback, unchanged in probe.prediction_operators(base, labels, cells, groups):
        source_cells = (cells[train, None] == cells[None, train]).astype(float)
        source_cells /= source_cells.sum(axis=1, keepdims=True)
        c_train, m_train = count[train], moment[train]
        count_square = np.einsum("nc,nc->c", c_train, c_train)
        slope = np.divide(np.einsum("nc,nc->c", c_train, m_train), count_square,
                          out=np.zeros(400), where=count_square > 0)
        timing = moment - count * slope
        p.require(np.all(timing[count == 0.] == 0.) and np.isfinite(timing).all(),
                  "Count projection invented support or returned nonfinite values")
        orthogonality = np.abs(np.sum(c_train * timing[train], axis=0))
        scale = np.sum(np.abs(c_train * m_train), axis=0) + count_square * np.abs(slope)
        roundoff_bound = (len(train) + 8) * np.finfo(float).eps * np.maximum(scale, 1.)
        p.require(np.all(orthogonality <= roundoff_bound), "Fit-only timing residual not orthogonal to count")
        gram, cross = kernels.normalized_kernels(base, train, valid, fallback, source_cells)
        count_gram, count_cross = kernels.normalized_kernels(count, train, valid, fallback, source_cells)
        time_gram, time_cross = kernels.normalized_kernels(timing, train, valid, fallback, source_cells)
        operators = {"W0": unchanged}
        for arm, a, b in (
            ("matched_count", count_gram, count_cross),
            ("count_and_timing", (count_gram + time_gram) / 2, (count_cross + time_cross) / 2),
        ):
            system = gram + WEIGHT * a
            system.flat[::len(train)+1] += probe.RIDGE
            transfer = solve(system, (cross + WEIGHT * b).T, assume_a="pos").T
            operators[arm] = fallback + transfer - transfer @ source_cells
        yield train, valid, fallback, operators, slope


def predictions(operators, target):
    result = {arm: np.empty_like(target) for arm in ("class_noise", *ARMS)}
    for train, valid, fallback, arms, _ in operators:
        learn = target[:, train]
        no_image = fallback @ learn
        result["class_noise"][:, valid] = no_image
        for arm, operator in arms.items():
            result[arm][:, valid] = probe.probabilities(operator @ learn, no_image)
    return result


def summarize(result, target, labels, noise, groups):
    losses = {name: probe.losses(pred, target, labels) for name, pred in result.items()}
    wrong = losses["class_noise"][2]
    wrong_mass = wrong.sum(axis=1)
    p.require(np.all(wrong_mass > 0), "No observed wrong alternatives")
    easy = np.isin(noise, (.68, .74))
    values = {}
    for name, (difficulty, alternative, _) in losses.items():
        focal = {}
        for true, rival in ((2, 3), (3, 2)):
            use = (labels == true) & (noise == .92)
            weight = wrong[0, use]
            p.require(use.sum() == 28 and weight.sum() > 0., "Original reciprocal scope changed")
            observed = np.divide(target[0, use, rival], weight, out=np.zeros_like(weight), where=weight > 0.)
            prediction = result[name][0, use]
            residual = 1. - prediction[:, true]
            share = np.divide(prediction[:, rival], residual, out=np.full_like(residual, 1./3.),
                              where=residual > 1e-12)
            focal[p.archive.CLASSES[true] + "_to_" + p.archive.CLASSES[rival]] = float(
                np.average((share-observed)**2, weights=weight))
        values[name] = dict(wrong_Brier=float(alternative[0].sum()/wrong_mass[0]),
                            difficulty_Brier=float(difficulty[0].mean()),
                            easy_difficulty_Brier=float(difficulty[0, easy].mean()), focal=focal)
    paired = {}
    candidate = values["count_and_timing"]
    for control in CONTROLS:
        alternative = losses[control][1] - losses["count_and_timing"][1]
        gains = alternative.sum(axis=1)/wrong_mass
        paired[control] = dict(pooled_gain=float(gains[0]),
            source_group_gains=[float(alternative[0, groups == fold].sum()/wrong[0, groups == fold].sum())
                                for fold in range(3)],
            shuffle_tail=float((1 + np.count_nonzero(gains[1:] >= gains[0]))/len(gains)),
            difficulty_protected=all(candidate[k] <= values[control][k]
                                     for k in ("difficulty_Brier", "easy_difficulty_Brier")),
            both_focal_improve=all(v < values[control]["focal"][k] for k, v in candidate["focal"].items()))
    qualifies = all(row["pooled_gain"] > 0 and min(row["source_group_gains"]) > 0
                    and row["shuffle_tail"] <= .05 and row["difficulty_protected"] and row["both_focal_improve"]
                    for row in paired.values())
    return values, paired, qualifies


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = fresh(output)
    freeze_path = fresh(output.with_name(output.stem + "_pretarget.json"))
    ref = prior.design_base.record(registration, digest)
    lock = p.read(p.checked(ref))
    opened = False
    try:
        p.require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(),
                  "Fixed latency assay registration changed")
        with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=120), threadpool_limits(limits=1):
            layer_lock = p.read(p.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known, refs = layer.source_plan(
                layer_lock, lock["trained"])
            p.require(refs == lock["scope"] and metadata["targets"] == lock["scope"]["ownTRAIN_target"],
                      "Original ownTRAIN source or target binding changed")
            labels, noise, cells, groups, sources, shuffle = layer.partition(samples, ids, protocol)
            base, count, moment, chunks = feature_bank(cache, rows, ids, lengths)
            operators = list(fit_operators(base, count, moment, labels, cells, groups))
            digest_array = lambda a: sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
            frozen = p.save_new(freeze_path, dict(registration=ref, chunks=chunks,
                feature_sha256={name: digest_array(array) for name, array in
                                dict(W0=base, count=count, moment=moment).items()},
                folds_sha256=digest_array(groups), shuffles_sha256=digest_array(shuffle),
                fit_only_projection_sha256=[digest_array(row[-1]) for row in operators],
                human_outcomes_opened=False, recorded_at=p.now()))
            opened = True
            human, observations = prior.design_base.early.own_train_targets(metadata["targets"], ids)
            result = predictions(operators, human[shuffle])
            values, paired, qualifies = summarize(result, human[shuffle], labels, noise, groups)
            for arm, key in (("class_noise", "baseline_loss"), ("W0", "probe_loss")):
                for endpoint, name in (("wrong_alternative", "wrong_Brier"), ("difficulty", "difficulty_Brier")):
                    np.testing.assert_allclose(values[arm][name], known[endpoint][key], atol=1e-12, rtol=0.)
        return p.save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_latency_diagnostic",
            registration=ref, pretarget=frozen, images=len(ids), sources=len(sources), observations=observations,
            scores=values, paired=paired, qualifies_separate_connector_check=qualifies,
            exact_W0_reproduced=True, native_qualified=False, human_fit_accepted=False,
            ownTRAIN_targets_opened=True, held_outcomes_opened=False, new_native_paths=0,
            process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))
    except Exception as error:
        p.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=ref,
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

