"""Screen the fixed R-STDP teaching-map projection of exact K4 early voltage."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal43_k4_exact_w0_early_cue as earlier
from tools import audit_goal39_k3_regional_increment as kernels

import numpy as np
from scipy.linalg import solve


p = earlier.p
layer = earlier.layer
probe = p.probe
base_design = earlier.design_base
SCHEMA = "goal43_K4_teaching_map_early_voltage_projection_v1"
BLOCK_WEIGHT = 0.10
TEACHING_MAP_SHA = "e46c92b2cb3d5189df1736a710f7fb462a9f97a1746d8c7e1d6d56a1e6dd8206"
CHECKPOINT_META_SHA = "cd709aa28454255c89f0d98d3398ba3ea30de870204e3de05bc95a051da97d6c"
PRIOR_REPORT_SHA = "e51b01ecd9179b55a287f6cf9bc3cad91a299068dc354fe7cd27ccb1d4dabbb3"
BANK_SHA = "4ec7d34c18162b15974d34b4e5b5e5c42cad9fd0ace9bdf20e872dec80caa18b"
ARMS = ("W0", "spike", "potential")
COMPARATORS = ("W0", "spike", "class_noise")


def teaching_map(metadata):
    raw = p.read(p.checked(metadata))
    mapping = np.asarray(raw["policy"]["mapping"], dtype="<i2")
    p.require(raw["task"] == "4class" and tuple(raw["classes"]) == p.archive.CLASSES
              and raw["weight_sha256"] == p.archive.CHECKPOINT_SHA256
              and raw["plasticity_variant"] == "multiwinner_class_modulated"
              and "TRAIN-source validation" in raw["diagnostic"]["scope"]
              and "no TEST selection" in raw["diagnostic"]["scope"]
              and mapping.shape == (400,) and np.array_equal(np.bincount(mapping), [100] * 4)
              and sha256(mapping.tobytes()).hexdigest() == TEACHING_MAP_SHA,
              "Original visual-TRAIN teaching map changed")
    return mapping


def plan():
    prior_ref = base_design.record(earlier.OUT / "k4_exact_w0_early_cue_01.json", PRIOR_REPORT_SHA)
    prior = p.read(p.checked(prior_ref))
    pretarget = p.read(p.checked(prior["pretarget"]))
    prior_lock = p.read(p.checked(prior["registration"]))
    p.require(prior["status"] == "verified_grouped_ownTRAIN_diagnostic"
              and prior["observations"] == 11200 and prior["images"] == 560
              and prior["acceptance"]["both_focal_directions"]
              and not prior["qualifies_separate_spike_compatible_probe"] and not prior["held_outcomes_opened"],
              "Existing whole-channel focal gain and failed overall guards required")
    bank_ref = pretarget["verified_bank"]
    bank = p.read(p.archive.bound(bank_ref, BANK_SHA))
    prep = p.read(p.checked(bank["preregistration"]))
    metadata = p.read(p.checked(prep["full_fixture_references"]["registration"]))["cases"]["4class"]["metadata"]
    p.archive.bound(metadata, CHECKPOINT_META_SHA)
    teaching_map(metadata)
    p.require(bank["status"] == "verified_target_free_bank" and bank["target_free_variation_gate"]
              and not bank["human_outcomes_opened"] and bank["cue_axis"]
              == ["subthreshold_voltage_fraction", "first_event_fraction"], "Verified paired cue scope changed")
    return dict(schema=SCHEMA, status="locked_before_projected_cue_scoring", prior=prior_ref,
                bank=bank_ref, cues=bank["qualified_cue_bank"], teaching_metadata=metadata,
                source_files=[p.bind(Path(path)) for path in dict.fromkeys((__file__, earlier.__file__,
                    base_design.__file__, p.__file__, layer.__file__, probe.__file__, kernels.__file__,
                    base_design.early.__file__))],
                layer_registration=prior_lock["layer_registration"], trained=prior_lock["trained"],
                scope=prior_lock["scope"], images=560, sources=112, original_human_rows=11200,
                context="source_0", map_sha256_int16=TEACHING_MAP_SHA,
                projection="Four means using the original visual-TRAIN teaching groups of 100 channels each. "
                           "Subtract the mean of the four within every image, leaving option contrast. The same "
                           "fixed projection applies to all images, noises and both paired representations. "
                           "The true class and noise never enter the projection.",
                kernels="Add lambda times a separately TRAIN-centered/RMS-scaled/dimension-normalized four-cue "
                        "kernel to the existing unscaled W0 kernel. This leaves W0 contribution and ridge fixed "
                        "even when a cue is absent. The existing class/noise centering is diagnostic only.",
                lambda_fixed=BLOCK_WEIGHT, ridge=probe.RIDGE, shuffle_seed=probe.SEED, shuffles=probe.PERMUTATIONS,
                null="499 original same-profile shuffles for all arms together. Report both absolute class/noise "
                     "and paired incremental nulls; the latter test joint source-profile exchangeability, "
                     "not conditional independence given the exact W0 and spike arrays.",
                guards="Original pooled/all-group, both focal and pooled/easy difficulty gates vs all comparators. "
                       "Require positive wrong-response-weighted gain also across all 18 nonfocal cells "
                       "against W0, matched spike and class/noise. Each pooled paired shuffle tail at most .05.",
                limits="Single cache-only adaptive diagnostic, no weight/window selection, no GPU/native "
                       "paths, no held outcomes or model promotion.",
                targets_opened=False, held_outcomes_allowed=False)


def project(cues, mapping):
    group = np.stack([cues[..., mapping == k].mean(axis=-1) for k in range(4)], axis=-1)
    return group - group.mean(axis=-1, keepdims=True)


def predictions(x, cues, target, labels, cells, groups):
    result = {name: np.empty_like(target) for name in (*ARMS, "class_noise")}
    for train, valid, base, reference in probe.prediction_operators(x, labels, cells, groups):
        learn = target[:, train]
        no_image = base @ learn
        result["class_noise"][:, valid] = no_image
        result["W0"][:, valid] = probe.probabilities(reference @ learn, no_image)
        train_cells = (cells[train, None] == cells[None, train]).astype(float)
        train_cells /= train_cells.sum(1, keepdims=True)
        w0_gram, w0_cross = kernels.normalized_kernels(x, train, valid, base, train_cells)
        for name, cue in cues.items():
            gram, cross = kernels.normalized_kernels(cue, train, valid, base, train_cells)
            combined = w0_gram + BLOCK_WEIGHT * gram
            combined.flat[::len(train) + 1] += probe.RIDGE
            transfer = solve(combined, (w0_cross + BLOCK_WEIGHT * cross).T, assume_a="pos").T
            operator = base + transfer - transfer @ train_cells
            result[name][:, valid] = probe.probabilities(operator @ learn, no_image)
    return result


def summarize(raw, labels, cells, groups, noise, target):
    loss = {name: probe.losses(value, target, labels) for name, value in raw.items()}
    wrong = loss["class_noise"][2]
    scores = {name: {} for name in ARMS}
    focal = {name: {} for name in ARMS}
    paired, nonfocal = {}, {}
    outside_focal = ~((noise == .92) & np.isin(labels, (2, 3)))
    for endpoint, component in (("difficulty", 0), ("wrong_alternative", 1)):
        weights = wrong if component else np.ones_like(wrong)
        normalizer = weights.sum(1)
        p.require(np.all(normalizer > 0.), "Expected observed support for each shuffle")
        baseline = loss["class_noise"][component]
        for name in ARMS:
            delta = baseline - loss[name][component]
            per_permutation = delta.sum(1) / normalizer
            cell_scores = []
            for cell in np.unique(cells):
                mask = cells == cell
                cell_scores.append(dict(label=int(cell) // 5, noise=probe.LEVELS[int(cell) % 5],
                    images=int(mask.sum()), wrong_mass=float(wrong[0, mask].sum()),
                    gain=float(delta[0, mask].sum() / weights[0, mask].sum())))
            scores[name][endpoint] = dict(gain=float(per_permutation[0]),
                permutation_tail_fraction=float((1 + (per_permutation[1:] >= per_permutation[0]).sum()) / len(target)),
                null_q95=float(np.quantile(per_permutation[1:], .95)), baseline_loss=float(baseline[0].sum()/normalizer[0]),
                probe_loss=float(loss[name][component][0].sum()/normalizer[0]), cells=cell_scores,
                fold_gains=[float(delta[0, groups == fold].sum()/weights[0, groups == fold].sum()) for fold in range(3)])
    for name in COMPARATORS:
        delta = loss[name][1] - loss["potential"][1]
        values = delta.sum(1) / wrong.sum(1)
        paired[name] = dict(gain=float(values[0]), null_q95=float(np.quantile(values[1:], .95)),
                            tail=float((1 + (values[1:] >= values[0]).sum()) / len(target)))
        nonfocal[name] = float(delta[0, outside_focal].sum() / wrong[0, outside_focal].sum())
    for true, rival in ((2, 3), (3, 2)):
        mask = (labels == true) & (noise == .92)
        weights = wrong[0, mask]
        actual = np.divide(target[0, mask, rival], weights, out=np.zeros_like(weights), where=weights > 0.)
        label = f"{p.archive.CLASSES[true]}_to_{p.archive.CLASSES[rival]}"
        result = {}
        for name, prediction in raw.items():
            modeled = 1. - prediction[0, mask, true]
            share = np.divide(prediction[0, mask, rival], modeled, out=np.full_like(weights, 1./3.),
                              where=modeled > 1e-12)
            result[name] = float(np.average((share - actual) ** 2, weights=weights))
        for name in ARMS:
            focal[name][label] = dict(images=int(mask.sum()), wrong_trials=round(float(weights.sum()) * 20),
                class_noise=result["class_noise"], probe=result[name])
    acceptance = base_design.gates(scores, focal)
    for key in ("comparisons", "acceptance"):
        acceptance[key]["vs_W0_plus_teaching_spike"] = acceptance[key].pop("vs_legacy_spike")
    acceptance["acceptance"]["positive_nonfocal_gain_vs_all"] = all(gain > 0. for gain in nonfocal.values())
    acceptance["acceptance"]["paired_shuffles_at_most_05_vs_all"] = all(row["tail"] <= .05 for row in paired.values())
    acceptance["qualifies_separate_spike_compatible_probe"] &= (
        acceptance["acceptance"]["positive_nonfocal_gain_vs_all"]
        and acceptance["acceptance"]["paired_shuffles_at_most_05_vs_all"])
    return dict(scores=scores, highest_noise_reciprocal=focal, nonfocal_wrong_Brier_gain=nonfocal,
                paired_pooled_wrong_Brier=paired, **acceptance)


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = base_design.fresh(output)
    pretarget = base_design.fresh(output.with_name(output.stem + "_pretarget.json"))
    ref = base_design.record(registration, digest)
    lock = p.read(p.checked(ref))
    opened = False
    try:
        with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=120), p.threadpool_limits(limits=1):
            p.require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(),
                      "Prospective projection assay changed")
            layer_lock = p.read(p.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known, refs = layer.source_plan(
                layer_lock, lock["trained"])
            p.require(refs == lock["scope"], "Original ownTRAIN group scope changed")
            labels, noise, cells, groups, sources, shuffle = layer.partition(samples, ids, protocol)
            with np.load(p.checked(lock["cues"]), allow_pickle=False) as bank:
                np.testing.assert_array_equal(bank["ids"], ids)
                cues = bank["early_cues"]
            p.require(cues.shape == (560, 2, 400) and cues.dtype == np.float64 and np.isfinite(cues).all()
                      and len(sources) == 112, "Verified paired feature geometry changed")
            x = layer.frozen_conv3(cache, rows, ids, lengths)
            projected = project(cues, teaching_map(lock["teaching_metadata"]))
            blocks = {"potential": projected[:, 0], "spike": projected[:, 1]}
            freeze = p.save_new(pretarget, dict(registration=ref,
                feature_sha256={name: sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                for name, value in dict(W0=x, **blocks).items()},
                groups_sha256=sha256(groups.tobytes()).hexdigest(), shuffles_sha256=sha256(shuffle.tobytes()).hexdigest(),
                targets_opened=False, recorded_at=p.now()))
            opened = True
            target, observations = base_design.early.own_train_targets(metadata["targets"], ids)
            reference = p.read(p.checked(lock["prior"]))
            outcome = summarize(predictions(x, blocks, target[shuffle], labels, cells, groups),
                                labels, cells, groups, noise, target[shuffle])
            layer.reproduce_reference(outcome["scores"]["W0"], known)
            layer.reproduce_reference(outcome["scores"]["W0"], reference["scores"]["W0"])
            for key in reference["highest_noise_reciprocal"]["W0"]:
                np.testing.assert_allclose(outcome["highest_noise_reciprocal"]["W0"][key]["probe"],
                    reference["highest_noise_reciprocal"]["W0"][key]["probe"], atol=1e-12, rtol=0.)
        return p.save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_projection",
            registration=ref, pretarget=freeze, images=len(ids), sources=len(sources), observations=observations,
            exact_W0_reproduced=True, **outcome, native_qualified=False, human_fit_accepted=False,
            ownTRAIN_targets_opened=True, held_outcomes_opened=False, new_native_paths=0,
            process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))
    except Exception as error:
        p.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=ref,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened,
            held_outcomes_opened=False, new_native_paths=0,
            process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register, execute = actions.add_parser("register"), actions.add_parser("run")
    for command in (register, execute):
        command.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(p.save_new(base_design.fresh(args.output), dict(**plan(), recorded_at=p.now())))
    else:
        print(run(args.registration, args.sha256, args.output))
