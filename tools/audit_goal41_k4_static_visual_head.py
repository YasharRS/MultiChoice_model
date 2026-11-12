"""Test independent visual-label evidence for missing K4 alternatives using only human ownTRAIN."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal40_k4_conv2_layer_signal as layer
from tools import audit_goal40_k4_global_sensory_signal as grouping
from tools import audit_goal40_k4_reservoir_input_scope as scope
from tools import audit_goal40_k4_signed_rectification as sensory
from tools import goal39_k4_archive as archive
from tools import probe_layer_information as visual
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal41_K4_static_visual_label_rival_cue_v1"
OUT = archive.WORK / "pooled_human_fit_20261112_v41"
ALPHA = 100.
FILES = {
    "prior_sensory_probe": (probe.OUT / "image_choice_localization_01.json",
                           "4a4559c00dca368190b6cb34f3cf6180bc7604449d4df006f8d6c8b3c19a95e1"),
    "focal_native_rivals": (OUT / "k4_focal_native_rivals_01.json",
                           "dcecdd20c6563c67ef29857c1512b633a801c7dd38435ec22722bdab6af40341"),
    "visual_inspection": scope.FILES["visual_inspection"],
}
SOURCES = (Path(__file__), *(Path(module.__file__) for module in (
    probe, layer, grouping, scope, sensory, archive, visual)))


def fresh(output):
    path = Path(output).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal41 output")
    return path


def registration_inputs():
    refs = {key: bind(path) for key, (path, _) in FILES.items()}
    require(all(refs[key]["sha256"] == digest for key, (_, digest) in FILES.items()),
            "Original grouped scorer, W0 sensory input or native focal diagnostic changed")
    prior = read(checked(refs["prior_sensory_probe"]))
    original = read(checked(prior["registration"]))
    require(prior["status"] == "ownTRAIN_image_association_complete" and prior["held_outcomes_read"] is False
            and original["fixed_ridge"] == probe.RIDGE and original["permutations"] == probe.PERMUTATIONS
            and original["adapters"][archive.TASK] == bind(archive.__file__),
            "Original ownTRAIN grouped scorer required")
    provenance = prior["tasks"][archive.TASK]["provenance"]
    require(provenance["source_inspection"] == refs["visual_inspection"]
            and provenance["train_signature"] == archive.TRAIN_SIGNATURE
            and provenance["protocol"]["sha256"] == archive.PROTOCOL_SHA256,
            "Exact source_0 ownTRAIN and W0 provenance required")
    refs.update((key, provenance[key]) for key in ("protocol", "spike_cache_proof", "targets"))
    cache = read(checked(refs["spike_cache_proof"]))
    identity = cache["cases"]["trained"]
    require(cache["status"] == "verified" and cache["source_split_disjoint"] is True
            and cache["human_data_used"] is False and cache["all_original_TEST_pixels_and_features_match"] is True
            and identity == provenance["identity"] and identity["checkpoint_sha256"] == archive.CHECKPOINT_SHA256,
            "Exact frozen W0 first-event regional cache required")
    return refs, cache, prior["tasks"][archive.TASK]["stages"]["sensory_Hz"], identity


def register(output):
    start = process_time()
    refs, _, _, identity = registration_inputs()
    return save_new(fresh(output), dict(
        schema=SCHEMA, status="locked_before_ownTRAIN_target_access", inputs=refs,
        source_files=[bind(path) for path in SOURCES], task=archive.TASK, context="source_0", identity=identity,
        model=dict(training_split="train_augmented", training_targets="visual class labels",
                   geometry=[30, 400, 3, 3], temporal_reduction="exact sum over first events in all 30 bins",
                   features=3600, scores=4, alpha=ALPHA, fit="signed one-vs-rest Ridge, RMS, no intercept, LSQR",
                   encoding="one correct class +1, other classes -1/3"),
        comparator="Exact W0 sensory Hz three epochs; add one group of four unrectified visual-label scores.",
        human_scope="Original source_0 ownTRAIN only. Check visual-training sources are disjoint from every presented "
                    "source before fitting. Freeze weights and scores before opening sealed ownTRAIN counts.",
        fixed_residual_ridge=probe.RIDGE, fixed_epochs=probe.EPOCHS, shuffle_seed=probe.SEED,
        shuffles=probe.PERMUTATIONS, primary="Conditional wrong-option Brier.",
        gates="Positive pooled and all three inner-group rival gains against W0 and class/noise, candidate shuffle "
              "tail at most .05, pooled difficulty no worse against either comparator, and both reciprocal Cup/Pear "
              "conditional losses better than W0 and class/noise at .92.",
        interpretation="Full-window scores diagnose cue availability. Any pass needs a separately locked causal "
                       "prefix check before developing a physical connector.",
        targets_opened=False, held_outcomes_allowed=False, new_native_paths=0,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def indexed_rows(cache, split):
    meta = cache["splits"][split]
    ref = dict(path=meta["samples_path"], sha256=meta["samples_sha256"])
    rows = read(checked(ref))
    require(len(rows) == meta["n"] and all(row["split"] == split and row["row_index"] == i
                                          for i, row in enumerate(rows)),
            f"Frozen {split} row manifest differs")
    return rows, ref


def totals(cache, visual_rows, presented_rows, train_ids):
    visual_sources = defaultdict(list)
    for row in visual_rows:
        require(row["input"]["kind"] == "generated_visual_TRAIN"
                and row["input"]["source_id"] == row["source_id"], "Wrong visual-training image origin")
        visual_sources[row["source_id"]].append(row)
    require(not set(visual_sources) & {row["source_id"] for row in presented_rows}
            and len(visual_sources) == 1496
            and all(len(rows) == 6 and len({row["label"] for row in rows}) == 1
                    and {row["noise_level"] for row in rows} == {0., *archive.LEVELS}
                    for rows in visual_sources.values()),
            "Incomplete visual source coverage or overlap with human-presented sources")
    selected = {"train_augmented": set(range(len(visual_rows))), "test_noisy": set(train_ids)}
    expected = {"train_augmented": visual_rows, "test_noisy": presented_rows}
    blocks = {split: [] for split in selected}
    block_ids = {split: [] for split in selected}
    receipts = []
    for chunk in cache["chunks"]:
        row_ref = layer.source_ref(chunk, "rows")
        rows = read(checked(row_ref))
        require(len(rows) == chunk["n"], "Regional chunk row count differs")
        chosen = defaultdict(list)
        for offset, row in enumerate(rows):
            split, index = row["split"], row["row_index"]
            if index not in selected.get(split, ()):
                continue
            target = expected[split][index]
            require(all(row[key] == target[key] for key in (*archive.SOURCE_FIELDS, "input", "canonical_index")),
                    "Raw regional row does not match the verified image metadata")
            chosen[split].append((offset, index))
        if not chosen:
            continue
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(array_ref), allow_pickle=False) as data:
            values = data["trained__regional_sum"]
            require(values.shape == (len(rows), 30, 400, 3, 3) and values.dtype == np.uint8,
                    "Unexpected W0 first-event geometry")
            for split, pairs in chosen.items():
                offsets, indices = zip(*pairs, strict=True)
                cumulative = values[np.array(offsets)].sum(axis=1, dtype=np.uint16)
                require(cumulative.max() <= 25, "A spatial neuron was counted more than once")
                blocks[split].append(sparse.csr_matrix(cumulative.reshape(-1, 3600)))
                block_ids[split].extend(indices)
        receipts.append(dict(rows=row_ref, arrays=array_ref, selected={s: len(p) for s, p in chosen.items()}))
    for split, indices in block_ids.items():
        require(len(indices) == len(selected[split]) and set(indices) == selected[split],
                "Missing or repeated regional rows")
    matrices = {split: sparse.vstack(chunks, format="csr")[np.argsort(block_ids[split])]
                for split, chunks in blocks.items()}
    return matrices, len(visual_sources), receipts


def focal(features, target, labels, cells, groups, noise):
    model, control = np.empty_like(target), np.empty_like(target)
    for train, valid, baseline, operator in probe.prediction_operators(features, labels, cells, groups):
        control[valid] = baseline @ target[train]
        model[valid] = probe.probabilities((operator @ target[train])[None], control[valid][None])[0]
    results = {}
    for true, rival in ((2, 3), (3, 2)):
        mask = (labels == true) & (noise == .92)
        wrong = 1. - target[mask, true]
        share = np.divide(target[mask, rival], wrong, out=np.zeros_like(wrong), where=wrong > 1e-12)
        require(wrong.sum() > 0., "No ownTRAIN wrong responses in a locked reciprocal cell")
        scores = {}
        for name, predicted in (("class_noise", control[mask]), ("probe", model[mask])):
            modeled_wrong = 1. - predicted[:, true]
            predicted_share = np.divide(predicted[:, rival], modeled_wrong, out=np.full_like(wrong, 1./3.),
                                        where=modeled_wrong > 1e-12)
            scores[name] = float(np.average((predicted_share-share)**2, weights=wrong))
        results[f"{archive.CLASSES[true]}_to_{archive.CLASSES[rival]}"] = dict(
            images=int(mask.sum()), wrong_trials=round(float(wrong.sum()) * archive.HUMANS_PER_IMAGE), **scores)
    return results


def gates(reports, foci):
    w0, candidate = reports["W0_Hz"], reports["W0_Hz_plus_static_visual_scores"]
    old, new = w0["wrong_alternative"], candidate["wrong_alternative"]
    difficulty_old, difficulty_new = w0["difficulty"], candidate["difficulty"]
    old_focal, new_focal = foci["W0_Hz"], foci["W0_Hz_plus_static_visual_scores"]
    return dict(
        pooled_wrong_gain_vs_both=new["probe_loss"] < min(new["baseline_loss"], old["probe_loss"]),
        all_groups_wrong_gain_vs_both=all(current > max(0., previous)
                                           for current, previous in zip(new["fold_gains"], old["fold_gains"], strict=True)),
        permutation_tail_at_most_05=new["permutation_tail_fraction"] <= .05,
        pooled_difficulty_nonworse_vs_both=(difficulty_new["probe_loss"]
                                          <= min(difficulty_old["probe_loss"], difficulty_new["baseline_loss"]) + 1e-12),
        both_reciprocal_focal_cells_improve_vs_both=all(
            row["probe"] < min(row["class_noise"], old_focal[key]["probe"]) for key, row in new_focal.items()))


def run(registration, digest, output):
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem + "_pretarget.json"))
    weights_path = fresh(output.with_name(output.stem + "_head.npz"))
    receipt = bind(registration)
    lock = read(archive.bound(receipt, digest))
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        with reserve(archive.WORK / "cpu_fit_slots", timeout=90), threadpool_limits(limits=1):
            refs, cache, original, identity = registration_inputs()
            require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_ownTRAIN_target_access"
                    and lock["source_files"] == [bind(path) for path in SOURCES] and lock["inputs"] == refs
                    and lock["identity"] == identity and lock["model"]["alpha"] == ALPHA
                    and lock["held_outcomes_allowed"] is lock["targets_opened"] is False,
                    "Use exact prospective visual-label head registration")
            inspection, protocol = (read(checked(refs[key])) for key in ("visual_inspection", "protocol"))
            evidence, gain, samples, ids, ticks = scope.frozen_inputs(inspection, protocol)
            widths = np.diff(ticks * scope.DT_MS) / 1000.
            w0_hz = sensory.stage_features(evidence[ids] * gain, widths)
            labels, noise, cells, groups, sources, perm = grouping.partition(samples, ids, protocol)
            visual_rows, visual_ref = indexed_rows(cache, "train_augmented")
            presented_rows, presented_ref = indexed_rows(cache, "test_noisy")
            require(all(all(row[key] == expected[key] for key in archive.SOURCE_FIELDS)
                        for row, expected in zip(presented_rows, samples, strict=True)),
                    "Regional caches and physical W0 image order differ")
            matrices, visual_sources, chunks = totals(cache, visual_rows, presented_rows, ids)
            visual_labels = np.array([row["label"] for row in visual_rows])
            require(Counter(visual_labels) == {k: 2244 for k in range(4)}, "Imbalanced visual-label source counts")
            scores, solver, model = visual.predict_ridge(matrices["train_augmented"], visual_labels,
                                                        matrices["test_noisy"], 4, alpha=ALPHA)
            require(scores.shape == (560, 4) and np.isfinite(scores).all()
                    and solver["status"] == "converged", "Invalid static visual-label scores")
            with weights_path.open("xb") as stream:
                np.savez_compressed(stream, **model, projected_scores=scores, source_0_image_indices=ids)
            evidence_lock = save_new(pretarget, dict(
                registration=receipt, head=bind(weights_path), visual_sample_rows=visual_ref,
                presented_sample_rows=presented_ref, rehashed_selected_chunks=chunks, visual_rows=len(visual_rows),
                visual_sources=visual_sources, visual_sources_disjoint_from_all_presented=True,
                human_ownTRAIN_images=len(ids), human_ownTRAIN_sources=len(sources), solver=solver,
                targets_opened=False, held_outcomes_read=False, recorded_at=now()))
            targets_opened = True
            with np.load(checked(refs["targets"]), allow_pickle=False) as sealed:
                full = sealed["full"]
            require(full.shape == (720, 4) and np.isfinite(full).all() and np.all(full >= 0.),
                    "Invalid sealed ownTRAIN target data")
            np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
            raw_counts = full[ids] * (len(ids) * archive.HUMANS_PER_IMAGE)
            counts = np.rint(raw_counts).astype(int)
            np.testing.assert_allclose(raw_counts, counts, atol=1e-12, rtol=0.)
            np.testing.assert_array_equal(counts.sum(1), np.full(len(ids), archive.HUMANS_PER_IMAGE))
            target = counts / archive.HUMANS_PER_IMAGE
            stages = {"W0_Hz": w0_hz, "W0_Hz_plus_static_visual_scores": np.column_stack((w0_hz, scores))}
            reports = {name: probe.evaluate_stage(x, target[perm], labels, cells, groups) for name, x in stages.items()}
            layer.reproduce_reference(reports["W0_Hz"], original)
            foci = {name: focal(x, target, labels, cells, groups, noise) for name, x in stages.items()}
            decisions = gates(reports, foci)
        return save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=receipt, frozen_visual_head=evidence_lock,
            exact_W0_comparator_reproduced=True, ownTRAIN_images=len(ids), ownTRAIN_sources=len(sources),
            ownTRAIN_observations=int(counts.sum()), reports=reports, highest_noise_reciprocal=foci, gates=decisions,
            supports_separate_causal_prefix_test=all(decisions.values()), native_connector_qualified=False,
            human_fit_accepted=False, ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=receipt,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, new_native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register").add_argument("--output", type=Path, required=True)
    score = sub.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
