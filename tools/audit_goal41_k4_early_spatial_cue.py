"""Screen one fixed early spatial-concentration cue against archived K4 ownTRAIN controls."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal41_k4_static_visual_head as prior


SCHEMA = "goal41_K4_early_spatial_cancellation_v1"
CANDIDATE = "W0_Hz_plus_early_spatial_concentration"
PREFIX_BINS = 9
EARLY_TICKS = 3000
INPUT_TICKS = (500, 10500)
STATIC_REPORT_SHA256 = "aff355ec6e5761b54573fb73b9bc2941a32f69437191c8351328bbc6bcabb66f"
STATIC_HEAD_SHA256 = "08f09c402666eb4681519185aa749e01f15ed17183827163fd7beca3258d6c46"


def static_inputs():
    receipt = prior.bind(prior.OUT / "k4_static_visual_head_01.json")
    report = prior.read(prior.archive.bound(receipt, STATIC_REPORT_SHA256))
    evidence = prior.read(prior.checked(report["frozen_visual_head"]))
    registration = prior.read(prior.checked(report["registration"]))
    prior.require(
        report["schema"] == prior.SCHEMA and report["status"] == "ownTRAIN_diagnostic_complete"
        and report["held_outcomes_read"] is False and report["supports_separate_causal_prefix_test"] is False
        and evidence["registration"] == report["registration"] and evidence["targets_opened"] is False
        and evidence["visual_sources_disjoint_from_all_presented"] is True and evidence["visual_rows"] == 8976
        and evidence["solver"]["status"] == "converged" and evidence["head"]["sha256"] == STATIC_HEAD_SHA256
        and registration["model"]["encoding"] == "one correct class +1, other classes -1/3"
        and registration["model"]["fit"] == "signed one-vs-rest Ridge, RMS, no intercept, LSQR"
        and registration["model"]["alpha"] == 100.,
        "Original signed visual score semantics and locked no-refit head required",
    )
    return dict(report=receipt, registration=report["registration"],
                pretarget=report["frozen_visual_head"], head=evidence["head"])


def locked_design(refs, identity, static):
    return dict(
        schema=SCHEMA, status="locked_before_ownTRAIN_target_access",
        inputs=refs, static=static, identity=identity, task=prior.archive.TASK, context="source_0",
        source_files=[prior.bind(path) for path in (Path(__file__), Path(prior.__file__), *prior.SOURCES[1:])],
        features=dict(window_bins=PREFIX_BINS, window_ms=EARLY_TICKS * prior.scope.DT_MS,
                      schedule_ticks=list(INPUT_TICKS), shape=[400, 3, 3], four_features=True,
                      formula="Max across nine signed regional class contributions minus their mean",
                      regional_projection="Sum over channels of first-event counts times signed weight / frozen RMS",
                      sign_check="Reconstruct the original globally summed scores over all 30 bins before scoring",
                      no_refit_or_window_search=True),
        fixed_residual_ridge=prior.probe.RIDGE, fixed_epochs=[list(epoch) for epoch in prior.probe.EPOCHS],
        shuffle_seed=prior.probe.SEED, shuffles=prior.probe.PERMUTATIONS,
        comparator="Exact W0 sensory Hz three epochs and class/noise-only baseline",
        primary="Conditional wrong-option Brier.",
        gates="Pooled and all three inner-group rival gains against W0 and class/noise, candidate shuffle tail "
              "at most .05, pooled difficulty no worse than either comparator, both reciprocal Cup/Pear "
              "conditional losses better than both comparators at .92.",
        targets_opened=False, held_outcomes_allowed=False, new_native_paths=0,
    )


def register(output):
    refs, _, _, identity = prior.registration_inputs()
    return prior.save_new(prior.fresh(output), dict(
        **locked_design(refs, identity, static_inputs()), recorded_at=prior.now()))


def regional_counts(cache, samples, ids):
    rows, manifest_ref = prior.indexed_rows(cache, "test_noisy")
    fields = prior.archive.SOURCE_FIELDS
    prior.require(
        all(all(row[field] == expected[field] for field in fields)
            for row, expected in zip(rows, samples, strict=True)), "Physical and regional stimulus orders differ",
    )
    position = {image_id: i for i, image_id in enumerate(ids)}
    prefix = np.empty((len(ids), 400, 9), dtype=np.uint16)
    full = np.empty_like(prefix)
    seen, receipts = set(), []
    for chunk in cache["chunks"]:
        rows_ref = prior.layer.source_ref(chunk, "rows")
        chunk_rows = prior.read(prior.checked(rows_ref))
        prior.require(len(chunk_rows) == chunk["n"], "Regional chunk row count differs")
        offsets, indices = [], []
        for offset, row in enumerate(chunk_rows):
            index = row["row_index"]
            if row["split"] != "test_noisy" or index not in position:
                continue
            prior.require(
                index not in seen
                and all(row[key] == rows[index][key] for key in (*fields, "input", "canonical_index")),
                "Missing provenance or duplicate ownTRAIN regional row",
            )
            offsets.append(offset)
            indices.append(position[index])
            seen.add(index)
        if not offsets:
            continue
        arrays_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(prior.checked(arrays_ref), allow_pickle=False) as data:
            counts = data["trained__regional_sum"]
            prior.require(counts.shape == (len(chunk_rows), 30, 400, 3, 3) and counts.dtype == np.uint8,
                          "Unexpected W0 first-event geometry")
            selected = counts[offsets].reshape(-1, 30, 400, 9)
            prefix[indices] = selected[:, :PREFIX_BINS].sum(axis=1, dtype=np.uint16)
            full[indices] = selected.sum(axis=1, dtype=np.uint16)
        receipts.append(dict(rows=rows_ref, arrays=arrays_ref, selected=len(indices)))
    prior.require(seen == set(ids) and full.max() <= 25 and np.all(prefix <= full),
                  "Regional event identity, count or coverage differs")
    return prefix, full, manifest_ref, receipts


def project(regional, coefficients):
    return np.einsum("ncr,kcr->nkr", regional, coefficients)


def concentration(regional_scores):
    return regional_scores.max(axis=2) - regional_scores.mean(axis=2)


def build_cue(static, cache, samples, ids, ticks):
    prior.require(tuple(ticks[[0, -1]]) == INPUT_TICKS and len(ticks) == 31
                  and np.all(np.diff(ticks) > 0) and ticks[PREFIX_BINS] - ticks[0] == EARLY_TICKS,
                  "The first nine bins are not exactly 300 ms in the registered sensory window")
    with np.load(prior.archive.bound(static["head"], STATIC_HEAD_SHA256), allow_pickle=False) as head:
        active, rms, weights = (head[key] for key in ("active", "rms", "weights"))
        archived_scores = head["projected_scores"]
        np.testing.assert_array_equal(head["source_0_image_indices"], ids)
    prior.require(active.ndim == 1 and np.issubdtype(active.dtype, np.integer)
                  and len(active) > 0 and np.all(np.diff(active) > 0) and active[0] >= 0 and active[-1] < 3600
                  and rms.shape == active.shape and np.isfinite(rms).all() and np.all(rms > 0.)
                  and weights.shape == (4, len(active)) and np.isfinite(weights).all()
                  and archived_scores.shape == (len(ids), 4) and np.isfinite(archived_scores).all(),
                  "Static signed score coefficients or frozen RMS are invalid")
    coefficients = np.zeros((4, 3600))
    coefficients[:, active] = weights / rms
    coefficients = coefficients.reshape(4, 400, 9)
    prefix, full, rows, chunks = regional_counts(cache, samples, ids)
    reconstructed = project(full, coefficients).sum(axis=2)
    np.testing.assert_allclose(reconstructed, archived_scores, atol=1e-12, rtol=0.)
    zero = concentration(project(np.zeros((1, 400, 9)), coefficients))
    np.testing.assert_array_equal(zero, np.zeros((1, 4)))
    cue = concentration(project(prefix, coefficients))
    prior.require(np.isfinite(cue).all() and np.all(cue >= -1e-14), "Invalid early concentration cue")
    proof = dict(presented_rows=rows, chunks=chunks, schedule_ticks=ticks.tolist(),
                 reconstruction_max_absolute_error=float(np.max(np.abs(reconstructed-archived_scores))),
                 zero_input_reproduced=True, heads_refit=0)
    return cue, proof


def own_train_targets(ref, ids):
    with np.load(prior.checked(ref), allow_pickle=False) as sealed:
        full = sealed["full"]
    prior.require(full.shape == (720, 4) and np.isfinite(full).all() and np.all(full >= 0.),
                  "Invalid sealed ownTRAIN target data")
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
    observations = prior.archive.HUMANS_PER_IMAGE
    raw_counts = full[ids] * (len(ids) * observations)
    counts = np.rint(raw_counts).astype(int)
    np.testing.assert_allclose(raw_counts, counts, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(counts.sum(1), np.full(len(ids), observations))
    return counts / observations, int(counts.sum())


def run(registration, digest, output):
    output = prior.fresh(output)
    pretarget = prior.fresh(output.with_name(output.stem + "_pretarget.json"))
    cue_path = prior.fresh(output.with_name(output.stem + "_cue.npz"))
    receipt = prior.bind(registration)
    lock = prior.read(prior.archive.bound(receipt, digest))
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        with prior.reserve(prior.archive.WORK / "cpu_fit_slots", timeout=90), threadpool_limits(limits=1):
            refs, cache, original, identity = prior.registration_inputs()
            static = static_inputs()
            prior.require({key: value for key, value in lock.items() if key != "recorded_at"}
                          == locked_design(refs, identity, static), "Prospective cue registration changed")
            inspection, protocol = (prior.read(prior.checked(refs[key])) for key in ("visual_inspection", "protocol"))
            evidence, gain, samples, ids, ticks = prior.scope.frozen_inputs(inspection, protocol)
            labels, noise, cells, groups, sources, perm = prior.grouping.partition(samples, ids, protocol)
            widths = np.diff(ticks * prior.scope.DT_MS) / 1000.
            w0_hz = prior.sensory.stage_features(evidence[ids] * gain, widths)
            cue, proof = build_cue(static, cache, samples, ids, ticks)
            with cue_path.open("xb") as stream:
                np.savez_compressed(stream, cue=cue, source_0_image_indices=ids)
            frozen_cue = prior.save_new(pretarget, dict(
                registration=receipt, static_head=static["head"], cue=prior.bind(cue_path), proof=proof,
                ownTRAIN_images=len(ids), ownTRAIN_sources=len(sources),
                targets_opened=False, held_outcomes_read=False, recorded_at=prior.now()))
            targets_opened = True
            target, observations = own_train_targets(refs["targets"], ids)
            stages = {"W0_Hz": w0_hz, CANDIDATE: np.column_stack((w0_hz, cue))}
            reports = {name: prior.probe.evaluate_stage(x, target[perm], labels, cells, groups)
                       for name, x in stages.items()}
            prior.layer.reproduce_reference(reports["W0_Hz"], original)
            foci = {name: prior.focal(x, target, labels, cells, groups, noise) for name, x in stages.items()}
            decisions = prior.gates(
                dict(W0_Hz=reports["W0_Hz"], W0_Hz_plus_static_visual_scores=reports[CANDIDATE]),
                dict(W0_Hz=foci["W0_Hz"], W0_Hz_plus_static_visual_scores=foci[CANDIDATE]),
            )
        return prior.save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=receipt, frozen_cue=frozen_cue,
            ownTRAIN_images=len(ids), ownTRAIN_sources=len(sources), ownTRAIN_observations=observations,
            exact_W0_comparator_reproduced=True, reports=reports, highest_noise_reciprocal=foci, gates=decisions,
            supports_separate_causal_prefix_test=all(decisions.values()), native_connector_qualified=False,
            human_fit_accepted=False, ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=prior.now()))
    except Exception as error:
        prior.save_new(output, dict(
            schema=SCHEMA, status="execution_failed", registration=receipt, error_type=type(error).__name__,
            error=str(error), ownTRAIN_targets_opened=targets_opened, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=prior.now()))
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
