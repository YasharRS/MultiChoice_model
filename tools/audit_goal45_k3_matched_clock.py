"""Localize an early difficulty association across matched archived K3 stages."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k3_centroid_difficulty as centroid
from tools import goal39_k3_archive as native
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


PLAN = centroid.OUT / "K3_matched_early_clock_registration_01.json"
RESULT = centroid.OUT / "K3_matched_early_clock_01.json"
CENTROID_SHA = "18fbc7f470ace80b9d7d72e73f49fcae2bad2cc301ccac36da93ff3e17810563"
STAGES = ("Conv3_centroid_gap", "connector_Hz_gap", "Wang_count_gap")


def specification():
    reference = bind(centroid.REPORT)
    require(reference["sha256"] == CENTROID_SHA, "Original centroid report required")
    prior = read(checked(reference))
    require(not prior["outer_held_outcomes_opened"] and not prior["qualifies_for_separate_physical_proposal"],
            "Use the original group-failing, ownTRAIN-only centroid report")
    return dict(
        schema="goal45_K3_matched_early_clock_v1", source=bind(__file__), centroid=reference,
        centroid_registration=prior["registration"], pretarget=prior["pretarget"],
        helpers=[bind(centroid.__file__), bind(native.__file__)],
        native_proof=dict(path=str(native.ARCHIVE_REGISTRATION), sha256=native.ARCHIVE_REGISTRATION_SHA256),
        stages=list(STAGES), prefix_complete_bins=centroid.BINS, images=420, human_choices=8400,
        scope="Original t11 source_0 ownTRAIN only. Use the original three complementary source groups, "
        "one locked 233.3 ms post-onset clock and one scalar per stage. Raw visual cue uses centroid cosine "
        "gap; connector and Wang use integrated top-minus-runner divided by total sensory Hz-dose or "
        "archived selective spike count. Future bins, true class and nominal noise are excluded from cues.",
        objective="Same fractional human accuracy target, matched class/noise TRAIN centering and fixed ridge. "
        "Use the same 499 whole-source within-stratum profile shuffles. Holm adjustment on the two fresh stage "
        "tests; prior Conv3 result replayed as an anchor. Class and noise enter diagnostic controls only.",
        interpretation="Different cues and stochastic single-repeat counts are a matched association comparison, "
        "not a proof of information loss or a fitting/dispatch gate. t11 already used ownTRAIN outcomes. "
        "No change to schedules, choices, observer, fit eligibility, held splits or protected identity.",
    )


def relative_gap(values):
    require(values.ndim == 2 and np.isfinite(values).all() and (values >= 0.).all(), "Invalid option masses")
    ranked = np.sort(values, axis=-1)
    mass = values.sum(1)
    return np.divide(ranked[:, -1] - ranked[:, -2], mass, out=np.zeros_like(mass, dtype=float), where=mass > 0.)


def matched_cues(lock, ids):
    data = native.load()
    np.testing.assert_array_equal(data["ids"], ids)
    positions = {int(index): position for position, index in enumerate(ids)}
    lengths = data["lengths"][:centroid.BINS]
    width_ms = 1000. * float(lengths.sum())
    np.testing.assert_allclose(width_ms, 233.3, atol=1e-10, rtol=0.)
    onset = round(native.ONSET_MS / native.DT_MS)
    end = onset + round(width_ms / native.DT_MS)
    expected = data["provenance"]["artifact_files"]
    groups = native.rows_by_batch(checked(data["provenance"]["t11_endpoints"]), set(positions))
    counts = np.full((len(ids), 3), -1, dtype=np.int64)
    physical = np.full((len(ids), 3), np.nan)
    for batch, rows in sorted(groups.items()):
        proof = expected[f"human_outputs/batches/batch_{batch:04d}/activity.npz"]
        with np.load(checked(proof), allow_pickle=False) as saved:
            slots = [row["slot"] for row in rows]
            values = saved["pool_counts"][slots, :, onset:end]
            require(values.shape == (len(slots), 3, end-onset) and values.dtype.kind in "ui",
                    "Exact R0 prefix counts required")
            places = [positions[row["index"]] for row in rows]
            counts[places] = values.sum(-1, dtype=np.int64)
            physical[places] = np.einsum("ntk,t->nk", saved["input_evidence"][slots, :centroid.BINS] *
                                         float(saved["gain_hz"]), lengths)
    require((counts >= 0).all(), "Missing exact physical prefix")
    np.testing.assert_allclose(physical, np.einsum("ntk,t->nk", data["rates"][:, :centroid.BINS], lengths),
                               atol=1e-12, rtol=1e-14)
    require(data["provenance"]["archived_registration"] == lock["native_proof"], "R0 identity changed")
    return relative_gap(physical), relative_gap(counts), dict(
        simulated_R0_archive=data["provenance"]["archived_inventory"], raw_batches=len(groups),
        prefix_ms=width_ms, onset_tick=onset, end_tick_exclusive=end,
        silent_connector=int((physical.sum(1) == 0.).sum()), silent_Wang=int((counts.sum(1) == 0).sum())), data


def run(digest):
    cpu, wall = process_time(), perf_counter()
    registration = bind(PLAN)
    lock = read(checked(registration))
    require(registration["sha256"] == digest and not RESULT.exists() and
            {k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Use the frozen screen")
    prior = read(checked(lock["centroid"]))
    visual_lock = read(checked(lock["centroid_registration"]))
    with reserve(centroid.owned.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        (raw, labels, noise, cells, inner, shuffles, ids, folds), _, _ = centroid.prepare(visual_lock)
        original_pretarget = read(checked(lock["pretarget"]))
        for name, array in dict(cue=raw, ids=ids, labels=labels, noise=noise, inner=inner, shuffles=shuffles).items():
            require(centroid.owned.seal_array(array) == original_pretarget["arrays"][name], "Pretarget array changed")
        connector, wang, proof, data = matched_cues(lock, ids)
        np.testing.assert_array_equal(data["inner"], inner)
        human = centroid.owned.own_train_targets(visual_lock["inputs"]["behavior"]["sealed_ownTRAIN_counts"],
                                                 ids, inner, folds)
        y = human[np.arange(len(ids)), labels][shuffles]
        scopes = dict(pooled=np.ones(len(ids), dtype=bool), easy_68=noise == .68, easy_74=noise == .74,
                      high=noise >= .86, **{f"source_group_{g}": inner == g for g in range(3)})
        stages = {}
        for name, cue in zip(STAGES, (raw, connector, wang), strict=True):
            prediction, control, *_ = centroid.fit(cue, y, cells, inner, noise)
            err, base = (prediction-y)**2, (control-y)**2
            gain = (base-err).mean(1)
            loss = {part: dict(candidate=float(err[0, mask].mean()), class_noise=float(base[0, mask].mean()))
                    for part, mask in scopes.items()}
            stages[name] = dict(scores=loss, pooled_gain=float(gain[0]),
                                permutation_tail=float((1 + (gain[1:] >= gain[0]).sum()) / len(gain)),
                                all_groups_and_easy_nonworse=all(loss[part]["candidate"] <= loss[part]["class_noise"]
                                    for part in scopes if part.startswith(("source_group", "easy"))))
    anchor = stages[STAGES[0]]
    for part, pair in anchor["scores"].items():
        np.testing.assert_allclose([pair["candidate"], pair["class_noise"]],
                                   [prior["scores"][part]["conditional_cue"], prior["scores"][part]["class_noise"]],
                                   rtol=0., atol=1e-13)
    np.testing.assert_allclose(anchor["permutation_tail"], prior["permutation_tail"], atol=1e-13, rtol=0.)
    highest = 0.
    for index, row in enumerate(sorted((stages[name] for name in STAGES[1:]), key=lambda v: v["permutation_tail"])):
        highest = max(highest, min(1., (2-index)*row["permutation_tail"]))
        row["holm_p"] = highest
    result = dict(schema="goal45_K3_matched_early_clock_result_v1", registration=registration, proof=proof,
                  stages=stages, images=len(ids), human_choices=8400, held_outcomes_read=False,
                  raw_human_rows_opened=False, new_native_paths=0, candidate_fit=False, human_fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    save_new(RESULT, result)
    return dict(report=bind(RESULT), summary={name: {key: row[key] for key in
        ("pooled_gain", "permutation_tail", "all_groups_and_easy_nonworse")} for name, row in stages.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("register")
    commands.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(save_new(PLAN, dict(**specification(), recorded_at=now())) if args.action == "register" else run(args.sha256))
