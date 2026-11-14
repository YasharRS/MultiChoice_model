"""Verify and score the staged K3 S1 local-support intervention on the original TRAIN screen."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import build_goal47_regional_s1 as build
from tools import probe_goal47_grouped_spike_signal as probe
from tools.collect_goal47_regional_s1 import ARRAYS, CHANGES, TAIL, ZERO, verify_counts
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.diagnose_goal47_focal_input import integrate, distribution
from tools.goal46_conv3_spatial_worker import array_identity
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, TICKS, WORK, bind, checked, evaluate, rates, read, require, task_inputs
from tools.score_goal46_conv3_spatial import check_published, hash_file
from tools.review_goal47_support_s1 import check_pixel_counts, early_summary
from tools import review_goal47_support_s1 as original


TASK = "3class"
REGISTRATION = "k3_followup_scoring_registration_01.json"
OBSERVED = "k3_support_s1_TRAIN_review_01.json"
EARLY_BINS = 5
POLICY = dict(
    scope="Exactly the prospectively selected 90 K3 source_0 TRAIN screen images, 18 source groups, all five noise levels. "
          "Three original grouped inner blocks; whole-source profiles and 499 permutations match the original probe.",
    physical="Evaluate the fixed support alternative at its registered frozen head, q95, gain and clock. Compare exact "
             "reference and alternative sensory Hz, first five bins and through the exact unique reference decision tick. "
             "For release, neither easy level loses reference sensory true leaders or adds silent rows. Each focal direction "
             "at reference commitment has greater median rival dose and lower median relative target-minus-rival gap.",
    grouped="Repeat the prior matched kernel-ridge residual screen on first-five-bin Conv3 and native input Hz. "
            "Reference features and no-image baselines use the same indices and train folds. A candidate must beat all four "
            "reference comparators pooled, in each source fold, and in the focal Cow-to-Dog conditional-error Brier cell. "
            "Easy accuracy Brier is protected and the previous .025 whole-source permutation threshold is retained.",
    promotion="Only a useful candidate Hz arm with both physical and grouped gates can nominate a new native Wang test. "
              "Passing Conv3 with failing Hz only supports a subsequent shared-connector test. Failure of this encoder "
              "does not establish an upper bound on the visual representation or circuit. No held outcomes or GPU fit.",
)


def register(root, state_path):
    cold_ref = bind(root / "cold_preflight.json")
    cold = read(checked(cold_ref))
    execution_ref = bind(root / "k3_execution_registration_01.json")
    execution = read(checked(execution_ref))
    state_ref = bind(state_path)
    state = read(checked(state_ref))
    active_manifest = bind(state["jobs_manifest"])
    manifest = read(checked(active_manifest))
    jobs = [job for job in manifest["jobs"] if job["tasks"] == [TASK]]
    require(cold["schema"] == "goal47_local_support_s1_preflight_v1" and manifest["stage"] == build.SUPPORT_STAGE
            and execution["cold"] == cold_ref and execution["exact_prepared_full_manifest"] == cold["jobs"]
            and len(jobs) == 2
            and manifest["registration"] == cold["registration"]
            and len({job["kernel_slug"] for job in jobs}) == 2 and sum(job["images"] for job in jobs) == 90
            and all(state["jobs"][job["job"]]["status"] == "COMPLETE" and
                    state["jobs"][job["job"]]["backup_complete"] for job in jobs)
            and not manifest["raw_human_upload"], "Need both complete and preserved exact K3 extraction shards")
    originals = read(checked(cold["jobs"]))["jobs"]
    fixtures = {job["registered_fixture"]["sha256"]: job for job in originals if job["tasks"] == [TASK]}
    require({job["registered_fixture"]["sha256"] for job in jobs} == fixtures.keys(),
            "Both original shard fixtures must be kept")
    for job in jobs:
        saved = state["jobs"][job["job"]]
        proof = saved["official_submission"]
        old = fixtures[job["registered_fixture"]["sha256"]]
        require((saved["ref"], saved["version_number"]) == (job["kernel_slug"], 1)
                and proof["ref"] == saved["ref"] and proof["version"] == 1
                and proof["source_fingerprint"] == saved["source_fingerprint"] == job["planned_source_fingerprint"]
                and proof["is_private"] and proof["enable_gpu"]
                and all(old[key] == job[key] for key in (
                    "registered_fixture", "encoder_sha256", "source_sha256", "vendor_sha256",
                    "expected_checkpoint_sha256", "expected_input_versions")),
                "Exact original input, preparation and private server version required")
    support = read(checked(cold["failure_directed_registration"]))
    pixel_ref = bind(OUT / "local_support_pixel_audit_01.json")
    pixels = read(checked(pixel_ref))
    require(support["encoder"] == cold["sources"]["support_encoder"] == pixels["encoder"]
            and pixels["candidate_registration"] == cold["failure_directed_registration"]
            and pixels["panel"] == cold["registration"] == manifest["registration"] and
            pixels["exact_JPEG_and_independent_mask_replay"] and not pixels["human_outcomes_read"],
            "Need the staged S1 pixel proof for the same JPEGs and encoder")
    return save_new(root / REGISTRATION, dict(schema="goal47_K3_support_score_registration_v1",
        status="registered_before_feature_or_target_scoring", source=bind(__file__), cold=cold_ref,
        execution=execution_ref, terminal_state=state_ref, active_manifest=active_manifest, official_jobs=[job["job"] for job in jobs],
        support_registration=cold["failure_directed_registration"], panel=cold["registration"],
        verified_pixels=pixel_ref, reference_rates=bind(OUT / "rates_3class.json"),
        earlier_probe=bind(OUT / "grouped_spike_signal_probe_01.json"),
        grouped_probe_source=bind(probe.__file__), original_verifier=bind(original.__file__), policy=POLICY, recorded_at=now(),
        candidate_features_scored=False, human_targets_opened=False, held_outcomes_read=False))


def collect(lock, root):
    cold = read(checked(lock["cold"]))
    encoder = cold["sources"]["support_encoder"]
    checked(encoder)
    state, manifest, panel = (read(checked(ref)) for ref in (lock["terminal_state"], lock["active_manifest"], lock["panel"]))
    fixed = read(checked(lock["support_registration"]))["fixed_parameters"]
    require(fixed == dict(window=5, min_gray_contrast=12,
                          minimum_supported_pixels_including_center=4, gray_level=127),
            "Only the locked support mechanism is eligible")
    selected = sorted(panel["tasks"][TASK]["screen_indices"])
    lookup = {index: pos for pos, index in enumerate(selected)}
    pixel_proof = read(checked(lock["verified_pixels"]))
    pixels = read(checked(pixel_proof["tasks"][TASK]["pixels"]))
    originals = {row["index"]: row for row in pixels["rows"] if row["index"] in lookup}
    require(set(originals) == set(lookup), "Missing original JPEGs in the pixel audit")
    arrays = {name: np.empty((len(lookup), *TAIL), dtype=np.uint16) for name in ARRAYS}
    jobs, info, found = [], {}, set()
    zero_identity = array_identity(ZERO.astype(np.uint8).reshape(30, 400, 3, 3))
    for job in manifest["jobs"]:
        if job["job"] not in lock["official_jobs"]:
            continue
        paths, report, fixture, inventory = check_published(job, state, root)
        blank = report["blank_checks"]
        require(report["schema"] == "goal47_local_support_s1_extraction_v1"
                and report["encoder_sha256"] == encoder["sha256"]
                and report["s1_support_and_bin_budgets_preserved"] is False
                and report["downstream_Conv3_is_measured"] is True
                and sorted(row["device"] for row in blank) == list(range(len(report["gpu_devices"])))
                and all(row["reference"] == row["regional"] == zero_identity for row in blank),
                "Missing frozen-worker, support encoder or blank proof")
        registered_rows = {row["index"]: row for row in fixture["rows"]}
        seen, files = set(), set()
        for chunk in report["published_chunks"]:
            name = f"{build.OUTPUT}/{chunk['file']}"
            require(name in paths and name not in files and hash_file(paths[name]) == chunk["sha256"],
                    "Missing, duplicated, or changed Conv3 chunk")
            files.add(name)
            with np.load(paths[name], allow_pickle=False) as bank:
                require(set(bank.files) == {"index", *ARRAYS}, "Unexpected feature arrays")
                indices = bank["index"]
                np.testing.assert_array_equal(indices, [row["index"] for row in chunk["rows"]])
                require(indices.dtype == np.int64 and indices.ndim == 1
                        and len(set(indices.tolist())) == len(indices) and not found.intersection(indices),
                        "Duplicate or malformed image indices")
                values = {key: bank[key] for key in ARRAYS}
            require(all(a.shape == (len(indices), *TAIL) for a in values.values())
                    and set(indices) <= registered_rows.keys() and set(indices) <= lookup.keys(),
                    "Wrong feature chunk scope or shape")
            for pos, row in enumerate(chunk["rows"]):
                index = row["index"]
                expected, original = registered_rows[index], originals[index]
                require(row["jpeg_sha256"] == original["sha256"] == expected["jpeg_sha256"]
                        and row["conv3"] == expected["expected_conv3"], "Original input identity differs")
                check_pixel_counts(original, row, fixed)
                a, b = (values[key][pos] for key in ARRAYS)
                verify_counts(a, expected["expected_conv3"])
                verify_counts(b, row["regional_conv3"])
                delta = row["downstream"]
                require(set(delta) == {*CHANGES, "final_raw_max_abs"} and all(
                    type(delta[key]) is int and 0 <= delta[key] <= 90000 for key in CHANGES)
                    and isfinite(delta["final_raw_max_abs"]) and delta["final_raw_max_abs"] >= 0
                    and bool(delta["final_raw_changes"]) == bool(delta["final_raw_max_abs"])
                    and delta["final_threshold_changes"] <= delta["final_raw_changes"]
                    and int(b.sum()) - int(a.sum()) == delta["full_first_event_added"] - delta["full_first_event_removed"],
                    "Per-image first-event support diagnostic differs")
                for key in ("moved_s1_events", "original_S1_events", "candidate_S1_events"):
                    require(type(row[key]) is int and 0 <= row[key] <= 2*268*268, f"Invalid S1 diagnostic: {key}")
                require(abs(row["candidate_S1_events"] - row["original_S1_events"]) <= row["moved_s1_events"],
                        "Final S1 event-count difference exceeds changed event sites")
                for key, array in values.items():
                    arrays[key][lookup[index]] = array[pos]
                info[index] = dict(index=index, noise=original["noise_level"], label=original["label"],
                    changed_conv3=not np.array_equal(a, b),
                    original_early_conv3_events=int(a[:EARLY_BINS].sum()),
                    support_early_conv3_events=int(b[:EARLY_BINS].sum()),
                    original_conv3_events=int(a.sum()), support_conv3_events=int(b.sum()),
                    **{key: row[key] for key in ("original_S1_events", "candidate_S1_events",
                                                "contrast_pixels", "unsupported_contrast_pixels")})
            seen.update(indices.tolist())
            found.update(indices.tolist())
        require(seen == set(registered_rows)
                and files == {name for name in paths if name.startswith(build.OUTPUT + "/") and name.endswith(".npz")},
                "Expected all verified shard rows and arrays")
        inv = read(checked(inventory))
        jobs.append(dict(ref=job["kernel_slug"], version=1, files=len(paths),
                         bytes=sum(row["downloaded_bytes"] for row in inv["files"]),
                         inventory=inventory, gpus=report["gpu_devices"], worker_wall_seconds=report["wall_seconds"]))
    require(found == set(lookup) and len(jobs) == 2, "Complete K3 screen required")
    output = root / "k3_support_features_01.npz"
    with output.open("xb") as stream:
        np.savez_compressed(stream, index=np.array(selected, dtype=np.int64), **arrays)
    return save_new(root / "k3_support_features_01.json", dict(
        schema="goal47_K3_support_verified_features_v1", status="verified", registration=bind(root / REGISTRATION),
        encoder=encoder, panel=lock["panel"], features=bind(output), jobs=jobs, images=len(selected),
        exact_blank_zero=True, first_events_only=True, no_human_outcomes=True,
        per_image=[info[index] for index in selected], recorded_at=now()))


def focal_doses(dose, labels, noise, include):
    result = {}
    for label, rival in probe.FOCAL[TASK]:
        subset = dose[include & (labels == label) & (noise == .92)]
        total = subset.sum(axis=1)
        gap = np.divide(subset[:, label] - subset[:, rival], total,
                        out=np.zeros_like(total), where=total > 0)
        result[f"{label}_to_{rival}"] = dict(label=label, rival=rival, stimuli=len(subset),
            rival_dose=distribution(subset[:, rival]), relative_gap=distribution(gap),
            rival_strict_leads=int(np.sum((subset[:, rival] == subset.max(axis=1)) &
                                         ((subset == subset.max(axis=1, keepdims=True)).sum(axis=1) == 1))))
    return result


def physical(reference, support, labels, noise, decision_ticks):
    defined = decision_ticks != -1
    end = np.where(defined, decision_ticks, TICKS[-1])
    arms = dict(reference=reference, support=support)
    doses = {name: integrate(hz, TICKS, end) for name, hz in arms.items()}
    at_commit = {name: focal_doses(dose, labels, noise, defined) for name, dose in doses.items()}
    fixed = {name: focal_doses(integrate(hz, TICKS, TICKS[EARLY_BINS]), labels, noise,
                               np.ones(len(labels), dtype=bool)) for name, hz in arms.items()}
    focus = {}
    for pair, row in at_commit["reference"].items():
        candidate = at_commit["support"][pair]
        focus[pair] = candidate["rival_dose"]["median"] > row["rival_dose"]["median"] + probe.EPS and (
            candidate["relative_gap"]["median"] < row["relative_gap"]["median"] - probe.EPS)
    by_noise, easy = {}, {}
    for level in sorted(set(noise)):
        present = noise == level
        by_noise[str(level)] = {}
        for name, hz in arms.items():
            value = doses[name][present]
            lead = (value.argmax(axis=1) == labels[present]) & (
                (value == value.max(axis=1, keepdims=True)).sum(axis=1) == 1)
            early = integrate(hz[present], TICKS, TICKS[EARLY_BINS]).sum(axis=1)
            by_noise[str(level)][name] = dict(stimuli=len(value), true_strict_leads=int(lead.sum()),
                silent_early=int((early == 0).sum()), silent_full=int((hz[present].sum(axis=(1, 2)) == 0).sum()),
                early_total_expected_events=distribution(early))
        if level <= .74:
            r, s = (by_noise[str(level)][name] for name in arms)
            easy[str(level)] = (s["true_strict_leads"] >= r["true_strict_leads"]
                                and s["silent_early"] <= r["silent_early"] and s["silent_full"] <= r["silent_full"])
    return dict(focal_to_reference_commitment=at_commit, focal_first_five_bins=fixed, by_noise=by_noise,
                focal_gates=focus, easy_gates=easy, passes=all(focus.values()) and all(easy.values()))


def one_probe(labels, noise, groups, cells, shuffle, human, features, kind):
    controls = {k: v for k, v in features.items() if k.startswith("reference")}
    candidate = "support_" + kind
    inputs = dict(original_Conv3=controls["reference_Conv3"], reference_Hz=controls["reference_Hz"],
                  mixture_Hz=controls["reference_Hz"], regional_Conv3=features[candidate])
    # The old predictor fits each arm independently, so duplicating the Hz
    # reference retains its comparisons and permutations without changing a fit.
    targets = human[shuffle]
    predictions = probe.predict(targets, inputs, groups, cells, noise)
    np.testing.assert_array_equal(predictions["mixture_Hz"], predictions["reference_Hz"])
    results = probe.evaluate(TASK, labels, noise, groups, targets, predictions)
    for scope in [*results["scopes"].values(), *results["focal"]]:
        for field in ("wrong_option_Brier", "accuracy_Brier"):
            if field in scope:
                scope[field][candidate] = scope[field].pop("regional_Conv3")
                del scope[field]["mixture_Hz"]
    results["conditional_gain_vs_best_reference"] = results.pop("regional_vs_best_comparator_gain")
    results["qualified_grouped_probe"] = results.pop("supports_connector_followup")
    return results


def score(lock, root):
    feature_ref = bind(root / "k3_support_features_01.json")
    receipt = read(checked(feature_ref))
    require(receipt["status"] == "verified" and receipt["registration"] == bind(root / REGISTRATION),
            "Only independently verified paired features can be scored")
    panel = read(checked(lock["panel"]))
    protocol = read(checked(panel["protocol"]))
    config = task_inputs(TASK, checked(lock["panel"]))
    indices, rows, labels, noise, cells, groups, shuffle, _ = probe.arrays(TASK, panel, lock["reference_rates"])
    reference_receipt = read(checked(lock["reference_rates"]))
    with np.load(checked(receipt["features"]), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["index"], indices)
        counts = {key: archive[key] for key in ARRAYS}
    with np.load(checked(reference_receipt["rates"]), allow_pickle=False) as archive:
        subset = np.searchsorted(archive["index"], indices)
        np.testing.assert_array_equal(archive["index"][subset], indices)
        reference_hz = archive["reference_hz"][subset]

    def convert(array):
        return rates(evaluate(config["model"], array), config["gain"], config["contrast"])

    base, support = (counts[key] for key in ARRAYS)
    np.testing.assert_allclose(convert(base), reference_hz, atol=1e-9, rtol=0.)
    require(not convert(ZERO[None]).any(), "Exact blank generated additional drive")
    support_hz = convert(support)
    truncated = support.copy()
    truncated[:, EARLY_BINS:] = 0
    np.testing.assert_array_equal(convert(truncated)[:, :EARLY_BINS], support_hz[:, :EARLY_BINS])
    decisions = {row["index"]: row["reference_decision_tick"] for row in reference_receipt["per_image_timing"]}
    ticks = np.array([-1 if decisions[index] is None else decisions[index] for index in indices])
    drive = physical(reference_hz, support_hz, labels, noise, ticks)
    early = dict(reference_Hz=early_summary(reference_hz), support_Hz=early_summary(support_hz),
                 reference_Conv3=early_summary(np.cumsum(base[:, :EARLY_BINS], axis=1, dtype=np.float64)).reshape(len(indices), -1),
                 support_Conv3=early_summary(np.cumsum(support[:, :EARLY_BINS], axis=1, dtype=np.float64)).reshape(len(indices), -1))
    hz_path = root / "k3_support_rates_01.npz"
    with hz_path.open("xb") as stream:
        np.savez_compressed(stream, index=indices, tick_edges=TICKS, reference_hz=reference_hz, support_hz=support_hz, **early)
    frozen = save_new(root / "k3_support_TRAIN_pretarget_01.json", dict(
        schema="goal47_K3_support_pretarget_v1", registration=bind(root / REGISTRATION),
        features=feature_ref, verified_rates=bind(hz_path), panel=lock["panel"], physics=drive,
        blank_exact_zero=True, causality_prefix_replayed=True, human_outcomes_read=False, recorded_at=now()))
    human = probe.fractions(TASK, protocol, rows)
    studies = {kind: one_probe(labels, noise, groups, cells, shuffle, human, early, kind) for kind in ("Conv3", "Hz")}
    return dict(pretarget=frozen, rates=bind(hz_path), physical=drive, grouped=studies, observations=len(indices)*20,
                native_pilot_eligible=drive["passes"] and studies["Hz"]["qualified_grouped_probe"],
                shared_connector_followup_supported=(studies["Conv3"]["qualified_grouped_probe"] and
                                                     not studies["Hz"]["qualified_grouped_probe"]))


def run(root, mode, state_path):
    root = root.resolve()
    require(root.parent == (WORK/"kaggle_parallel_vision").resolve() and root.name.startswith(build.SUPPORT_PREFIX),
            "Use the registered immutable support run")
    if mode == "register":
        return register(root, state_path.resolve())
    start, cpu = perf_counter(), process_time()
    ref = bind(root / REGISTRATION)
    lock = read(checked(ref))
    require(lock["source"] == bind(__file__) and lock["policy"] == POLICY
            and lock["grouped_probe_source"] == bind(probe.__file__)
            and lock["original_verifier"] == bind(original.__file__), "Use the sealed analysis policy")
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        if mode == "collect":
            return collect(lock, root)
        result = score(lock, root)
    return save_new(root / OBSERVED, dict(schema="goal47_K3_support_TRAIN_review_v1", task=TASK,
        status="verified_ownTRAIN_diagnostic", registration=ref, **result,
        held_outcomes_read=False, raw_human_data_uploaded=False, native_paths_added=0, fit_accepted=False,
        cpu_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "collect", "score"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    print(run(args.run, args.mode, args.state))
