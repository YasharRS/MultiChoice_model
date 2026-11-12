"""Compare two existing raw Conv3 cases to the protected case on K3 ownTRAIN."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

# The original scorer fixes thread limits before importing NumPy.
from tools import audit_goal42_k3_conv2_increment as prior

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


PREDECESSOR = prior.OUT / "k3_conv2_increment_01.json"
PREDECESSOR_SHA = "f58e1c6fa9c4bc6d8a730850fdc064a086f32008ab63600317ee502ce6f9a8a6"
SCHEMA = "goal42_K3_archived_Conv3_case_comparison_v1"
CANDIDATES = ("original", "physical_initial")
CASES = (*CANDIDATES, "trained")
CONTROLS = ("trained", "class_noise")
DESIGN = dict(
    scope="Original protocol_01 source_0 ownTRAIN: 420 JPEG-matched images from 84 sources, 8400 responses, 15 equal cells.",
    primary="Paired gain in wrong-response-weighted conditional wrong-alternative Brier versus trained raw Conv3.",
    representations="Two exact cached raw Conv3 cases, original and physical_initial, each compared to trained and the identical class/noise baseline. Use the same 3×3 regions and fixed cumulative first-event epochs.",
    inference="Refit identical dimension-normalized inner-TRAIN kernels with ridge1. Hold out each original inner source group. All five noises of each source travel together in 499 identical seed0 target shuffles within class and inner fold. Holm-adjust the two paired primary tails.",
    protection="Pooled and all three fold rival gains over both controls; adjusted primary tail <= .05; pooled difficulty and each easy noise's pooled difficulty and rival losses nonworse than both controls; Cow92 wrong-rival Brier and conditional dog error improve against both.",
    interpretation="Frozen-case comparison. Cases can differ in thresholds and checkpoint identity. No learning-family effect, new feature extraction, connector fit, Wang result, outer-held score or promotion follows from this assay.",
)


def lock_payload():
    old_ref = prior.fixed(PREDECESSOR, PREDECESSOR_SHA)
    old = read(old_ref["path"])
    archived = read(checked(old["registration"]))
    require(old["status"] == "diagnostic_complete" and not old["supports_separate_registered_pilot"]
            and not old["held_outcomes_opened"] and archived["schema"] == prior.SCHEMA,
            "Exact closed Conv2 assay required")
    for reference in archived["sources"]:
        checked(reference)
    refs = archived["input_proofs"]
    require(refs == prior.inputs(), "Archived scope or inputs changed")
    cache = read(checked(refs["frozen_raw_Conv3"]))
    cases = cache["cases"]
    require(set(cases) == set(CASES) and cache["status"] == "verified" and not cache["human_data_used"]
            and cases["trained"]["checkpoint_sha256"] == prior.CHECKPOINT
            and all(cases[name]["task"] == prior.TASK for name in CASES),
            "All three original frozen cases are required")
    return dict(schema=SCHEMA, status="locked_before_ownTRAIN_targets", source=bind(__file__),
                prior_assay=old_ref, prior_registration=old["registration"], previous_feature_freeze=old["feature_freeze"],
                input_proofs=refs, frozen_identities=cases, design=DESIGN, epochs=prior.EPOCHS,
                task=prior.TASK, context=prior.CONTEXT, ownTRAIN_signature=prior.archive.protected.SIGNATURE,
                previous_actual_process_seconds=old["process_seconds"], held_outcomes_allowed=False,
                targets_opened=False, native_paths=0, new_extractions=0)


def register(output):
    return save_new(prior.fresh(output), dict(**lock_payload(), recorded_at=now()))


def cached_features(cache_ref, samples, ids, lengths):
    cache = read(checked(cache_ref))
    indexed = cache["splits"]["test_noisy"]
    row_proof = dict(path=indexed["samples_path"], sha256=indexed["samples_sha256"])
    frozen = read(checked(row_proof))
    require(len(frozen) == indexed["n"] == len(samples) == 540, "Original presented JPEG order changed")
    positions = {int(index): pos for pos, index in enumerate(ids)}
    shape = (len(ids), len(prior.EPOCHS) * prior.CHANNELS * 9)
    features = {case: np.empty(shape, dtype=np.float64) for case in CASES}
    seen, receipts = set(), []
    for chunk in cache["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        found = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                 if row["split"] == "test_noisy" and row["row_index"] in positions]
        if not found:
            continue
        require(len(rows) == chunk["n"], "Archived Conv3 chunk has different rows")
        for offset, index in found:
            require(index not in seen and all(rows[offset][key] == frozen[index][key] == samples[index][key]
                                              for key in prior.FIELDS)
                    and rows[offset]["canonical_index"] == frozen[index]["canonical_index"]
                    and rows[offset]["input"] == frozen[index]["input"]
                    and frozen[index]["input"]["kind"] == "original_TEST_file", "Mismatched or duplicated original JPEG")
            seen.add(index)
        artifact = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        offsets, selected = zip(*found, strict=True)
        with np.load(checked(artifact), allow_pickle=False) as values:
            for case in CASES:
                raw = values[case + "__regional_sum"]
                require(raw.shape == (len(rows), 30, prior.CHANNELS, 3, 3) and raw.dtype == np.uint8,
                        "A frozen case has different archived first-event geometry")
                selected_events = raw[list(offsets)]
                counts = sparse.csr_matrix(selected_events.reshape(-1, prior.CHANNELS * 9), dtype=np.float64)
                features[case][[positions[index] for index in selected]] = prior.regional.raw_epochs(
                    counts, np.arange(len(selected)), lengths)
        receipts.append(dict(rows=rows_ref, artifact=artifact, image_count=len(selected)))
    require(seen == set(positions) and all(np.isfinite(value).all() for value in features.values()),
            "Archived case coverage is incomplete")
    return features, dict(stimuli=row_proof, chunks=receipts, exact_JPEG_matches=len(seen))


def crossfit(features, y, label, cells, inner):
    prediction = {case: np.empty_like(y) for case in (*CASES, "class_noise")}
    for case, x in features.items():
        for train, valid, baseline, operator in prior.probe.prediction_operators(x, label, cells, inner):
            prior_y = baseline @ y[:, train]
            prediction["class_noise"][:, valid] = prior_y
            prediction[case][:, valid] = prior.probe.probabilities(operator @ y[:, train], prior_y)
    return prediction


def holm(pvalues):
    adjusted = {}
    previous = 0.
    for order, (name, pvalue) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        previous = max(previous, min(1., (len(pvalues) - order) * pvalue))
        adjusted[name] = previous
    return adjusted


def score(prediction, y, label, noise, inner):
    focal = (label == 0) & (noise == .92)
    losses = {case: prior.probe.losses(p, y, label) for case, p in prediction.items()}
    wrong = losses["trained"][2]
    require(np.all(wrong.sum(axis=1) > 0.) and wrong[0, focal].sum() > 0., "Missing original wrong-choice support")

    def summary(case, mask):
        difficulty, rival, _ = losses[case]
        mass = wrong[0, mask].sum()
        require(mass > 0., "Missing conditional wrong-choice support in a prespecified group")
        return dict(difficulty=float(difficulty[0, mask].mean()), wrong_alternative=float(rival[0, mask].sum() / mass),
                    images=int(mask.sum()), observed_wrong_mass=float(mass))

    results, contrasts, tails = {}, {}, {}
    human_dog = float(y[0, focal, 1].sum() / wrong[0, focal].sum())
    for case, p in prediction.items():
        dog, horse = p[0, focal, 1], p[0, focal, 2]
        dog_cond = np.divide(dog, dog + horse, out=np.full_like(dog, .5), where=dog + horse > 1e-12)
        dog_share = float(np.average(dog_cond, weights=wrong[0, focal]))
        results[case] = dict(
            pooled=summary(case, np.ones(len(label), dtype=bool)),
            folds=[summary(case, inner == fold) for fold in range(3)],
            easy={str(level): summary(case, noise == level) for level in prior.EASY},
            focal=dict(**summary(case, focal), human_dog_conditional_share=human_dog,
                       predicted_dog_conditional_share=dog_share,
                       dog_signed_error=dog_share-human_dog, dog_absolute_error=abs(dog_share-human_dog)),
        )
    for case in CANDIDATES:
        delta = (losses["trained"][1] - losses[case][1]).sum(axis=1) / wrong.sum(axis=1)
        tails[case] = float((1 + np.sum(delta[1:] >= delta[0])) / len(delta))
        contrasts[case] = dict(observed_paired_gain=float(delta[0]), null_q95=float(np.quantile(delta[1:], .95)),
                               unadjusted_paired_tail=tails[case])
    adjusted = holm(tails)
    for case in CANDIDATES:
        candidate = results[case]
        entry = contrasts[case]
        entry["holm_adjusted_paired_tail"] = adjusted[case]
        entry["gates"] = dict(
            primary_holm_tail_at_most_05=adjusted[case] <= .05,
            pooled_and_all_folds_rivals_improve=all(
                candidate["pooled"]["wrong_alternative"] < results[control]["pooled"]["wrong_alternative"]
                and all(a["wrong_alternative"] < b["wrong_alternative"]
                        for a, b in zip(candidate["folds"], results[control]["folds"], strict=True))
                for control in CONTROLS),
            pooled_difficulty_nonworse=all(
                candidate["pooled"]["difficulty"] <= results[control]["pooled"]["difficulty"] + prior.TOLERANCE
                for control in CONTROLS),
            easy_difficulty_and_rivals_nonworse=all(
                candidate["easy"][level][field] <= results[control]["easy"][level][field] + prior.TOLERANCE
                for control in CONTROLS for level in candidate["easy"] for field in prior.probe.COMPONENTS),
            cow92_rival_brier_and_dog_error_improve=all(
                candidate["focal"][field] < results[control]["focal"][field]
                for control in CONTROLS for field in ("wrong_alternative", "dog_absolute_error")),
        )
        entry["supports_separate_registered_pilot"] = all(entry["gates"].values())
    return results, contrasts


def run(registration, digest, output):
    start, wall = process_time(), perf_counter()
    output = prior.fresh(output)
    pretarget = prior.fresh(output.with_name(output.stem + "_pretarget.json"))
    registration_ref = prior.fixed(registration, digest)
    lock = read(checked(registration_ref))
    require({key: value for key, value in lock.items() if key != "recorded_at"} == lock_payload(),
            "Prospective frozen-case assay changed")
    refs = lock["input_proofs"]
    with reserve(prior.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        samples, ids, inner_folds = prior.scope_metadata(refs)
        label, noise, cells, inner, shuffled = prior.group_rows(samples, ids)
        _, lengths = prior.baseline_features(refs["frozen_t11_rates"], samples, ids)
        features, proof = cached_features(refs["frozen_raw_Conv3"], samples, ids, lengths)
        previous = read(checked(lock["previous_feature_freeze"]))
        np.testing.assert_array_equal(ids, previous["ownTRAIN_indices"])
        fingerprints = {case: prior.seal_array(value) for case, value in features.items()}
        require(fingerprints["trained"] == previous["feature_hashes"]["Conv3"]
                and prior.seal_array(shuffled) == previous["feature_hashes"]["shuffle_indices"]
                and prior.seal_array(inner) == previous["feature_hashes"]["source_folds"],
                "Protected Conv3 features or original source shuffles differ")
        feature_ref = save_new(pretarget, dict(registration=registration_ref, feature_hashes=fingerprints,
            original_protected_and_shuffle_hashes_exact=True, proof=proof, targets_opened=False, recorded_at=now()))
        target = prior.own_train_targets(refs["sealed_ownTRAIN_counts"], ids, inner, inner_folds)[shuffled]
        prediction = crossfit(features, target, label, cells, inner)
        results, contrasts = score(prediction, target, label, noise, inner)
        archived_scores = read(checked(lock["prior_assay"]))["scores"]
        for case, earlier in (("trained", "raw_Conv3"), ("class_noise", "class_noise")):
            current, previous_scores = results[case], archived_scores[earlier]
            for first, second in ((current["pooled"], previous_scores["pooled"]),
                                  *zip(current["folds"], previous_scores["folds"], strict=True),
                                  *((current["easy"][level], previous_scores["easy"][level]) for level in current["easy"]),
                                  (current["focal"], previous_scores["focal"])):
                for endpoint in prior.probe.COMPONENTS:
                    np.testing.assert_allclose(first[endpoint], second[endpoint], rtol=0., atol=1e-12)
    return save_new(output, dict(
        schema=SCHEMA, status="diagnostic_complete", registration=registration_ref, pretarget=feature_ref,
        ownTRAIN_images=len(ids), ownTRAIN_observations=len(ids)*prior.PEOPLE, scores=results, contrasts=contrasts,
        supports_separate_registered_pilot=any(arm["supports_separate_registered_pilot"] for arm in contrasts.values()),
        previous_process_seconds_retained=lock["previous_actual_process_seconds"],
        added_process_seconds=process_time()-start, added_wall_seconds=perf_counter()-wall,
        new_extractions=0, new_native_paths=0, new_connector_or_Wang_fits=0, held_outcomes_opened=False,
        raw_human_rows_opened=False, model_promoted=False, human_fit_accepted=False, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("register").add_argument("--output", type=Path, required=True)
    assay = modes.add_parser("run")
    assay.add_argument("--registration", type=Path, required=True)
    assay.add_argument("--sha256", required=True)
    assay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.mode == "register" else run(args.registration, args.sha256, args.output))
