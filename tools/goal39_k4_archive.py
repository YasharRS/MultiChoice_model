"""Load the protected K4 input and actual Wang outcomes on source_0 TRAIN."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from behavioral.research.case_locked_readout import require_row_policy
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


TASK = "4class"
CLASSES = ("car", "cow", "cup", "pear")
LEVELS = (.68, .74, .80, .86, .92)
MAPPING_SHA256 = "03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c"
CHECKPOINT_SHA256 = "295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b"
BANK_SHA256 = "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe"
ENDPOINTS_SHA256 = "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c"
PHI_SHA256 = "d885049d97048c13861792001290759aef0c46d95d97d818aaa202284feb5a38"
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
TRAIN_SIGNATURE = "be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76"
SEED = 2026110201
IMAGES = 720
TRAIN_IMAGES = 560
NATIVE_REPEATS = 10
HUMANS_PER_IMAGE = 20
SOURCE_FIELDS = ("source_id", "label", "noise_level")
PATH_FIELDS = ("index", *SOURCE_FIELDS, "split", "role", "repeat", "expected_slot")
SCALE95 = 1.1304641207245285
GAIN = 8.
WORK = Path(__file__).resolve().parents[2] / "work"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bound(ref, expected=None):
    path = Path(ref["path"]).resolve(strict=True)
    require((expected is None or ref["sha256"] == expected) and digest(path) == ref["sha256"],
            f"Archived K4 hash changed for {path.name}")
    return path


def reference(path):
    return dict(path=str(path.resolve()), sha256=digest(path))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def original_targets(path, samples, train_sources):
    """Match only the authorized TRAIN choices back to frozen stimulus indices."""
    counts = np.zeros((IMAGES, len(CLASSES)), dtype=np.int64)
    people = [set() for _ in samples]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != TASK or row["source_id"] not in train_sources:
                continue
            i = int(row["vision_sample_index"])
            require(0 <= i < IMAGES, "Invalid K4 ownTRAIN stimulus index")
            choice = int(row["choice_vision"])
            sample = samples[i]
            subject = row["subject_id"]
            require(row["source_context_valid"] == row["valid_choice"] == "True"
                    and sample["source_id"] == row["source_id"]
                    and sample["label"] == int(row["true_label_vision"])
                    and sample["noise_level"] == float(row["noise_level"])
                    and 0 <= choice < len(CLASSES) and subject and subject not in people[i],
                    "K4 human TRAIN choice/source/index mismatch")
            counts[i, choice] += 1
            people[i].add(subject)
    used = [frozenset(ids) for ids in people if ids]
    require(len(used) == TRAIN_IMAGES and len(set(used)) == 1 and len(used[0]) == HUMANS_PER_IMAGE,
            "Each K4 ownTRAIN image must have the same twenty distinct participants")
    return counts


def native_responses(path, jobs, locked, samples, mean_hz, train):
    """Validate every saved endpoint against its exact version, planned batch and slot."""
    k = len(CLASSES)
    native_counts = np.zeros((IMAGES, k + 2), dtype=np.int64)
    first = np.zeros_like(native_counts)
    endpoint_means = np.zeros((IMAGES, 2), dtype=np.float64)
    streams = [set() for _ in samples]
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            i, repeat = row["index"], row["repeat"]
            require(type(i) is int and i in range(IMAGES)
                    and type(repeat) is int and repeat in range(NATIVE_REPEATS)
                    and (i, repeat) not in seen, "Duplicate or invalid K4 physical repeat")
            seen.add((i, repeat))
            physical = row["physical_native_path"]
            job = jobs[physical["ref"]]
            slot, batch_index, seed = (physical[key] for key in ("slot", "batch", "seed"))
            require(type(slot) is int and 0 <= slot < 20 and type(batch_index) is int
                    and 0 <= batch_index < len(job["native_plan"]["batches"]),
                    "K4 repeat physical slot/batch differs")
            batch = job["native_plan"]["batches"][batch_index]
            item = batch["items"][slot]
            require(row["task"] == TASK and physical["version"] == job["expected_version_number"] == 1
                    and slot == row["slot"] == row["expected_slot"]
                    and seed == row["native_seed"] == job["native_plan"]["neural_seed"] == SEED
                    and batch_index == row["batch"] == batch["index"]
                    and row["phase"] == batch["phase"] == "full_current_noisy_repeated_evaluation"
                    and row["setting"] == batch["setting"] == locked["locked_candidate"]
                    and (seed, slot) not in streams[i] and item is not None
                    and all(item[key] == row[key] for key in PATH_FIELDS)
                    and all(samples[i][key] == row[key] for key in SOURCE_FIELDS),
                    "K4 native input, stream, slot, or image identity differs")
            streams[i].add((seed, slot))
            require_row_policy(row, locked["decision_readout"])
            require(np.allclose(row["input_mean_hz"], mean_hz[i], rtol=1e-11, atol=1e-9),
                    "W0 physical input rates do not reproduce the archived K4 means")
            if i not in train:
                continue
            choice, tie, timeout = (row[key] for key in ("choice", "tie", "timeout"))
            require(type(choice) is int and -1 <= choice < k and type(tie) is bool and type(timeout) is bool
                    and int(choice >= 0) + int(tie) + int(timeout) == 1,
                    "K4 native outcome must be a real choice, tie, or timeout")
            code = choice if choice >= 0 else k + int(timeout)
            native_counts[i, code] += 1
            if repeat == 0:
                first[i, code] = 1
            if choice >= 0:
                values = np.array([row["L_s"], row["gap_hz"]], dtype=np.float64)
                require(np.isfinite(values).all() and np.all(values >= 0.),
                        "K4 unique decisions must include valid latency and rate gap")
                endpoint_means[i] += values
            else:
                require(row["L_s"] is None and row["gap_hz"] is None,
                        "K4 tie/timeout cannot receive synthetic latency or rate gap")
    require(len(seen) == IMAGES * NATIVE_REPEATS
            and {len(values) for values in streams} == {NATIVE_REPEATS},
            "Every K4 image must have ten distinct actual native streams")
    unique = native_counts[:, :k].sum(axis=1)
    endpoint_means = np.divide(endpoint_means, unique[:, None],
                               out=np.full_like(endpoint_means, np.nan), where=unique[:, None] != 0)
    return native_counts, first, endpoint_means


def load():
    inspection_path = WORK / "pooled_human_fit_20261111_v37/K4_dual_input_inspection_01.json"
    registration_path = WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json"
    inspection, registration = read(inspection_path), read(registration_path)
    features = inspection["features"]
    samples = features["samples"]
    identity = features["case_identity"]
    require(inspection["status"] == "verified_inputs_no_fit" and inspection["task"] == TASK
            and registration["status"] == "locked_original_folds" and len(samples) == IMAGES
            and tuple(features["classes"]) == CLASSES and identity["checkpoint_sha256"] == CHECKPOINT_SHA256
            and features["original_visual_evidence_reproduced"] is True
            and features["original_clean_scale_reproduced"] is True
            and features["native_gain"] == GAIN and features["baseline_scale95"] == SCALE95,
            "The reviewed K4 W0 feature basis or global scale changed")

    require(inspection["protocol"] == registration["protocol"], "Two archives use different protocols")
    protocol = read(bound(inspection["protocol"], PROTOCOL_SHA256))
    task = protocol["tasks"][TASK]
    fold = task["folds"]["source"][0]
    source_train, source_held = (set(fold[key]) for key in ("train_ids", "validation_ids"))
    context, = inspection["contexts"]
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in source_train])
    require(context["name"] == "source_0" and context["fold"] == fold["fold"] == 0
            and context["train_signature"] == fold["train_signature"] == TRAIN_SIGNATURE
            and context["train_rows"] == fold["train_rows"] == TRAIN_IMAGES * HUMANS_PER_IMAGE
            and not source_train & source_held and len(source_train) == 112
            and set(samples[i]["source_id"] for i in ids) == source_train
            and len(ids) == TRAIN_IMAGES and tuple(task["classes"]) == CLASSES
            and Counter((samples[i]["label"], samples[i]["noise_level"]) for i in ids)
            == {(label, noise): 28 for label in range(len(CLASSES)) for noise in LEVELS},
            "The original K4 source_0 TRAIN support changed")

    capsule_path = bound(features["fixed_basis_manifest"])
    cache_path = bound(features["spike_cache_proof"])
    mapping_path = bound(features["fixed_visual_mapping"], MAPPING_SHA256)
    capsule = FrozenCaseEvidenceCapsule(capsule_path.parent, features["fixed_basis_manifest"]["sha256"],
                                        TASK, CHECKPOINT_SHA256)
    case = capsule.cases["causal-kernel"]
    require(capsule.manifest["identity"] == identity and capsule.manifest["cache_proof_sha256"] == digest(cache_path)
            and case["mapping_sha256"] == MAPPING_SHA256 and case["positive_scale95"] == SCALE95
            and capsule.bound(case["mapping_relative_path"], MAPPING_SHA256) == mapping_path
            and [{key: row[key] for key in SOURCE_FIELDS} for row in capsule.samples["test_noisy"]] == samples,
            "Raw frozen rates do not match the K4 visual features and proof")

    phi = np.load(bound(features["phi"], PHI_SHA256), mmap_mode="r", allow_pickle=False)
    prior = np.load(bound(features["prior"]), allow_pickle=False)
    with np.load(mapping_path, allow_pickle=False) as mapping:
        require(np.array_equal(prior, mapping["weights"]), "W0 prior differs from original visual mapping")
    raw_evidence = capsule.arrays["causal-kernel"]["test_noisy"]
    require(phi.dtype == prior.dtype == np.float64 and phi.shape == (IMAGES, 30, 256)
            and prior.shape == (256, len(CLASSES)) and np.isfinite(phi).all(),
            "K4 frozen Conv3 RFF feature dimensions changed")
    require(np.allclose(np.maximum(phi @ prior, 0.), raw_evidence, rtol=1e-10, atol=1e-10),
            "K4 frozen RFF and original W0 evidence do not agree")
    lengths = np.asarray(features["lengths_s"])
    expected = np.diff(np.rint(np.linspace(50., 1050., 31) / .1) * .1) / 1000.
    require(np.array_equal(lengths, expected), "K4 original physical 30-bin clock changed")
    rates = raw_evidence * capsule.gain_hz("causal-kernel", GAIN)
    input_mean = np.einsum("ntk,t->nk", rates, lengths) / lengths.sum()

    require(protocol["dataset"]["trials_sha256"] == registration["trials"]["sha256"],
            "The original K4 human trial table changed")
    human_counts = original_targets(bound(registration["trials"]), samples, source_train)
    with np.load(bound(context["targets"]), allow_pickle=False) as archive:
        original = archive["full"]
    require(original.shape == human_counts.shape and np.array_equal(np.flatnonzero(original.sum(1)), ids)
            and np.allclose(original, human_counts / human_counts.sum(), rtol=0., atol=1e-12),
            "Saved TRAIN target proportions do not reproduce the original trial counts")

    bank_path = bound(registration["native_bank"], BANK_SHA256)
    bank = read(bank_path)
    locked, = (row for row in bank["jobs"] if row["task"] == TASK)
    spec = registration["tasks"][TASK]
    require(bank["status"] == locked["status"] == "verified" and locked["snn_case_identity"] == identity
            and locked["full_repeated_coverage"]["native_data_paths"] == IMAGES * NATIVE_REPEATS
            and locked["full_repeated_coverage"]["native_repeats_per_image"] == NATIVE_REPEATS
            and locked["locked_candidate"]["mapping_sha256"] == MAPPING_SHA256
            and locked["locked_candidate"]["gain"] == GAIN and locked["locked_candidate"]["contrast"] == 1.
            and locked["locked_candidate"]["window_ms"] == 1000.
            and spec["endpoints"] == dict(path=locked["endpoint_path"], sha256=locked["endpoint_sha256"])
            and bank["jobs_manifest_sha256"] == registration["jobs"]["sha256"],
            "Native bank must be the independently verified protected K4 W0 R10")
    jobs = {job["kernel_slug"]: job for job in read(bound(registration["jobs"]))["jobs"] if job["tasks"] == [TASK]}
    require(set(jobs) == set(spec["refs"]) == set(locked["shard_refs"]) and len(jobs) == 3
            and all(job["expected_checkpoint_sha256"][TASK] == CHECKPOINT_SHA256
                    and job["decision_readout"] == locked["decision_readout"] for job in jobs.values()),
            "The exact three v1 K4 W0 shards are required")
    native, first, endpoint_means = native_responses(bound(spec["endpoints"], ENDPOINTS_SHA256), jobs, locked,
                                                       samples, input_mean, set(ids.tolist()))
    require(np.all(native[ids].sum(axis=1) == NATIVE_REPEATS) and np.all(first[ids].sum(axis=1) == 1),
            "Incomplete K4 TRAIN native repeat coverage")

    return dict(ids=ids, labels=np.array([samples[i]["label"] for i in ids]),
                noise=np.array([samples[i]["noise_level"] for i in ids]),
                sources=np.array([samples[i]["source_id"] for i in ids]),
                phi=phi[ids], rates=rates[ids], lengths=lengths, full=human_counts[ids],
                native=native[ids] / NATIVE_REPEATS, native_R0=first[ids], native_endpoint_means=endpoint_means[ids],
                provenance=dict(task=TASK, scope="original source_0 ownTRAIN only", train_signature=TRAIN_SIGNATURE,
                                identity=identity, mapping=features["fixed_visual_mapping"], feature_phi=features["phi"],
                                sensory_manifest=features["fixed_basis_manifest"], spike_cache_proof=features["spike_cache_proof"],
                                source_inspection=reference(inspection_path), registration=reference(registration_path),
                                trials=registration["trials"], targets=context["targets"], protocol=registration["protocol"],
                                native_bank=registration["native_bank"], native_endpoints=spec["endpoints"],
                                jobs=registration["jobs"], readout=locked["decision_readout"], native_repeats_per_image=NATIVE_REPEATS,
                                native_train_paths=TRAIN_IMAGES * NATIVE_REPEATS, verified_native_paths=IMAGES * NATIVE_REPEATS,
                                native_columns=[*CLASSES, "tie", "timeout"], human_train_rows=int(human_counts.sum()),
                                native_shared_seed=SEED, native_unique_slots_per_image=NATIVE_REPEATS))
