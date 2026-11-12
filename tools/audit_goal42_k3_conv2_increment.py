"""Register and test a frozen K3 Conv2 increment with grouped ownTRAIN responses."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
from pathlib import Path
from time import perf_counter, process_time

# The original scorer sets numerical thread limits before NumPy loads.
from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as regional
from tools import goal39_k3_archive as archive

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = probe.WORK
OUT = WORK / "pooled_human_fit_20261112_v42"
TASK, CONTEXT = "3class", "source_0"
N, PEOPLE, CHANNELS = 420, 20, 400
SCHEMA = "goal42_K3_prospective_conv2_increment_v1"
BANK_SCHEMA = "goal42_K3_conv2_bank_review_v1"
EPOCHS = [list(epoch) for epoch in probe.EPOCHS]
FIELDS = ("source_id", "label", "noise_level")
EASY = (.68, .74)
TOLERANCE = 1e-12
ARMS = ("class_noise", "raw_Conv3", "raw_Conv3_plus_Conv2", "t11_sensory_Hz")
CANDIDATE = "raw_Conv3_plus_Conv2"
FOCAL = (0, .92, 1)  # Cow stimulus, highest noise, dog response.
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
CACHE_SHA256, CHECKPOINT = regional.MANIFESTS[TASK]
CACHE = WORK / "iterative_human_fit/20261031t201300z/frozen_case_analysis_3class/verified/comparison.json"
DESIGN = dict(
    primary="Paired improvement in conditional wrong-alternative Brier from adding exact Conv2 to raw Conv3.",
    folds="Three original deterministic class-stratified ownTRAIN inner source groups. All five noises travel with each source.",
    representations="Three fixed duration-weighted cumulative first-event epochs for both raw layers. Exact t11 delivered Hz is averaged in the same three epochs.",
    regression="Within true class, use class/noise TRAIN mean as base and a fixed ridge1 residual. Each block uses inner-TRAIN-only noise centering and RMS, then kernel dot-products divided by active dimension. The two-layer arm averages the two kernels equally. True class and noise are diagnostic controls.",
    shuffle="499 seed0 whole five-noise response profiles exchanged within each class and inner source group, refitting each arm. The primary paired tail tests image alignment against this shuffled null.",
    inference="Only raw outcome-independent frozen feature arms enter the primary shuffle contrast. The t11 head already used source_0 responses and is a descriptive comparator.",
    protection="Positive wrong-alternative gain against raw Conv3, t11 Hz and class/noise pooled and in each inner group. Paired primary shuffle tail <= .05. Pooled difficulty and both easy-level pooled endpoints nonworse than raw Conv3 and t11 Hz. Cow92 wrong-alternative Brier and conditional dog share absolute error must improve against all comparators.",
    interpretation="Even a pass supports a separately registered causal connector pilot. This diagnostic does not fit a connector, change Wang, score held outcomes or promote a model.",
)


def fixed(path, digest):
    reference = bind(path)
    require(reference["sha256"] == digest, f"Original proof changed: {path.name}")
    return reference


def sources():
    return [bind(Path(path)) for path in (__file__, probe.__file__, regional.__file__, archive.__file__, archive.protected.__file__)]


def inputs():
    t11_scope = fixed(archive.REGISTRATION, archive.REGISTRATION_SHA256)
    scope = read(t11_scope["path"])
    refs = scope["inputs"]
    require(scope["context"] == CONTEXT and scope["fixed_TRAIN_signature"] == archive.protected.SIGNATURE
            and scope["fixed_head_sha256"] == archive.protected.HEAD
            and refs["protocol"]["sha256"] == PROTOCOL_SHA256 and not scope["outer_held_outcomes_allowed"],
            "Original t11 source_0 identity required")
    for name in ("protocol", "worker_plan", "frozen_inputs"):
        checked(refs[name])
    # The sealed counts path is bound by the prior registration, but its payload is
    # left unopened until the complete feature and grouping audit is durably saved.
    return dict(t11_scope=t11_scope, protocol=refs["protocol"], worker_plan=refs["worker_plan"],
                frozen_t11_rates=refs["frozen_inputs"], sealed_ownTRAIN_counts=refs["counts"],
                frozen_raw_Conv3=fixed(CACHE, CACHE_SHA256))


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and path.parent.is_dir() and not path.exists(), "Use a fresh Goal42 output")
    return path


def lock_payload():
    return dict(
        schema=SCHEMA, status="locked_before_conv2_bank_or_ownTRAIN_targets", task=TASK, context=CONTEXT,
        checkpoint_sha256=CHECKPOINT, epochs=EPOCHS, ownTRAIN_signature=archive.protected.SIGNATURE,
        images=N, sources_count=84, human_observations=N * PEOPLE, seed=probe.SEED,
        permutations=probe.PERMUTATIONS, fixed_ridge=probe.RIDGE, design=DESIGN,
        input_proofs=inputs(), sources=sources(), held_outcomes_allowed=False, targets_opened=False,
        new_native_paths=0, connector_or_wang_fits=0,
    )


def register(output):
    return save_new(fresh(output), dict(**lock_payload(), recorded_at=now()))


def scope_metadata(refs):
    original = read(checked(refs["protocol"]))
    scope = original["tasks"][TASK]
    fold = scope["folds"]["source"][0]
    worker = read(checked(refs["worker_plan"]))
    owned, = (row for row in worker["contexts"] if row["name"] == CONTEXT)
    require(fold["fold"] == 0 and fold["train_signature"] == owned["train_signature"] == archive.protected.SIGNATURE
            and owned["targets"] == refs["sealed_ownTRAIN_counts"] and fold["train_rows"] == owned["train_rows"] == N * PEOPLE
            and scope["classes"] == list(archive.protected.CLASSES) and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original source_0 ownTRAIN scope differs")
    samples = worker["features"]["samples"]
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in set(fold["train_ids"])])
    require(len(samples) == 540 and len(ids) == N and len(fold["train_ids"]) == 84, "Original noisy image coverage differs")
    return samples, ids, owned["inner_partitions"]


def group_rows(samples, ids):
    rows = [samples[i] for i in ids]
    labels = np.array([row["label"] for row in rows])
    noise = np.array([row["noise_level"] for row in rows])
    sources = np.array([row["source_id"] for row in rows])
    require(set(labels) == {0, 1, 2} and set(noise) == set(probe.LEVELS), "Original class/noise support required")
    assignment = probe.inner_assignment(
        [dict(source_id=source, true_label_vision=int(label)) for source, label in zip(sources, labels, strict=True)],
        "source", 3,
    )
    inner = np.array([assignment[source] for source in sources])
    cells = labels * len(probe.LEVELS) + np.array([probe.LEVELS.index(level) for level in noise])
    blocks = defaultdict(list)
    for source in sorted(set(sources)):
        rows = np.flatnonzero(sources == source)
        rows = rows[np.argsort(noise[rows])]
        require(tuple(noise[rows]) == probe.LEVELS and len(set(labels[rows])) == len(set(inner[rows])) == 1,
                "A source must have every original noise and a single class and inner fold")
        blocks[int(labels[rows[0]]), int(inner[rows[0]])].append(rows)
    require(len(blocks) == 9 and min(map(len, blocks.values())) >= 2, "Incomplete class-by-fold source profiles")
    shuffled = probe.permutations(list(blocks.values()), len(ids))
    require(np.all(cells[shuffled] == cells) and np.all(inner[shuffled] == inner), "Shuffle escaped its class/noise/fold")
    for block in blocks.values():
        for rows in block:
            require(np.all(sources[shuffled[:, rows]] == sources[shuffled[:, rows[:1]]]),
                    "Shuffle split a source's five-noise response profile")
    return labels, noise, cells, inner, shuffled


def raw_conv3(ref, samples, ids, lengths):
    cache = read(checked(ref))
    require(cache["status"] == "verified" and cache["task"] == TASK
            and cache["cases"]["trained"]["checkpoint_sha256"] == CHECKPOINT, "Unexpected protected Conv3 cache")
    spec = cache["splits"]["test_noisy"]
    frozen = read(checked(dict(path=spec["samples_path"], sha256=spec["samples_sha256"])))
    require(spec["n"] == len(samples) == len(frozen) == 540, "Unexpected frozen Conv3 sample count")
    positions = {int(index): pos for pos, index in enumerate(ids)}
    output = np.empty((len(ids), 3 * CHANNELS * 9), dtype=np.float64)
    seen = set()
    for chunk in cache["chunks"]:
        rows = read(checked(dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])))
        selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in positions]
        if not selected:
            continue
        require(len(rows) == chunk["n"], "Archived Conv3 chunk size changed")
        for offset, index in selected:
            require(index not in seen and all(rows[offset][field] == frozen[index][field] == samples[index][field]
                                              for field in FIELDS)
                    and rows[offset]["input"] == frozen[index]["input"]
                    and frozen[index]["input"]["kind"] == "original_TEST_file", "Duplicate or misaligned Conv3 stimulus")
            seen.add(index)
        with np.load(checked(dict(path=chunk["array_path"], sha256=chunk["sha256"])), allow_pickle=False) as values:
            raw = values["trained__regional_sum"]
            require(raw.shape == (len(rows), 30, CHANNELS, 3, 3) and raw.dtype == np.uint8, "Unexpected raw Conv3 geometry")
            selected_events = raw[[offset for offset, _ in selected]]
        matrix = sparse.csr_matrix(selected_events.reshape(-1, CHANNELS * 9), dtype=np.float64)
        output[[positions[index] for _, index in selected]] = regional.raw_epochs(matrix, np.arange(len(selected)), lengths)
    require(seen == set(positions) and np.isfinite(output).all(), "Incomplete ownTRAIN Conv3 coverage")
    return output, frozen


def conv2_bank(bank, frozen, ids):
    positions = {int(index): pos for pos, index in enumerate(ids)}
    output = np.empty((len(ids), 3 * CHANNELS * 9), dtype=np.float32)
    seen, paths = set(), set()
    for chunk in bank["chunks"]:
        path = checked(chunk["artifact"])
        rows = chunk["rows"]
        indices = [row["index"] for row in rows]
        require(rows and path not in paths and len(set(indices)) == len(indices)
                and set(indices) <= set(positions) and not seen.intersection(indices), "Duplicate or out-of-scope Conv2 stimulus")
        paths.add(path)
        seen.update(indices)
        for row in rows:
            expected = frozen[row["index"]]
            require(all(row[field] == expected[field] for field in FIELDS)
                    and row["jpeg_sha256"] == expected["input"]["image_sha256"]
                    and expected["input"]["kind"] == "original_TEST_file", "Conv2 JPEG or stimulus identity changed")
        with np.load(path, allow_pickle=False) as data:
            stored = data["indices"]
            require(stored.dtype == np.int32, "Original integer Conv2 indices required")
            np.testing.assert_array_equal(stored, indices)
            values = data["conv2_epoch_regional"]
        require(values.shape == (len(rows), 3, CHANNELS, 3, 3) and values.dtype == np.float32
                and np.isfinite(values).all() and (values >= 0.).all() and (values <= 100. + 1e-5).all()
                and (np.diff(values, axis=1) >= -1e-5).all(), "Invalid Conv2 cumulative first-event values")
        output[[positions[index] for index in indices]] = values.reshape(len(rows), -1)
    require(seen == set(positions), "Incomplete ownTRAIN Conv2 coverage")
    return output


def baseline_features(ref, samples, ids):
    with np.load(checked(ref), allow_pickle=False) as data:
        rates = data["physical_additional_rates_Hz"]
        lengths = data["bin_lengths_seconds"]
        for field, values in (("index", ids), ("labels", [samples[i]["label"] for i in ids]),
                              ("noise", [samples[i]["noise_level"] for i in ids]),
                              ("source_ids", [samples[i]["source_id"] for i in ids])):
            np.testing.assert_array_equal(data[field], values)
    expected_ticks = np.rint(np.linspace(50., 1050., 31) / .1)
    np.testing.assert_allclose(lengths, np.diff(expected_ticks) * .0001, rtol=0., atol=1e-15)
    require(rates.shape == (len(ids), 30, 3) and np.isfinite(rates).all() and (rates >= 0).all(), "Invalid t11 sensory Hz")
    return np.concatenate([np.average(rates[:, a:b], axis=1, weights=lengths[a:b]) for a, b in probe.EPOCHS], axis=1), lengths


def kernel(block, train, valid, center_train, center_valid):
    training = block[train] - center_train @ block[train]
    validation = block[valid] - center_valid @ block[train]
    rms = np.sqrt(np.mean(training ** 2, axis=0))
    active = rms > 1e-12
    training = training[:, active] / rms[active]
    validation = validation[:, active] / rms[active]
    width = max(1, int(active.sum()))
    return training @ training.T / width, validation @ training.T / width


def operator(gram, cross, center_train, center_valid):
    regularized = gram.copy()
    regularized.flat[::len(gram) + 1] += probe.RIDGE
    transfer = solve(regularized, cross.T, assume_a="pos").T
    return center_valid + transfer - transfer @ center_train


def predictions(conv3, conv2, hz, target, label, cells, inner):
    arms = {name: np.empty_like(target) for name in ARMS}
    for true_class in np.unique(label):
        belongs = label == true_class
        for fold in range(3):
            train = np.flatnonzero(belongs & (inner != fold))
            valid = np.flatnonzero(belongs & (inner == fold))
            train_mean = (cells[train, None] == cells[None, train]).astype(float)
            valid_mean = (cells[valid, None] == cells[None, train]).astype(float)
            require(np.all(valid_mean.sum(axis=1) > 0.), "Every validation cell needs ownTRAIN support")
            train_mean /= train_mean.sum(axis=1, keepdims=True)
            valid_mean /= valid_mean.sum(axis=1, keepdims=True)
            operators = [kernel(block, train, valid, train_mean, valid_mean) for block in (conv3, conv2, hz)]
            k3, k2, kt11 = operators
            combined = tuple((a + b) / 2. for a, b in zip(k3, k2, strict=True))
            base = valid_mean @ target[:, train]
            arms["class_noise"][:, valid] = base
            for arm, kernels in (("raw_Conv3", k3), (CANDIDATE, combined), ("t11_sensory_Hz", kt11)):
                linear = operator(*kernels, train_mean, valid_mean)
                arms[arm][:, valid] = probe.probabilities(linear @ target[:, train], base)
    return arms


def evaluate(predicted, target, labels, noise, cells, inner):
    losses = {}
    for arm, p in predicted.items():
        difficulty, alternative, wrong = probe.losses(p, target, labels)
        losses[arm] = (difficulty, alternative)
    require(np.all(wrong.sum(axis=1) > 0.), "All permutations require observed wrong responses")
    cow, highest, dog = FOCAL
    focal = (labels == cow) & (noise == highest)
    easy = {str(level): noise == level for level in EASY}
    require(np.any(focal) and all(np.any(mask) for mask in easy.values()), "Original focal and easy support required")
    def summarize(mask, arm):
        difficulty, alternative = losses[arm]
        mass = wrong[0, mask].sum()
        require(mass > 0., "Original grouped wrong-option support absent")
        return dict(difficulty=float(difficulty[0, mask].mean()),
                    wrong_alternative=float(alternative[0, mask].sum() / mass) if mass > 1e-12 else None,
                    images=int(mask.sum()), observed_wrong_mass=float(mass))
    results = {}
    rival = [1, 2]
    human_dog = float(target[0, focal, dog].sum() / wrong[0, focal].sum())
    for arm, p in predicted.items():
        options = p[0, focal][:, rival]
        mass = options.sum(axis=1)
        dog_share = np.divide(options[:, 0], mass, out=np.full_like(mass, .5), where=mass > 1e-12)
        dog_share = float(np.average(dog_share, weights=wrong[0, focal]))
        results[arm] = dict(
            pooled=summarize(np.ones(len(labels), dtype=bool), arm),
            folds=[summarize(inner == fold, arm) for fold in range(3)],
            easy={level: summarize(mask, arm) for level, mask in easy.items()},
            cells=[dict(label=int(c) // len(probe.LEVELS), noise=probe.LEVELS[int(c) % len(probe.LEVELS)],
                        **summarize(cells == c, arm)) for c in np.unique(cells)],
            focal=dict(**summarize(focal, arm), human_dog_conditional_share=human_dog,
                       predicted_dog_conditional_share=dog_share, dog_absolute_error=abs(dog_share - human_dog)),
        )
    paired = (losses["raw_Conv3"][1] - losses[CANDIDATE][1]).sum(axis=1) / wrong.sum(axis=1)
    tail = float((1 + np.sum(paired[1:] >= paired[0])) / len(paired))
    candidate = results[CANDIDATE]
    controls = [results[arm] for arm in ARMS if arm != CANDIDATE]
    protections = [results[arm] for arm in ("raw_Conv3", "t11_sensory_Hz")]
    gates = dict(
        pooled_and_three_group_rival_improvement=all(
            candidate["pooled"]["wrong_alternative"] < control["pooled"]["wrong_alternative"]
            and all(a["wrong_alternative"] < b["wrong_alternative"] for a, b in zip(candidate["folds"], control["folds"], strict=True))
            for control in controls),
        paired_shuffle_tail_at_most_05=tail <= .05,
        pooled_difficulty_nonworse=all(candidate["pooled"]["difficulty"] <= control["pooled"]["difficulty"] + TOLERANCE
                                       for control in protections),
        easy_difficulty_and_rivals_nonworse=all(candidate["easy"][level][key] is not None and control["easy"][level][key] is not None
                                               and candidate["easy"][level][key] <= control["easy"][level][key] + TOLERANCE
                                               for control in protections for level in easy for key in probe.COMPONENTS),
        cow92_wrong_alternative_and_dog_error_improve=all(
            candidate["focal"][key] < control["focal"][key]
            for control in controls for key in ("wrong_alternative", "dog_absolute_error")),
    )
    return results, dict(paired_wrong_Brier_gain=float(paired[0]), shuffled_gain_95th=float(np.quantile(paired[1:], .95)),
                         paired_shuffle_tail=tail), gates


def own_train_targets(ref, ids, inner, saved_folds):
    with np.load(checked(ref), allow_pickle=False) as data:
        full, train, valid = (data[key] for key in ("full", "inner_train", "inner_valid"))
    require(full.shape == (540, 3) and train.shape == valid.shape == (3, 540, 3)
            and all(x.dtype == np.float64 and np.isfinite(x).all() and (x >= 0).all() for x in (full, train, valid)),
            "Invalid sealed original ownTRAIN fractions")
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
    np.testing.assert_allclose(full[ids].sum(axis=1), np.full(len(ids), 1. / len(ids)), rtol=0., atol=1e-12)
    counts = full[ids] * (len(ids) * PEOPLE)
    np.testing.assert_allclose(counts, np.rint(counts), rtol=0., atol=1e-12)
    require(len(saved_folds) == 3, "All original inner source fold records required")
    for fold, saved in enumerate(saved_folds):
        for array, mask, field in ((train, inner != fold, "train_rows"), (valid, inner == fold, "validation_rows")):
            require(saved["fold"] == fold and saved[field] == int(mask.sum()) * PEOPLE, "Original inner source membership differs")
            np.testing.assert_array_equal(np.flatnonzero(array[fold].sum(1)), ids[mask])
            selected = array[fold, ids[mask]]
            np.testing.assert_allclose(selected / selected.sum(1, keepdims=True), counts[mask] / PEOPLE, rtol=0., atol=1e-12)
    return counts / PEOPLE


def seal_array(array):
    contiguous = np.ascontiguousarray(array)
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=hashlib.sha256(contiguous.view(np.uint8)).hexdigest())


def run(registration, digest, bank_review, bank_digest, output):
    start, wall = process_time(), perf_counter()
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem + "_pretarget.json"))
    lock_ref = fixed(registration, digest)
    lock = read(lock_ref["path"])
    require({key: value for key, value in lock.items() if key != "recorded_at"} == lock_payload(), "Prospective assay lock differs")
    bank_ref = fixed(bank_review, bank_digest)
    bank = read(bank_ref["path"])
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified_exact_cuda_conv2_bank"
            and bank["registration"] == lock_ref and bank["checkpoint_sha256"] == CHECKPOINT
            and bank["epochs"] == EPOCHS and bank["images"] == bank["exact_conv3_rows"] == N and bank["canary_rows"] == 5
            and not bank["held_outcomes_opened"] and not bank["raw_human_uploaded"] and bank["chunks"],
            "Independently verified CUDA Conv2 with exact Conv3 replay and matched registration required")
    refs = lock["input_proofs"]
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        samples, ids, inner_folds = scope_metadata(refs)
        label, noise, cells, inner, shuffled = group_rows(samples, ids)
        require(np.array_equal(np.bincount(cells), np.full(15, 28)), "Original balanced class/noise cells differ")
        hz, lengths = baseline_features(refs["frozen_t11_rates"], samples, ids)
        x3, frozen = raw_conv3(refs["frozen_raw_Conv3"], samples, ids, lengths)
        x2 = conv2_bank(bank, frozen, ids)
        feature_proof = save_new(pretarget, dict(
            registration=lock_ref, independently_reviewed_bank=bank_ref, targets_opened=False, recorded_at=now(),
            ownTRAIN_indices=ids.tolist(), feature_hashes={k: seal_array(v) for k, v in
                (("Conv2", x2), ("Conv3", x3), ("t11_Hz", hz), ("source_folds", inner), ("shuffle_indices", shuffled))},
        ))
        target = own_train_targets(refs["sealed_ownTRAIN_counts"], ids, inner, inner_folds)
        predicted = predictions(x3, x2, hz, target[shuffled], label, cells, inner)
        scores, primary, gates = evaluate(predicted, target[shuffled], label, noise, cells, inner)
    return save_new(output, dict(
        schema="goal42_K3_ownTRAIN_conv2_increment_assay_v1", status="diagnostic_complete",
        registration=lock_ref, feature_freeze=feature_proof, independent_bank=bank_ref,
        primary=primary, scores=scores, protections=gates, supports_separate_registered_pilot=all(gates.values()),
        ownTRAIN_observations=N * PEOPLE, ownTRAIN_images=N, held_outcomes_opened=False,
        raw_human_rows_opened=False, new_native_paths=0, connector_or_wang_fits=0, model_promoted=False,
        human_fit_accepted=False, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("register")
    assay = commands.add_parser("run")
    for command in (registration, assay):
        command.add_argument("--output", type=Path, required=True)
    assay.add_argument("--registration", type=Path, required=True)
    assay.add_argument("--sha256", required=True)
    assay.add_argument("--bank-review", type=Path, required=True)
    assay.add_argument("--bank-sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.command == "register" else
          run(args.registration, args.sha256, args.bank_review, args.bank_sha256, args.output))
