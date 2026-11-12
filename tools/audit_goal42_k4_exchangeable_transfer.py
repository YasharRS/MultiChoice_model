"""Verify reciprocal support in the exact paired K4 exchangeable-transfer archives."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter, process_time


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = WORK / "pooled_human_fit_20261112_v42"
PROTOCOL = (WORK / "pooled_human_fit_20261101/protocol_01.json",
            "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518")
EXACT_SCOPE = (WORK / "pooled_human_fit_20261104_v30/K4_compression_current_policy_audit_01.json",
               "27a6c0d27ce5ce784956568223533f0f8febcb49a95a9c32f11663e55557ac55")
W0 = (WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z"
      / "verified_01/4class_endpoints.jsonl", "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c")
CLASSES = ("car", "cow", "cup", "pear")
ALPHAS = (1., .5, .25, .0625)
EASY_NOISES = (.68, .74)
FOCAL_NOISE = .92
FIELDS = ("slot", "source_id", "label", "noise_level", "native_seed", "repeat", "split")
POLICY = {"rule": "gated_sustained_same_winner", "threshold_hz": 20., "margin_hz": 0.,
          "dwell_ms": 50., "gate_fraction": 0.}


def require(test, message):
    if not test:
        raise ValueError(message)


def reference(path, digest=None):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=digest or sha256(path.read_bytes()).hexdigest())


def checked(ref):
    data = Path(ref["path"]).read_bytes()
    require(sha256(data).hexdigest() == ref["sha256"], "Archive hash changed: " + ref["path"])
    return data


def exchangeable_proof():
    """Prove the two index orbits under all simultaneous option permutations."""
    k = len(CLASSES)
    group = tuple(permutations(range(k)))
    diagonal = {(p[0], p[0]) for p in group}
    off_diagonal = {(p[0], p[1]) for p in group}
    require(diagonal == {(i, i) for i in range(k)}
            and off_diagonal == {(i, j) for i in range(k) for j in range(k) if i != j},
            "Option permutation orbits differ")
    tested = {}
    for alpha in ALPHAS:
        c = Fraction(alpha)
        other = (1 - c) / k
        main = c + other
        require(main + (k-1) * other == 1 and main - other == c and min(main, other) >= 0,
                "Measured input matrix fails exact conservation")
        tested[str(alpha)] = dict(diagonal=str(main), off_diagonal=str(other), row_sum="1")
    return dict(
        permutation_count=len(group), simultaneous_entry_orbit_sizes=[len(diagonal), len(off_diagonal)],
        derivation="PᵀMP=M for every option permutation forces one common diagonal d and one off-diagonal b. "
                   "Unit row sum d+3b=1 gives alpha=d−b and M=alpha*I+(1−alpha)*11ᵀ/4.",
        nonnegative_alpha_interval=["-1/3", "1"],
        physical_operation="At unit gain, the archived operation is alpha*e+(1−alpha)*mean_options(e) "
                           "for each time bin. It preserves total and all-zero evidence.",
        rank_relation="For any two options i,j, transformed e_i−e_j = alpha*(e_i−e_j). "
                      "Positive alpha preserves all input ranks, zero ties all options, and negative alpha "
                      "reverses every strict comparison. Rank preservation alone does not imply unchanged "
                      "stochastic Wang choices.",
        exact_coefficients_by_measured_arm=tested,
        scope="Fixed, linear and fully exchangeable under arbitrary option permutation. "
              "The proof excludes no input-dependent, nonlinear, temporal, learned pair-specific or native circuit mechanism.",
    )


def endpoints(ref, train, alpha):
    data = {}
    for line in checked(ref).splitlines():
        row = json.loads(line)
        if row["source_id"] not in train or row["repeat"] != 0:
            continue
        index = row["index"]
        require(index not in data and row["task"] == "4class" and row["split"] == "test_noisy"
                and row["readout_rule"] == POLICY["rule"] and row["threshold_hz"] == POLICY["threshold_hz"]
                and row["readout_margin_hz"] == POLICY["margin_hz"] and row["readout_dwell_ms"] == POLICY["dwell_ms"]
                and row["readout_gate_fraction"] == POLICY["gate_fraction"]
                and -1 <= row["choice"] < len(CLASSES)
                and (row["choice"] == -1) == (row["tie"] or row["timeout"])
                and not (row["tie"] and row["timeout"]), "Native source, endpoint or readout identity differs")
        setting = row["setting"]
        compression = setting.get("input_compression")
        expected = None if alpha == 1. else dict(contrast_fraction=alpha, gain_fraction=1.)
        require(compression == expected, "The historical arm is not exact unit-gain exchangeable transfer")
        data[index] = row
    require(len(data) == 560 and {row["source_id"] for row in data.values()} == train,
            "Expected all original source_0 TRAIN stimuli at repeat zero")
    return data


def summarize():
    protocol_ref, scope_ref = reference(*PROTOCOL), reference(*EXACT_SCOPE)
    fold = json.loads(checked(protocol_ref))["tasks"]["4class"]["folds"]["source"][0]
    train = set(fold["train_ids"])
    require(len(train) == 112 and not train & set(fold["validation_ids"]) and fold["train_rows"] == 11200,
            "Original source_0 partition differs")
    scope = json.loads(checked(scope_ref))
    require(scope["status"] == "closed_control_already_tested_exact_current_policy" and scope["current_policy"] == POLICY
            and all(item["exact_current_policy"] and item["exact_current_head_input_circuit"]
                    and item["actual_R1_paths"] == 720 and item["old_control_eligible"]
                    for item in scope["conditions"]), "Need independently bound original archive scope")
    inputs = {1.: reference(*W0)}
    inputs.update({item["contrast_fraction"]: item["endpoint"] for item in scope["conditions"]})
    require(set(inputs) == set(ALPHAS), "Expected exactly three closed arms and W0")
    data = {alpha: endpoints(inputs[alpha], train, alpha) for alpha in ALPHAS}
    baseline = data[1.]
    easy = [i for i, row in baseline.items() if row["noise_level"] in EASY_NOISES]
    focal = {f"{CLASSES[true]}_to_{CLASSES[rival]}": (rival, [i for i, row in baseline.items()
        if row["label"] == true and row["noise_level"] == FOCAL_NOISE])
        for true, rival in ((2, 3), (3, 2))}
    require(len(easy) == 224 and all(len(indices) == 28 for _, indices in focal.values()),
            "Original easy and focal supports differ")
    arms = {}
    for alpha, arm in data.items():
        require(set(arm) == set(baseline), "The physical arms cover different stimuli")
        for i, row in arm.items():
            base = baseline[i]
            require(all(row[key] == base[key] for key in FIELDS)
                    and {k: v for k, v in row["setting"].items() if k not in ("input_compression", "id")}
                    == {k: v for k, v in base["setting"].items() if k != "id"},
                    "Image, seed, slot, mapping or recurrent dynamics changed across arms")
        correct = {i for i in easy if arm[i]["choice"] == baseline[i]["label"]}
        baseline_correct = {i for i in easy if baseline[i]["choice"] == baseline[i]["label"]}
        arms[str(alpha)] = dict(
            actual_paths=len(arm), all_timeouts=sum(row["timeout"] for row in arm.values()),
            all_ties=sum(row["tie"] for row in arm.values()),
            easy_correct=len(correct), easy_correct_loss_vs_W0=len(baseline_correct-correct),
            easy_correct_gain_vs_W0=len(correct-baseline_correct),
            focal={name: dict(paths=len(indices),
                reciprocal_choices=sum(arm[i]["choice"] == rival for i in indices),
                response_counts=dict(Counter(CLASSES[arm[i]["choice"]] if arm[i]["choice"] >= 0
                                            else "tie" if arm[i]["tie"] else "timeout" for i in indices)))
                   for name, (rival, indices) in focal.items()},
        )
    union = {name: dict(images=len(indices),
        reciprocal_reachable_in_any_measured_arm=sum(any(arm[i]["choice"] == rival for arm in data.values())
                                                     for i in indices))
        for name, (rival, indices) in focal.items()}
    return dict(protocol=protocol_ref, exact_archive_scope=scope_ref, endpoints={str(k): v for k, v in inputs.items()},
                context="source_0", train_signature=fold["train_signature"], images_per_arm=560,
                matched_archived_paths=2240, easy_noises=list(EASY_NOISES), easy_images_per_arm=len(easy),
                focal_noise=FOCAL_NOISE, original_policy=POLICY, arms=arms, measured_union_upper_bound=union)


def run(output):
    path = Path(output).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal42 output")
    wall, cpu = perf_counter(), process_time()
    math_proof = exchangeable_proof()
    result = summarize()
    report = dict(schema="goal42_K4_fixed_exchangeable_transfer_measured_union_v1",
                  status="verified_archived_measured_arm_bound", source=reference(__file__),
                  input_transform_source=reference(ROOT / "bridge/input_compression_capsule.py"),
                  matrix_proof=math_proof, **result,
                  bound_scope="An oracle can choose the best measured arm separately for each image. "
                              "The union is an optimistic support bound only for these four actual repeat-zero outcomes. "
                              "It is not a statement about unmeasured coefficients, seeds, adaptive transforms or all Wang circuits.",
                  no_raw_human_rows=True, held_outcomes_read=False, new_simulations=0, new_native_paths=0,
                  process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall,
                  recorded_at=datetime.now(timezone.utc).isoformat())
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")
    return reference(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
