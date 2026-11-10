"""Register and inspect one causal K4 input-adaptation hypothesis on CPU only."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.human_spike_bridge import evidence, diagnostic_probabilities, choice_summary
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read, sha

WORK = ROOT.parent / "work"
INSPECTION = WORK / "pooled_human_fit_20261111_v37/K4_dual_input_inspection_01.json"
MAPPING = "03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c"
SOURCES = ("tools/probe_goal37_k4_persistence.py",
           "behavioral/research/human_spike_bridge.py")
PREFIXES = (5, 10, 15, 20, 25, 30)
EPSILON = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve()
    require(bind(path) == binding, "Frozen input bytes changed: " + path.name)
    return path


def innovations(values):
    """Positive change of class evidence. These values are not spike counts."""
    e = np.asarray(values)
    require(e.dtype == np.float64 and e.ndim == 3 and e.shape[1:] == (30, 4)
            and np.isfinite(e).all() and np.all(e >= 0), "Finite nonnegative K4 evidence required")
    before = np.concatenate((np.zeros_like(e[:, :1]), e[:, :-1]), axis=1)
    return np.maximum(e - before, 0.0)


def clean_gain(features, prior, lengths):
    original, changed, count = 0.0, 0.0, 0
    for start in range(0, len(features), 64):
        current = evidence(features[start:start + 64], prior)
        original += float(np.einsum("ntk,t->", current, lengths))
        changed += float(np.einsum("ntk,t->", innovations(current), lengths))
        count += len(current)
    require(count == 1496 and original > 0 and changed > 0, "Full clean visual TRAIN scaling required")
    return dict(global_gain_factor=original / changed, images=count,
                baseline_mean_integral=original / count, adapted_mean_integral=changed / count)


def register(output, inspection=INSPECTION):
    started, cpu_started = time.monotonic(), time.process_time()
    output, inspection = Path(output).resolve(), Path(inspection).resolve()
    require(not output.exists(), "Preserve the existing prospective persistence registration")
    inspected = read(inspection)
    require(inspected["status"] == "verified_inputs_no_fit" and inspected["task"] == "4class",
            "Verified frozen K4 input inspection required")
    plan = read(checked(inspected["worker_plan"]))
    features = plan["features"]
    for key in ("phi", "clean_phi", "prior", "fixed_basis_manifest", "fixed_visual_mapping", "spike_cache_proof"):
        checked(features[key])
    require(features["fixed_visual_mapping"]["sha256"] == MAPPING,
            "The protected visual TRAIN head03ab is required")
    protocol = read(checked(inspected["protocol"]))
    context, = [row for row in plan["contexts"] if row["name"] == "source_0"]
    checked(context["targets"])  # Hash the file without opening its target arrays.
    parent = Path(features["fixed_visual_mapping"]["path"]).parent / "manifest.json"
    frozen = read(parent)
    case = frozen["cases"]["causal-kernel"]
    require(case["mapping_sha256"] == MAPPING and case["positive_scale95"] == features["baseline_scale95"],
            "Original frozen head and static clean TRAIN q95 differ")
    # Split paths are relative to the frozen evidence directory itself.
    noisy = parent.parent / case["splits"]["test_noisy"]["relative_path"]
    require(sha(noisy) == case["splits"]["test_noisy"]["sha256"], "Frozen noisy evidence differs")
    clean = np.load(features["clean_phi"]["path"], mmap_mode="r", allow_pickle=False)
    prior = np.load(features["prior"]["path"], allow_pickle=False)
    lengths = np.asarray(features["lengths_s"], dtype=np.float64)
    scaling = clean_gain(clean, prior, lengths)
    result = dict(
        schema="goal37_K4_persistence_probe_registration_v1", recorded_at=datetime.now(timezone.utc).isoformat(),
        task="4class", context="source_0", inspection=bind(inspection),
        prepared_manifest=inspected["prepared_manifest"], worker_plan=inspected["worker_plan"],
        protocol=inspected["protocol"], targets=context["targets"], frozen_capsule=bind(parent),
        frozen_noisy_evidence=bind(noisy), features={key: features[key] for key in
            ("phi", "clean_phi", "prior", "fixed_basis_manifest", "fixed_visual_mapping", "spike_cache_proof")},
        source_sha256={name: sha(ROOT / name) for name in SOURCES},
        original_TRAIN_signature=protocol["tasks"]["4class"]["folds"]["source"][0]["train_signature"],
        formula="q_t=max(0,e_t-e_(t-1)),e_-1=0;one_global_clean_visual_TRAIN_mean_integral_gain",
        scaling=scaling, old_positive_scale95=features["baseline_scale95"], native_gain_multiplier=8.0,
        lengths_s=lengths.tolist(), dt_ms=0.1, modeled_input_ms=[50, 1050], classes=features["classes"],
        diagnostic_gate="Lower fractional JSD,accuracyMAE andCE;no increase in zero/tie;positive recall everyclass;argmax abovechance;validHz",
        CE_log_floor=EPSILON, human_outcomes_opened=False, held_outcomes_read=False,
        raw_humans_uploaded=False, SNN_retrained=False, connector_refitted=False, Wang_simulated=False,
        baseline_evidence_source="authoritative frozen03ab cached evidence, copied byte-exact",
        independent_phi_reconstruction_check=dict(rtol=1e-12, atol=1e-12),
        registration_process_seconds=time.process_time() - cpu_started,
        registration_wall_seconds=time.monotonic() - started,
        scope="New post-head input-adaptation diagnostic; fixed RFF and weights. No claim that q counts spike events.")
    write_json(output, result)
    return result


def image_diagnostics(values, lengths):
    mass = np.cumsum(values * np.asarray(lengths)[None, :, None], axis=1)
    score = mass[:, -1]
    zero = score.sum(axis=1) == 0
    ties = ~zero & ((score == score.max(axis=1, keepdims=True)).sum(axis=1) > 1)
    winner = score.argmax(axis=1)
    winner[zero | ties] = -1
    ranks = 1 + (score[:, None, :] > score[:, :, None]).sum(axis=-1)
    prefix = mass[:, np.array(PREFIXES) - 1]
    prefix_winner = prefix.argmax(axis=-1)
    invalid = (prefix.sum(axis=-1) == 0) | ((prefix == prefix.max(axis=-1, keepdims=True)).sum(axis=-1) > 1)
    prefix_winner[invalid] = -1
    return dict(integrated_evidence=score, winner=winner, rank_per_class=ranks,
                zero=zero, ties=ties, prefix_winner=prefix_winner)


def summarize(counts, values, labels, noise, lengths):
    probabilities = diagnostic_probabilities(values, lengths)
    summary = choice_summary(counts, probabilities, labels, noise)
    image = image_diagnostics(values, lengths)
    total = counts.sum(axis=1)
    targets = counts / total[:, None]
    ce_image = -(targets * np.log(np.maximum(probabilities[:, :4], EPSILON))).sum(axis=1)
    ce_groups = []
    conditions = []
    recalls = []
    for level, label in summary["groups"]:
        ids = (labels == label) & (noise == level)
        ce_groups.append(float(ce_image[ids].mean()))
        conditions.append(dict(noise=level, label=label, images=int(ids.sum()),
            fractional_CE=ce_groups[-1], argmax_accuracy=float(np.mean(image["winner"][ids] == label)),
            zero_fraction=float(np.mean(image["zero"][ids])), tie_fraction=float(np.mean(image["ties"][ids])),
            baseline_units_mean_total_integral=float(image["integrated_evidence"][ids].sum(axis=1).mean())))
    for label in range(4):
        recalls.append(float(np.mean(image["winner"][labels == label] == label)))
    summary.update(fractional_CE=float(np.mean(ce_groups)), zero_fraction=float(image["zero"].mean()),
                   tie_fraction=float(image["ties"].mean()), argmax_recall=recalls,
                   argmax_balanced_accuracy=float(np.mean(recalls)), conditions=conditions)
    return summary, image, probabilities


def run(registration, output):
    started, cpu_started = time.monotonic(), time.process_time()
    registration, output = Path(registration).resolve(), Path(output).resolve()
    require(not output.exists(), "Use a fresh persistence diagnostic output directory")
    reg = read(registration)
    require(reg["schema"] == "goal37_K4_persistence_probe_registration_v1"
            and reg["context"] == "source_0" and reg["features"]["fixed_visual_mapping"]["sha256"] == MAPPING,
            "The prospective fixed K4 persistence diagnostic is required")
    for name, digest in reg["source_sha256"].items():
        require(sha(ROOT / name) == digest, "Registered diagnostic code changed")
    for key in ("inspection", "prepared_manifest", "worker_plan", "protocol", "targets",
                "frozen_capsule", "frozen_noisy_evidence"):
        checked(reg[key])
    for binding in reg["features"].values():
        checked(binding)
    plan = read(reg["worker_plan"]["path"])
    f = plan["features"]
    fold = read(reg["protocol"]["path"])["tasks"]["4class"]["folds"]["source"][0]
    require(fold["train_signature"] == reg["original_TRAIN_signature"], "Original source_0 membership changed")
    allowed = set(fold["train_ids"])
    indices = np.array([i for i, row in enumerate(f["samples"]) if row["source_id"] in allowed])
    require(len(indices) == 560, "All original source_0 noisy TRAIN images required")
    lengths = np.asarray(reg["lengths_s"])
    clean = np.load(f["clean_phi"]["path"], mmap_mode="r", allow_pickle=False)
    prior = np.load(f["prior"]["path"], allow_pickle=False)
    require(clean_gain(clean, prior, lengths) == reg["scaling"], "TRAIN-only global scale replay differs")
    phi = np.load(f["phi"]["path"], mmap_mode="r", allow_pickle=False)
    reconstructed = evidence(phi[indices], prior)
    with np.load(reg["frozen_noisy_evidence"]["path"], allow_pickle=False) as old:
        baseline = old["evidence"][indices].copy()
    tolerance = reg["independent_phi_reconstruction_check"]
    require(np.allclose(reconstructed, baseline, **tolerance), "Frozen head evidence reconstruction differs")
    reconstruction_error = float(np.max(np.abs(reconstructed - baseline)))
    changed = innovations(baseline) * reg["scaling"]["global_gain_factor"]
    native_gain = 40 * reg["native_gain_multiplier"] / reg["old_positive_scale95"]
    maximum = float(changed.max() * native_gain)
    domain_ok = bool(maximum * reg["dt_ms"] / 1000 <= 1)
    output.mkdir(parents=True)
    # Everything above uses only stimulus identity or visual TRAIN quantities.
    with np.load(reg["targets"]["path"], allow_pickle=False) as targets:
        counts = targets["full"].copy()
    require(counts.shape == (720, 4) and set(np.flatnonzero(counts.sum(axis=1) > 0)) == set(indices),
            "Target support differs from original source_0 TRAIN")
    counts = counts[indices]
    labels = np.array([f["samples"][i]["label"] for i in indices])
    noise = np.array([f["samples"][i]["noise_level"] for i in indices])
    base_summary, base_image, base_prob = summarize(counts, baseline, labels, noise, lengths)
    new_summary, new_image, new_prob = summarize(counts, changed, labels, noise, lengths)
    gate = dict(
        lower_JSD=new_summary["choice_jsd"] < base_summary["choice_jsd"] - 1e-12,
        lower_accuracy_error=new_summary["accuracy_mae"] < base_summary["accuracy_mae"] - 1e-12,
        lower_CE=new_summary["fractional_CE"] < base_summary["fractional_CE"] - 1e-12,
        no_more_zero=new_summary["zero_fraction"] <= base_summary["zero_fraction"],
        no_more_ties=new_summary["tie_fraction"] <= base_summary["tie_fraction"],
        all_class_recall_positive=min(new_summary["argmax_recall"]) > 0,
        above_chance=new_summary["argmax_balanced_accuracy"] > .25, native_Hz_valid=domain_ok)
    arrays = dict(image_indices=indices, labels=labels, noise=noise,
                  baseline_evidence=baseline, adapted_evidence=changed,
                  baseline_probabilities=base_prob, adapted_probabilities=new_prob)
    for arm, values in (("baseline", base_image), ("adapted", new_image)):
        arrays.update({arm + "_" + key: value for key, value in values.items()})
    payload = output / "image_diagnostics.npz"
    np.savez_compressed(payload, **arrays)
    result = dict(
        schema="goal37_K4_persistence_CPU_diagnostic_v1", status="diagnostic_complete",
        registration=bind(registration), baseline=base_summary, adapted=new_summary, diagnostic_guards=gate,
        supports_prospective_native_review=all(gate.values()), native_eligible=False,
        exact_frozen_baseline_reproduced=True, original_ownTRAIN_images=560,
        independent_reconstruction_max_absolute_error=reconstruction_error,
        independent_reconstruction_tolerance=tolerance,
        human_TRAIN_rows=fold["train_rows"], classes=f["classes"], prefixes=list(PREFIXES),
        scaling=reg["scaling"], maximum_adapted_Hz=maximum,
        maximum_native_step_probability=maximum * reg["dt_ms"] / 1000, Hz_domain_valid=domain_ok,
        native_domain_violation_action="Reject before GPU; no clipping",
        evidence_mean_integral_matched_only_on_clean_visual_TRAIN=True,
        image_or_noise_normalization=False, new_fits=0, new_native_paths=0, new_remote_submissions=0,
        held_outcomes_read=False, SNN_retrained=False, Wang_simulated=False, time_or_confidence_fitted=False,
        image_diagnostics=bind(payload), actual_process_seconds=time.process_time() - cpu_started,
        wall_seconds=time.monotonic() - started,
        interpretation="Fractional evidence and argmax diagnostics only; no simulated Wang choices, decision times or confidence.")
    write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("register")
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--inspection", type=Path, default=INSPECTION)
    execute = sub.add_parser("run")
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    value = register(args.output, args.inspection) if args.action == "register" else run(args.registration, args.output)
    print(json.dumps(dict(status=value.get("status", "registered_before_human_outcomes"),
                          supports_prospective_native_review=value.get("supports_prospective_native_review", False))))
