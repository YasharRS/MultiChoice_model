"""Torch-free reports shared by GPU extraction and CPU readout stages."""
from pathlib import Path
import json
import numpy as np

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def paired_changes(report, manifests, representation_dir):
    clean = {s.source_id: i for i, s in enumerate(manifests["test_clean"])}
    result = {}
    for probe, item in report["probes"].items():
        if item["status"] != "validated":
            continue
        directory = Path(representation_dir) / probe
        a = np.load(directory / "predictions_test_clean.npz")
        b = np.load(directory / "predictions_test_noisy.npz")
        # Paths are paired through manifests, never through positional assumptions.
        lookup = np.array([clean[s.source_id] for s in manifests["test_noisy"]])
        levels = np.array([s.noise_level for s in manifests["test_noisy"]])
        result[probe] = {}
        for level in np.unique(levels):
            rows = levels == level
            correct_clean = a["y_pred"][lookup[rows]] == a["y_true"][lookup[rows]]
            correct_noisy = b["y_pred"][rows] == b["y_true"][rows]
            result[probe][str(float(level))] = dict(
                n=int(rows.sum()), accuracy_delta=float(correct_noisy.mean() - correct_clean.mean()),
                prediction_agreement=float(np.mean(a["y_pred"][lookup[rows]] == b["y_pred"][rows])))
    write_json(Path(representation_dir) / "paired_noise_changes.json", result)


def _channel_diagnostics(features, manifests, classes):
    means = np.stack([np.asarray(features["train_clean"])[
        np.array([s.label == c for s in manifests["train_clean"]])].mean(axis=(0, 1))
        for c in range(len(classes))])
    ordered = np.sort(means, axis=0)
    margin = ordered[-1] - ordered[-2]
    silent = np.all(means == 0, axis=0)
    selective = (~silent) & (margin > 1e-9 * np.maximum(1.0, ordered[-1]))
    preferred = np.where(selective, means.argmax(axis=0), -1)
    return dict(training_class_channel_means=means.tolist(),
                preferred_class_from_train=preferred.tolist(),
                preferred_class_counts={name: int((preferred == i).sum()) for i, name in enumerate(classes)},
                silent_channel_count=int(silent.sum()),
                unselective_channel_count=int((~selective).sum()),
                selectivity_margin_from_train=margin.tolist(),
                warning="Channel preferences are train-derived diagnostics; no channel is selected from test labels")


def baseline_comparison(task, profile, representation, report, run_kind):
    """Report the historical control without tuning or asserting unseen data identity."""
    reference = [[36, 0, 0, 0], [1, 34, 1, 0], [0, 0, 36, 0], [0, 2, 0, 34]]
    if (task, profile, representation, run_kind) != (
            "4class", "v31_reference", "temporal_potentials", "full"):
        return {"status": "not_applicable", "note": "No historical score target for this condition"}
    metrics = report["probes"]["legacy_lr"].get("evaluations", {}).get("test_clean")
    if not metrics:
        return {"status": "unavailable", "reason": "Legacy LR did not produce a valid clean evaluation"}
    matches = metrics["n"] == 144 and metrics["confusion_matrix"] == reference
    return dict(status="matches_historical_confusion" if matches else "investigate_difference",
                reference_accuracy=140 / 144, reference_confusion=reference,
                observed_accuracy=metrics["accuracy"],
                historical_data_bytes_independently_verified=False,
                note="A score match alone does not verify historical dataset identity. "
                     "Investigate provenance/implementation differences; never tune on TEST to match the reference.")

