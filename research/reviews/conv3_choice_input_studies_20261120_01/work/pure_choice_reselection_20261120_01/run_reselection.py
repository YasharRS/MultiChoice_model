"""Reselect equal-spike pools on every requested image; preserve prior results."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np

from pure_optimizer import (MAX_TOTAL, correlation, optimize, prepare,
                            refit_weights_same_objective, starts, verify_moments)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "output/noise_group_competition_20261120_01"
OUT = ROOT / "output/pure_choice_reselection_20261120_01"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(score, target, noise, classes):
    winners = np.isclose(score, score.max(1, keepdims=True), atol=1e-12, rtol=1e-12)
    ties = winners.sum(1) > 1
    strict = np.where(ties, 0., target[np.arange(len(target)), score.argmax(1)])
    random_ties = (target*winners).sum(1)/winners.sum(1)
    return dict(input_Pearson_r=correlation(score, target),
                strict_choice_agreement=float(strict.mean()),
                uniform_random_tie_choice_agreement=float(random_ties.mean()),
                tied_images=int(ties.sum()),
                by_noise=[dict(noise_percent=round(float(level)*100), images=int((noise == level).sum()),
                               input_Pearson_r=correlation(score[noise == level], target[noise == level]))
                          for level in np.unique(noise)],
                by_option=[dict(option=name, input_Pearson_r=correlation(score[:, c], target[:, c]))
                           for c, name in enumerate(classes)])


def run(task):
    started = time.monotonic()
    folder = OUT/task
    folder.mkdir(parents=True, exist_ok=True)
    previous = SOURCE/task
    old_report = read(previous/"report.json")
    provenance = read(ROOT/"output/human_choice_conv3_20261120_01"/task/"input_provenance.json")
    paths = [previous/"report.json", previous/"pooled_zero_bias_pools.json",
             previous/"pooled_zero_bias_input.npz", previous/"all_image_comparison.npz",
             Path(old_report["source_activity"]), Path(provenance["human_dataset"])]
    old_hashes = {str(path): digest(path) for path in paths}
    assert old_hashes[str(paths[-2])] == old_report["source_activity_sha256"]
    assert old_hashes[str(paths[-1])] == provenance["human_dataset_sha256"]
    old_groups = read(previous/"pooled_zero_bias_pools.json")
    with np.load(paths[-2], allow_pickle=False) as z:
        first = z["first_bin"]
        checkpoint = str(z["checkpoint_sha256"].item())
        activation = str(z["activation_sha256"].item())
    with np.load(previous/"all_image_comparison.npz", allow_pickle=False) as z:
        target, noise, labels = z["human_choice_fraction"], z["noise"], z["labels"]
        classes, source_id = z["classes"].tolist(), z["source_id"]
    assert len(first) == {"3class": 540, "4class": 720}[task]
    binary = first > 0
    p = prepare(binary, target)
    write(folder/"candidate_scan.json", dict(scanned_neurons=90000,
          eligibility="Nonconstant first-event activity; event probability conditional on the human choosing this option strictly exceeds that for every rival, on all images together.",
          candidate_counts=dict(zip(classes, map(len, p["ids"]))),
          duplicate_activity_patterns_retained_as_distinct_physical_neurons=True))
    print(json.dumps(dict(task=task, stage="scan_complete", candidates=list(map(len, p["ids"])))), flush=True)
    identity = dict(optimizer_sha256=digest(HERE/"pure_optimizer.py"),
                    activity_sha256=old_report["source_activity_sha256"],
                    target_sha256=digest(previous/"all_image_comparison.npz"))
    outcomes = []

    def notify(progress):
        print(json.dumps(dict(task=task, **progress)), flush=True)
        write(HERE/f"progress_{task}.json", dict(status="running", **progress))

    for name, initial in starts(p, old_groups):
        checkpoint_path = folder/"search_starts"/f"{name}.json"
        if checkpoint_path.exists():
            saved = read(checkpoint_path)
            assert saved["identity"] == identity
            outcomes.append(saved["result"])
            continue
        found = optimize(p, initial, name, notify)
        result = {key: value for key, value in found.items() if key != "counts"}
        write(checkpoint_path, dict(identity=identity, result=result))
        outcomes.append(result)
        print(json.dumps(dict(task=task, stage="start_complete", name=name, r=result["r"],
                              counts=list(map(len, result["supports"])), elapsed_s=result["elapsed_s"])), flush=True)
    best = max(outcomes, key=lambda result: (result["r"], -sum(map(len, result["supports"]))))
    selected = [p["ids"][c][best["supports"][c]] for c in range(p["k"])]
    pure = np.column_stack([binary[:, ids].sum(1) for ids in selected])
    assert abs(correlation(pure, target)-best["r"]) < 1e-12
    print(json.dumps(dict(task=task, stage="same_objective_weight_refit", counts=list(map(len, selected)))), flush=True)
    fitted = refit_weights_same_objective(binary, target, selected)
    with np.load(previous/"pooled_zero_bias_input.npz", allow_pickle=False) as z:
        old_weighted = z["nonnegative_final_input"]
    old_equal = np.column_stack([binary[:, group["neuron_ids_0"]].sum(1) for group in old_groups])
    arms = dict(previous_weighted_no_bias=old_weighted, previous_support_equal_no_bias=old_equal,
                reselected_pure_no_bias=pure, same_reselected_support_weighted_Pearson_no_bias=fitted["scores"])
    scores = {name: metrics(value, target, noise, classes) for name, value in arms.items()}
    pools, rows = [], []
    weights_archive = dict(classes=np.array(classes), geometry=np.array([30, 400, 15, 15]),
                           checkpoint_sha256=np.array(checkpoint), activation_sha256=np.array(activation),
                           bias_is_zero=np.array(True), nominal_noise_required=np.array(False),
                           coefficients_are_all_one=np.array(True))
    pure_bins = np.zeros((len(first), 30, p["k"]), dtype=np.int32)
    weighted_bins = np.zeros_like(pure_bins, dtype=float)
    for c, (name, ids) in enumerate(zip(classes, selected)):
        pools.append(dict(option=name, neuron_count=len(ids), neuron_ids_0=ids.tolist(),
                          coefficient_for_every_neuron=1, bias=0))
        weights_archive[f"{name}_neuron_ids_0"] = ids
        for b in range(1, 31):
            events = first[:, ids] == b
            pure_bins[:, b-1, c] = events.sum(1)
            weighted_bins[:, b-1, c] = events @ fitted["weights"][c]
        for j, neuron in enumerate(ids):
            channel, remainder = divmod(int(neuron), 225)
            yy, xx = divmod(remainder, 15)
            rival = np.delete(p["conditional_means"], c, axis=0)[:, neuron].max()
            rows.append(dict(task=task, option=name, neuron_id_0=int(neuron), channel_0=channel,
                             y_0=yy, x_0=xx, pure_coefficient=1, bias=0,
                             event_probability_given_human_option=float(p["conditional_means"][c, neuron]),
                             maximum_rival_conditional_event_probability=float(rival),
                             positive_selectivity_margin=float(p["conditional_means"][c, neuron]-rival),
                             same_objective_refit_weight=float(fitted["weights"][c][j])))
    np.testing.assert_array_equal(pure_bins.sum(1), pure)
    np.testing.assert_allclose(weighted_bins.sum(1), fitted["scores"], rtol=0, atol=2e-12)
    np.savez_compressed(folder/"pure_pools.npz", **weights_archive)
    np.savez_compressed(folder/"all_image_inputs.npz", classes=np.array(classes), noise=noise,
                        labels=labels, source_id=source_id, human_choice_fraction=target,
                        pure_first_event_by_bin=pure_bins, weighted_refit_first_event_by_bin=weighted_bins, **arms)
    write(folder/"pure_pools.json", pools)
    csv_write(folder/"selected_neurons.csv", rows)
    write(folder/"weighted_same_objective.json", dict(bias=0, objective="Pearson on the same new supports",
          KKT_residual=fitted["KKT_residual"], residual_norm=fitted["residual_norm"],
          pools=[dict(option=name, neuron_ids_0=ids.tolist(), weights=weights.tolist())
                 for name, ids, weights in zip(classes, selected, fitted["weights"])]))
    for path in paths:
        assert digest(path) == old_hashes[str(path)]
    report = dict(status="complete_verified", task=task, images=len(first), classes=classes,
                  metrics=scores, best_search_start=best["name"], selected_counts=dict(zip(classes, map(len, selected))),
                  candidates=dict(zip(classes, map(len, p["ids"]))), optimization_audit=best["audit"],
                  tested_starts=[dict(name=result["name"], r=result["r"], counts=list(map(len, result["supports"])))
                                 for result in outcomes],
                  primary_objective="Pearson between image-option summed first-event input and human image-option choice fractions; no Softmax.",
                  fit_scope="All original 540/720 images, all five noise levels together; same fixed option-specific pools for every noise.",
                  choice_only=True, DT_RT_confidence_not_used=True, no_new_SNN_or_Wang_or_Gaussian_Poisson_run=True,
                  pure_coefficients=1, pure_bias=0, pool_size_normalization=False,
                  constant_activity_candidates_excluded=True, maximum_total_pool_size=MAX_TOTAL,
                  global_combinatorial_optimum_not_claimed=True,
                  weighted_comparator_note="Previous weighted pools were trained for Softmax choice cross-entropy. The same-new-support NNLS refit targets Pearson directly, preventing an objective-mismatch interpretation.",
                  previous_files_unchanged=True, original_source_sha256=old_hashes,
                  checkpoint_sha256=checkpoint, activation_sha256=activation,
                  all_spatial_neurons_scanned=90000, runtime_s=time.monotonic()-started,
                  optimizer_sha256=digest(HERE/"pure_optimizer.py"), runner_sha256=digest(Path(__file__)))
    write(folder/"report.json", report)
    print(json.dumps(dict(task=task, stage="complete", metrics={key: value["input_Pearson_r"] for key, value in scores.items()},
                          selected_counts=report["selected_counts"], elapsed_s=report["runtime_s"])), flush=True)
    return report


def main():
    parser = ArgumentParser()
    parser.add_argument("--task", choices=("3class", "4class", "both"), default="both")
    args = parser.parse_args()
    write(OUT/"optimizer_verification.json", verify_moments())
    for task in (("3class", "4class") if args.task == "both" else (args.task,)):
        run(task)


if __name__ == "__main__":
    main()
