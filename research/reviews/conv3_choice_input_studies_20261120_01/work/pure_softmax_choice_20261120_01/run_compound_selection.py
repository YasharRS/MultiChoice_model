"""Fit unit-weight Softmax pools to all requested human-choice image records."""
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
from scipy.special import softmax, rel_entr

from softmax_pool_optimizer import (MAX_TOTAL, prepare, optimize, starts,
                                    weighted_same_support, verify_exact_deltas)
from expanded_candidates import prepare as prepare_expanded, expanded_starts
from compound_optimizer import optimize_compound, verify_compound_pairs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/"output/noise_group_competition_20261120_01"
PEARSON = ROOT/"output/pure_choice_reselection_20261120_01"
STRICT = ROOT/"output/pure_softmax_choice_20261120_01/expanded_candidates"
OUT = ROOT/"output/pure_softmax_choice_20261120_01/compound_search"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix+".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    partial.replace(path)


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-15 and b.std() > 1e-15 else None


def metrics(score, probability, target, noise, labels, classes):
    maximum = score.max(1, keepdims=True)
    leaders = np.isclose(score, maximum, atol=1e-12, rtol=1e-12)
    tied = leaders.sum(1) > 1
    agreement = (target*leaders).sum(1)/leaders.sum(1)
    strict = np.where(tied, 0., target[np.arange(len(target)), score.argmax(1)])
    entropy = float(-np.sum(target*np.log(np.maximum(target, 1e-300)), axis=1).mean())
    ce = float(-np.sum(target*np.log(np.maximum(probability, 1e-300)), axis=1).mean())
    cells, by_noise = [], []
    for level in np.unique(noise):
        use = noise == level
        by_noise.append(dict(noise_percent=round(float(level)*100), images=int(use.sum()),
                             probability_Pearson_r=corr(probability[use], target[use]),
                             input_Pearson_r=corr(score[use], target[use]),
                             cross_entropy_nats=float(-np.sum(target[use]*np.log(np.maximum(probability[use], 1e-300)), axis=1).mean()),
                             Brier=float(np.square(probability[use]-target[use]).sum(1).mean()),
                             uniform_tie_choice_agreement=float(agreement[use].mean())))
        for c, name in enumerate(classes):
            keep = use & (labels == c)
            pp, hh = probability[keep].mean(0), target[keep].mean(0)
            mid = (pp+hh)/2
            cells.append(dict(noise_percent=round(float(level)*100), true_class=name,
                              JSD_bits=float((rel_entr(pp, mid).sum()+rel_entr(hh, mid).sum())/(2*np.log(2)))))
    return dict(probability_Pearson_r=corr(probability, target), input_Pearson_r=corr(score, target),
                cross_entropy_nats=ce, human_entropy_nats=entropy, KL_nats=ce-entropy,
                Brier=float(np.square(probability-target).sum(1).mean()),
                strict_choice_agreement=float(strict.mean()),
                uniform_tie_choice_agreement=float(agreement.mean()), tied_images=int(tied.sum()),
                mean_class_noise_JSD_bits=float(np.mean([cell["JSD_bits"] for cell in cells])),
                empirical_best_deterministic_agreement=float(target.max(1).mean()),
                by_noise=by_noise,
                by_option=[dict(option=name, probability_Pearson_r=corr(probability[:, c], target[:, c]),
                                input_Pearson_r=corr(score[:, c], target[:, c])) for c, name in enumerate(classes)])


def run(task):
    started = time.monotonic()
    folder = OUT/task
    folder.mkdir(parents=True, exist_ok=True)
    old_report = read(OLD/task/"report.json")
    provenance = read(ROOT/"output/human_choice_conv3_20261120_01"/task/"input_provenance.json")
    paths = [OLD/task/"report.json", OLD/task/"pooled_zero_bias_pools.json",
             OLD/task/"pooled_zero_bias_input.npz", OLD/task/"all_image_comparison.npz",
             PEARSON/task/"pure_pools.json", Path(old_report["source_activity"]),
             Path(provenance["human_dataset"]), STRICT/task/"pure_softmax_pools.json"]
    original_hashes = {str(path): digest(path) for path in paths}
    assert original_hashes[str(paths[-3])] == old_report["source_activity_sha256"]
    assert original_hashes[str(paths[-2])] == provenance["human_dataset_sha256"]
    with np.load(paths[-3], allow_pickle=False) as z:
        first = z["first_bin"]
        checkpoint = str(z["checkpoint_sha256"].item())
        activation = str(z["activation_sha256"].item())
    with np.load(OLD/task/"all_image_comparison.npz", allow_pickle=False) as z:
        target, noise, labels = z["human_choice_fraction"], z["noise"], z["labels"]
        source_id, classes = z["source_id"], z["classes"].tolist()
    assert first.shape == ({"3class": 540, "4class": 720}[task], 90000)
    binary = first > 0
    old_pools, pearson_pools = read(paths[1]), read(paths[4])
    p = prepare_expanded(binary, target, noise)
    strict_softmax_pools = read(paths[-1])
    assert all(set(group["neuron_ids_0"]).issubset(set(p["ids"][c].tolist()))
               for c, group in enumerate(old_pools))
    write(folder/"candidate_scan.json", dict(scanned_neurons=90000,
          candidate_counts=dict(zip(classes, map(len, p["ids"]))),
          eligibility="Nonconstant activity, strictly selective for the human-chosen response option globally OR within at least one noise level. Noise is used for fit-time qualification only; inference pools are fixed across noises.",
          all_physical_duplicate_patterns_retained=True))
    identity = dict(optimizer_sha256=digest(HERE/"softmax_pool_optimizer.py"),
                    candidate_code_sha256=digest(HERE/"expanded_candidates.py"),
                    compound_code_sha256=digest(HERE/"compound_optimizer.py"),
                    activity_sha256=old_report["source_activity_sha256"],
                    target_sha256=digest(OLD/task/"all_image_comparison.npz"))
    print(json.dumps(dict(task=task, stage="candidate_scan_complete", candidates=list(map(len, p["ids"])))), flush=True)

    def notify(progress):
        print(json.dumps(dict(task=task, **progress)), flush=True)
        write(HERE/f"progress_{task}.json", dict(status="running", **progress))

    outcomes = []
    where = [{int(v): i for i, v in enumerate(ids)} for ids in p["ids"]]
    seed = [{where[c][int(v)] for v in group["neuron_ids_0"]} for c, group in enumerate(strict_softmax_pools)]
    for name, seed in [("compound_refinement_of_best_expanded", seed)]:
        checkpoint_path = folder/"search_starts"/f"{name}.json"
        if checkpoint_path.exists():
            saved = read(checkpoint_path)
            assert saved["identity"] == identity
            result = saved["result"]
        else:
            result = optimize_compound(p, seed, name, notify)
            write(checkpoint_path, dict(identity=identity, result=result))
        outcomes.append(result)
        print(json.dumps(dict(task=task, stage="start_complete", name=name,
                              cross_entropy=result["cross_entropy"], counts=list(map(len, result["supports"])),
                              elapsed_s=result["elapsed_s"])), flush=True)
    best = min(outcomes, key=lambda result: (result["cross_entropy"], sum(map(len, result["supports"]))))
    selected = [p["ids"][c][best["supports"][c]] for c in range(p["k"])]
    pure = np.column_stack([binary[:, ids].sum(1) for ids in selected])
    fitted = weighted_same_support(binary, target, selected)
    with np.load(OLD/task/"pooled_zero_bias_input.npz", allow_pickle=False) as z:
        old_weighted = z["nonnegative_final_input"]
        old_probability = z["human_choice_probability"]
    old_equal = np.column_stack([binary[:, group["neuron_ids_0"]].sum(1) for group in old_pools])
    pearson_equal = np.column_stack([binary[:, group["neuron_ids_0"]].sum(1) for group in pearson_pools])
    arms = dict(previous_weighted_Softmax_zero_bias=old_weighted,
                previous_weighted_support_equal_sum_zero_bias=old_equal,
                previous_Pearson_selected_pure_zero_bias=pearson_equal,
                new_Softmax_selected_pure_zero_bias=pure,
                same_new_support_weighted_Softmax_zero_bias=fitted["score"])
    probabilities = {name: softmax(score, axis=1) for name, score in arms.items()}
    np.testing.assert_allclose(probabilities["previous_weighted_Softmax_zero_bias"], old_probability, atol=1e-12, rtol=0)
    results = {name: metrics(score, probabilities[name], target, noise, labels, classes)
               for name, score in arms.items()}
    assert abs(results["new_Softmax_selected_pure_zero_bias"]["cross_entropy_nats"]-best["cross_entropy"]) < 2e-12
    model = dict(classes=np.array(classes), geometry=np.array([30, 400, 15, 15]),
                 checkpoint_sha256=np.array(checkpoint), activation_sha256=np.array(activation),
                 bias_is_zero=np.array(True), coefficients_are_all_one=np.array(True),
                 nominal_noise_required=np.array(False), softmax_temperature=np.array(1.),
                 pool_size_normalization=np.array(False))
    pools, rows = [], []
    bins = np.zeros((len(first), 30, p["k"]), dtype=np.int32)
    weighted_bins = np.zeros_like(bins, dtype=float)
    for c, (name, ids) in enumerate(zip(classes, selected)):
        model[f"{name}_neuron_ids_0"] = ids
        pools.append(dict(option=name, neuron_ids_0=ids.tolist(), neuron_count=len(ids),
                          coefficient_for_every_neuron=1, bias=0))
        for b in range(1, 31):
            event = first[:, ids] == b
            bins[:, b-1, c] = event.sum(1)
            weighted_bins[:, b-1, c] = event @ fitted["weights"][c]
        for j, neuron in enumerate(ids):
            channel, position = divmod(int(neuron), 225)
            yy, xx = divmod(position, 15)
            own = p["conditional_means"][c, neuron]
            rival = np.delete(p["conditional_means"], c, axis=0)[:, neuron].max()
            local_index = int(np.searchsorted(p["ids"][c], neuron))
            rows.append(dict(task=task, option=name, neuron_id_0=int(neuron), channel_0=channel,
                             y_0=yy, x_0=xx, coefficient=1, bias=0,
                             event_probability_given_human_option=float(own),
                             maximum_rival_conditional_event_probability=float(rival),
                             global_selectivity_margin=float(own-rival),
                             maximum_global_or_within_noise_selectivity_margin=float(p["margins"][c][local_index]),
                             qualifying_noise_percent=int(p["qualifying_noise_percent"][c][local_index]),
                             secondary_weighted_Softmax_refit_weight=float(fitted["weights"][c][j])))
    np.testing.assert_array_equal(bins.sum(1), pure)
    np.testing.assert_allclose(weighted_bins.sum(1), fitted["score"], atol=2e-12, rtol=0)
    np.savez_compressed(folder/"pure_softmax_pools.npz", **model)
    np.savez_compressed(folder/"all_image_inputs.npz", classes=np.array(classes), noise=noise,
                        labels=labels, source_id=source_id, human_choice_fraction=target,
                        pure_first_event_by_bin=bins, secondary_weighted_first_event_by_bin=weighted_bins,
                        **arms, **{name+"_probability": value for name, value in probabilities.items()})
    write(folder/"pure_softmax_pools.json", pools)
    with (folder/"selected_neurons.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(folder/"secondary_weighted_same_support.json", dict(bias=0,
          objective="Unregularized Softmax human-choice cross entropy on the same new supports",
          KKT_residual=fitted["KKT_residual"], iterations=fitted["iterations"],
          pools=[dict(option=name, neuron_ids_0=ids.tolist(), weights=weights.tolist())
                 for name, ids, weights in zip(classes, selected, fitted["weights"])]))
    for path in paths:
        assert digest(path) == original_hashes[str(path)]
    report = dict(status="complete_verified", task=task, images=len(first), classes=classes,
                  metrics=results, selected_counts=dict(zip(classes, map(len, selected))),
                  best_search_start=best["name"], optimization_audit=best["audit"],
                  tested_starts=[dict(name=v["name"], cross_entropy=v["cross_entropy"],
                                      counts=list(map(len, v["supports"]))) for v in outcomes],
                  objective="Mean Softmax cross entropy against the empirical human choice fraction per image; fixed temperature 1.",
                  pure_coefficients=1, pure_bias=0, fitted_gain_or_temperature=False,
                  pool_size_normalization=False, fixed_pool_for_all_noise_levels=True,
                  nominal_noise_required_at_inference=False,
                  choice_only_targets=True, DT_RT_confidence_targets_used=False,
                  fit_scope="All original images and available human choices; no new holdout requirement.",
                  all_spatial_neurons_scanned=90000, candidate_counts=dict(zip(classes, map(len, p["ids"]))),
                  eligibility_same_as_previous_pure_Pearson_selection=False,
                  eligibility="Globally or at least one noise-level human-choice selective; same final pool at all noises.",
                  retains_every_old_weighted_neuron_as_candidate=True,
                  duplicate_activity_patterns_preserved=True, constant_activity_candidates_excluded=True,
                  global_combinatorial_optimum_not_claimed=True, maximum_total_pool_size=MAX_TOTAL,
                  secondary_weighted_refit_is_separate=True,
                  no_new_SNN_Wang_or_Gaussian_Poisson_run=True,
                  checkpoint_sha256=checkpoint, activation_sha256=activation,
                  old_sources_unchanged=True, original_source_sha256=original_hashes,
                  optimizer_sha256=digest(HERE/"softmax_pool_optimizer.py"),
                  candidate_code_sha256=digest(HERE/"expanded_candidates.py"),
                  compound_code_sha256=digest(HERE/"compound_optimizer.py"),
                  runner_sha256=digest(Path(__file__)), runtime_s=time.monotonic()-started)
    write(folder/"report.json", report)
    write(HERE/f"progress_{task}.json", dict(status="complete_verified", counts=report["selected_counts"],
          metrics={name: dict(r=v["probability_Pearson_r"], CE=v["cross_entropy_nats"]) for name, v in results.items()}))
    print(json.dumps(dict(task=task, stage="complete", counts=report["selected_counts"],
                          metrics={name: dict(r=v["probability_Pearson_r"], CE=v["cross_entropy_nats"])
                                   for name, v in results.items()}, elapsed_s=report["runtime_s"])), flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("--task", choices=("3class", "4class", "both"), default="both")
    args = parser.parse_args()
    write(OUT/"optimizer_verification.json", dict(base=verify_exact_deltas(), compound=verify_compound_pairs()))
    for task in (("3class", "4class") if args.task == "both" else (args.task,)):
        run(task)


if __name__ == "__main__":
    main()
