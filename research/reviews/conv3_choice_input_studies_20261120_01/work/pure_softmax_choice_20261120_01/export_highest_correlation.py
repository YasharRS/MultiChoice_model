"""Export the largest probability-r endpoint among the fitted pure CE models.

The primary minimum-cross-entropy models remain unchanged. This separate
selection criterion is relevant to the user's correlation-focused comparison.
No new neuron optimization, weight fitting, normalization, or gain is introduced.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import csv
from hashlib import file_digest
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import softmax

from apply_pure_softmax import apply_pure_softmax
from run_softmax_selection import metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/pure_softmax_choice_20261120_01"
MODE = "new_pure_Softmax_highest_probability_r"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    starts = load_csv(OUT/"search_starts.csv")
    summary = [row for row in load_csv(OUT/"comparison.csv") if row["mode"] != MODE]
    noise_rows = [row for row in load_csv(OUT/"by_noise.csv") if row["mode"] != MODE]
    option_rows = [row for row in load_csv(OUT/"by_option.csv") if row["mode"] != MODE]
    index, receipt = read(OUT/"model_index.json"), read(OUT/"analysis_receipt.json")
    exported, counts = [], []
    for task in ("3class", "4class"):
        candidates = [row for row in starts if row["task"] == task]
        best = max(candidates, key=lambda row: (float(row["probability_Pearson_r"]), -float(row["cross_entropy_nats"])))
        source = OUT/task if best["family"] == OUT.name else OUT/best["family"]/task
        reference = read(ROOT/"output/noise_group_competition_20261120_01"/task/"report.json")
        assert digest(Path(reference["source_activity"])) == reference["source_activity_sha256"]
        with np.load(reference["source_activity"], allow_pickle=False) as z:
            first = z["first_bin"]
        binary = first > 0
        with np.load(source/"all_image_inputs.npz", allow_pickle=False) as z:
            target, noise, labels = z["human_choice_fraction"], z["noise"], z["labels"]
            source_ids, classes = z["source_id"], z["classes"]
        k = len(classes)
        means = [target.T@binary/target.sum(0)[:, None]]
        if best["family"] != OUT.name:
            for level in np.unique(noise):
                use = noise == level
                means.append(target[use].T@binary[use]/target[use].sum(0)[:, None])
        varied = (binary.sum(0) > 0) & (binary.sum(0) < len(binary))
        eligible = []
        for c in range(k):
            margin = np.stack([matrix[c]-np.delete(matrix, c, axis=0).max(0) for matrix in means]).max(0)
            eligible.append(np.flatnonzero(varied & (margin > 1e-12)))
        search_path = source/"search_starts"/f"{best['name']}.json"
        saved = read(search_path)["result"]
        groups = [eligible[c][support] for c, support in enumerate(saved["supports"])]
        score = np.column_stack([binary[:, ids].sum(1) for ids in groups])
        probability = softmax(score, axis=1)
        result = metrics(score, probability, target, noise, labels, classes.tolist())
        assert abs(result["probability_Pearson_r"]-float(best["probability_Pearson_r"])) < 2e-12
        assert abs(result["cross_entropy_nats"]-float(best["cross_entropy_nats"])) < 2e-12
        destination = OUT/"highest_correlation"/task
        destination.mkdir(parents=True, exist_ok=True)
        with np.load(source/"pure_softmax_pools.npz", allow_pickle=False) as z:
            model = {key: z[key] for key in z.files if not key.endswith("_neuron_ids_0")}
        pool_rows, neurons = [], []
        for c, (name, ids) in enumerate(zip(classes.tolist(), groups)):
            model[f"{name}_neuron_ids_0"] = ids
            pool_rows.append(dict(option=name, neuron_count=len(ids), neuron_ids_0=ids.tolist(),
                                  coefficient_for_every_neuron=1, bias=0))
            counts.append(dict(task=task, option=name, selected_neurons=len(ids)))
            for neuron in ids:
                channel, position = divmod(int(neuron), 225)
                yy, xx = divmod(position, 15)
                neurons.append(dict(task=task, option=name, neuron_id_0=int(neuron), channel_0=channel,
                                    y_0=yy, x_0=xx, coefficient=1, bias=0))
        model_path = destination/"pure_softmax_pools.npz"
        np.savez_compressed(model_path, **model)
        write(destination/"pure_softmax_pools.json", pool_rows)
        save_csv(destination/"selected_neurons.csv", neurons)
        applied = apply_pure_softmax(first, model_path,
            checkpoint_sha256=str(model["checkpoint_sha256"].item()),
            activation_sha256=str(model["activation_sha256"].item()))
        np.testing.assert_array_equal(applied["summed_input"], score)
        np.testing.assert_allclose(applied["choice_probability"], probability, atol=1e-14, rtol=0)
        np.savez_compressed(destination/"all_image_inputs.npz", classes=classes, noise=noise, labels=labels,
                            source_id=source_ids, human_choice_fraction=target,
                            pure_first_event_by_bin=applied["first_event_counts_by_bin"],
                            summed_input=score, choice_probability=probability)
        value = dict(status="complete_verified", task=task, images=len(first), metrics=result,
            selection_criterion="Largest probability Pearson r among completed unit-weight Softmax cross-entropy search endpoints; separate from minimum-cross-entropy selection.",
            source_search=str(search_path), source_search_sha256=digest(search_path),
            source_family=best["family"], source_start=best["name"],
            coefficients=1, bias=0, temperature=1, no_fitted_gain_or_normalization=True,
            fixed_pools_across_noise_levels=True, all_image_runtime_replay_verified=True,
            no_new_fitting_performed=True, global_combinatorial_optimum_not_claimed=True)
        write(destination/"report.json", value)
        index[task]["highest_probability_correlation_model"] = str(model_path)
        index[task]["highest_probability_correlation_metrics"] = {
            "probability_Pearson_r": result["probability_Pearson_r"],
            "cross_entropy_nats": result["cross_entropy_nats"],
            "selected_counts": {pool["option"]: pool["neuron_count"] for pool in pool_rows}}
        summary.append(dict(task=task, mode=MODE, images=len(target),
            probability_Pearson_r=result["probability_Pearson_r"], input_Pearson_r=result["input_Pearson_r"],
            cross_entropy_nats=result["cross_entropy_nats"], Brier=result["Brier"],
            uniform_tie_choice_agreement_percent=100*result["uniform_tie_choice_agreement"],
            strict_choice_agreement_percent=100*result["strict_choice_agreement"], tied_images=result["tied_images"]))
        noise_rows.extend(dict(task=task, mode=MODE, **cell) for cell in result["by_noise"])
        option_rows.extend(dict(task=task, mode=MODE, **cell) for cell in result["by_option"])
        exported.append(dict(task=task, images=len(first), probability_Pearson_r=result["probability_Pearson_r"],
                             cross_entropy_nats=result["cross_entropy_nats"], all_image_runtime_replay_exact=True))
    save_csv(OUT/"comparison.csv", summary)
    save_csv(OUT/"by_noise.csv", noise_rows)
    save_csv(OUT/"by_option.csv", option_rows)
    save_csv(OUT/"highest_correlation_neuron_counts.csv", counts)
    write(OUT/"model_index.json", index)
    receipt["highest_probability_correlation_export"] = exported
    write(OUT/"analysis_receipt.json", receipt)
    marker = "\nمدل‌های جداگانهٔ دارای بیشترین همبستگی در میان نقاط پایانی جست‌وجوی CE:\n"
    text = (OUT/"README_FA.txt").read_text(encoding="utf-8").split(marker)[0]
    text += marker
    for item in exported:
        text += f"{item['task']}: r={item['probability_Pearson_r']:.6f}، CE={item['cross_entropy_nats']:.6f}.\n"
    text += "این مدل‌ها در highest_correlation/{task}/ هستند؛ مدل‌های دارای کمترین خطای احتمال در primary/{task}/ حفظ شده‌اند.\n"
    text += "در سه‌کلاسه بیشترین r و کمترین CE به یک مدل مربوط نیستند؛ این دو معیار نباید با هم یکی فرض شوند.\n"
    (OUT/"README_FA.txt").write_text(text, encoding="utf-8")
    files = {str(path.relative_to(OUT)).replace("\\", "/"): digest(path)
             for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    write(OUT/"manifest.json", dict(files_sha256=files,
        source_scripts_sha256={path.name: digest(path) for path in HERE.glob("*.py")}))
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT.parent))
    print(json.dumps(dict(status="complete_verified", exported=exported, counts=counts,
                          archive=str(archive), archive_bytes=archive.stat().st_size)), flush=True)


if __name__ == "__main__":
    main()
