"""Compare frozen per-image confidence with random and shuffled-human controls."""

import csv
import json
from collections import defaultdict

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from behavioral.pilot.observation import quadrature
from tools.compare_goal38_sensory_reporting import save_new
from tools.prepare_goal47_regional_rates import ROOT, WORK, bind, checked, read, require


OUT = WORK / "wang_confidence_random_controls_02"
BASE = WORK / "pooled_human_fit_20261101"
K3 = WORK / "pooled_human_fit_20261111_v37/K3_confidence_transfer_01/native_preparation_01"
FULL = WORK / "pooled_human_fit_20261111_v38/full_corpus_choice_reporting_registration_03.json"
DRAWS = 10000
LEVELS = (.68, .74, .80, .86, .92)
SEED = 20261116


def register():
    refs = dict(source=bind(__file__), protocol=bind(BASE / "protocol_01.json"),
                full=bind(FULL), k3_held=bind(K3 / "preparation.json"),
                w0_review=bind(BASE / "current_reference_R10_comparison_01/comparison.json"))
    review = read(checked(refs["w0_review"]))
    ledger = dict(path=review["binding"]["ledger_path"], sha256=review["binding"]["ledger_sha256"])
    checked(ledger)
    refs["w0_ledger"] = ledger
    save_new(OUT / "registration.json", dict(
        inputs=refs, draws=DRAWS, seed=SEED,
        primary="One-sided positive Pearson after removing the original source fold, class and noise cell means. "
                "Shuffle entire five-noise human profiles between sources of the same class and fold. "
                "Holm adjust the two held-model primary tests.",
        controls="10,000 independent uniform confidence values per draw in the observed rating range, "
                 "and unrestricted reshuffling of human image averages. Compare raw Pearson under both. "
                 "Use fixed 0–33⅓/33⅓–66⅔/66⅔–100 bins for three-category agreement, "
                 "with the same permutation for its empirical chance level.",
        models="K3 exact t11 locked M2 source_0 held R1, W0 original five source-held parametric calibrations R10. "
               "Also show t11 full same-cohort descriptive observer R1 and W0 R0 as separate sensitivity analyses.",
        exclusions="Raw comparisons omit only missing confidence or all-repeat native nondecisions. "
                   "The grouped whole-source permutation requires complete five-noise profiles. No exclusion by disagreement.",
        human_agreement="Average Pearson correlation of each person's ratings with the mean of other people.",
        new_fits=False, new_native_paths=0, original_choices_altered=False))
    return read(OUT / "registration.json")


def confidence(calibration, gaps):
    theta = calibration["theta"]
    require(calibration["confidence"]["kind"] == "parametric", "Locked numeric confidence required")
    return 100 * expit(theta[4] + theta[5] * np.log1p(gaps[..., None]) + theta[6] * quadrature(0)[None, :, 2]).mean(axis=-1)


def load_humans(protocol, expected):
    info = protocol["dataset"]
    trial = checked(dict(path=info["trials_path"], sha256=info["trials_sha256"]))
    ratings = defaultdict(dict)
    with trial.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            task = row["task"]
            if task not in expected:
                continue
            i = int(row["vision_sample_index"])
            label, source, noise = expected[task][i]
            require((row["source_id"], int(row["true_label_vision"]), float(row["noise_level"])) == (source, label, noise),
                    "Image identity differs from original observations")
            person = row["subject_id"]
            key = task, i
            require(person not in ratings[key], "Duplicate rating")
            ratings[key][person] = float(row["confidence_0_100"]) if row["valid_C"] == "True" else np.nan
    return ratings


def rows_for(task, full):
    groups = defaultdict(list)
    with checked(full["tasks"][task]["endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            require(row["task"] == task and row["split"] == "test_noisy", "Not a protected noisy endpoint")
            groups[row["index"]].append(row)
    n, repeats = (540, 1) if task == "3class" else (720, 10)
    require(set(groups) == set(range(n)), "Incomplete image coverage")
    identity = {}
    for index, rows in groups.items():
        unique = {(r["label"], r["source_id"], r["noise_level"]) for r in rows}
        require(len(unique) == 1 and sorted(r["repeat"] for r in rows) == list(range(repeats)),
                "Stimulus or repeat differs")
        identity[index], = unique
    return groups, identity


def panels(plan, protocol):
    refs = plan["inputs"]
    full = read(checked(refs["full"]))
    a, a_ids = rows_for("3class", full)
    b, b_ids = rows_for("4class", full)
    ratings = load_humans(protocol, {"3class": a_ids, "4class": b_ids})
    splits = {}
    for task in ("3class", "4class"):
        folds = protocol["tasks"][task]["folds"]["source"]
        splits[task] = {source: fold["fold"] for fold in folds for source in fold["validation_ids"]}
    k3 = read(checked(refs["k3_held"]))
    require(k3["primary_family"] == "M2" and not k3["new_fits"], "Need frozen M2 predictions")
    held = k3["arms"]["candidate"]
    held_rows = read(checked(held["native"]))
    with np.load(checked(held["predictions"]), allow_pickle=False) as data:
        pred = data["M2"].mean(axis=1)
    k3_held = {}
    for row, value in zip(held_rows, pred, strict=True):
        index = row["index"]
        original, = a[index]
        require(splits["3class"][row["source_id"]] == 0 and all(row[k] == original[k] for k in
                ("source_id", "noise_level", "label", "choice", "gap_hz", "native_seed", "slot")),
                "Not the protected source-held t11 path")
        k3_held[index] = float(value) if row["choice"] >= 0 else np.nan
    require(len(k3_held) == 120, "Incomplete held t11 bank")
    observer = read(checked(full["tasks"]["3class"]["observer"]))["fit"]
    k3_full = {i: float(confidence(observer, np.array([rows[0]["gap_hz"]]))[0])
               if rows[0]["choice"] >= 0 else np.nan for i, rows in a.items()}
    ledger = read(checked(refs["w0_ledger"]))
    entry, = [x for x in ledger["attempts"] if x["task"] == "4class"]
    locked = read(checked(dict(path=entry["result_path"], sha256=entry["result_sha256"])))
    calibrations = {}
    for fold in locked["outer_folds"]:
        if fold["grouping"] != "source":
            continue
        old = protocol["tasks"]["4class"]["folds"]["source"][fold["fold"]]
        require(fold["train_signature"] == old["train_signature"], "W0 observer training split changed")
        param, = [p for p in fold["calibrations"] if p["confidence"] == "parametric"]
        require(param["status"] == "converged", "Missing locked W0 confidence fit")
        calibrations[fold["fold"]] = param["calibration"]
    require(set(calibrations) == set(range(5)), "Need all source-held W0 observers")
    k4_full, k4_r0 = {}, {}
    for i, rows in b.items():
        fold = splits["4class"][b_ids[i][1]]
        valid = [r for r in rows if r["choice"] >= 0]
        if valid:
            values = confidence(calibrations[fold], np.array([r["gap_hz"] for r in valid]))
            k4_full[i] = float(values.mean())
            by_repeat = dict(zip((r["repeat"] for r in valid), values, strict=True))
            k4_r0[i] = float(by_repeat.get(0, np.nan))
        else:
            k4_full[i] = k4_r0[i] = np.nan
    return [(name, task, predicted, ident, splits[task], ratings) for name, task, predicted, ident in
            (("t11_held_R1", "3class", k3_held, a_ids), ("W0_held_R10", "4class", k4_full, b_ids),
             ("t11_descriptive_R1", "3class", k3_full, a_ids), ("W0_held_R0", "4class", k4_r0, b_ids))]


def unit(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def category(x):
    return np.digitize(x, (100/3, 200/3))


def summarize_null(draws, actual):
    return dict(mean=float(draws.mean()), interval95=np.quantile(draws, (.025,.975)).tolist(),
                p_one_sided=float((1 + (draws >= actual).sum()) / (len(draws) + 1)))


def analyze(panel):
    name, task, predicted, identity, splits, ratings = panel
    indices = sorted(predicted)
    people = sorted(ratings[task, indices[0]])
    require(len(people) == 20 and all(set(ratings[task,i]) == set(people) for i in indices), "Cohort changed")
    human = np.asarray([[ratings[task,i][p] for p in people] for i in indices])
    model = np.array([predicted[i] for i in indices])
    # The unconditional controls use every image with an available human/model pair.
    available = np.isfinite(model) & np.any(np.isfinite(human), axis=1)
    unavailable = {identity[i][1] for i, available_row in zip(indices, available, strict=True) if not available_row}
    original_n = len(indices)
    index = np.array(indices)[available]
    human, model = human[available], model[available]
    y = np.nanmean(human, axis=1)
    rng = np.random.default_rng(SEED)
    actual = float(unit(y) @ unit(model))
    spearman = float(unit(rankdata(y)) @ unit(rankdata(model)))
    agreement = float(np.mean(category(y) == category(model)))
    censored = np.isfinite(human)
    human_n = censored.sum(axis=1, keepdims=True) - censored
    other = np.divide(np.nansum(human, axis=1, keepdims=True) - np.nan_to_num(human), human_n,
                      out=np.full_like(human, np.nan), where=human_n > 0)
    human_agreements, model_agreements = [], []
    for j in range(len(people)):
        valid = censored[:,j] & np.isfinite(other[:,j])
        human_agreements.append(float(unit(human[valid,j]) @ unit(other[valid,j])))
        model_agreements.append(float(unit(human[valid,j]) @ unit(model[valid])))
    panel_range = [float(np.nanmin(human)), float(np.nanmax(human))]
    random = rng.uniform(*panel_range, size=(DRAWS,len(y)))
    rand_corr = unit(random) @ unit(y)
    del random
    unrestricted = np.stack([rng.permutation(len(y)) for _ in range(DRAWS)])
    shuffle_corr = unit(y)[unrestricted] @ unit(model)
    shuffle_agree = (category(y)[unrestricted] == category(model)).mean(axis=1)
    del unrestricted
    # The grouped null keeps all five versions of a source together.
    complete = np.array([identity[i][1] not in unavailable for i in index])
    group_y, group_model = y[complete], model[complete]
    units = defaultdict(dict)
    cells = defaultdict(list)
    for offset, i in enumerate(index[complete]):
        label, source, noise = identity[i]
        fold = splits[source]
        units[fold,label].setdefault(source, {})[noise] = offset
        cells[fold,label,noise].append(offset)
    stratified = np.broadcast_to(np.arange(len(group_y)), (DRAWS,len(group_y))).copy()
    for profiles in units.values():
        require(all(set(row) == set(LEVELS) for row in profiles.values()), "Incomplete source profile")
        block = np.array([[row[n] for n in LEVELS] for row in profiles.values()])
        order = np.stack([rng.permutation(len(block)) for _ in range(DRAWS)])
        stratified[:,block.ravel()] = block[order].reshape(DRAWS,-1)
    y_residual, m_residual = group_y.copy(), group_model.copy()
    for ids in cells.values():
        y_residual[ids] -= group_y[ids].mean()
        m_residual[ids] -= group_model[ids].mean()
    residual = float(unit(y_residual) @ unit(m_residual))
    strat_corr = unit(y_residual)[stratified] @ unit(m_residual)
    strat_agree = (category(group_y)[stratified] == category(group_model)).mean(axis=1)
    group_agreement = float(np.mean(category(group_y) == category(group_model)))
    result = dict(name=name, images=len(y), grouped_complete_profile_images=len(group_y),
                  total_images=original_n, missing_native_or_human=int((~available).sum()),
                  sources_omitted_in_profile_test=len(unavailable),
                  pearson=actual, spearman=spearman, within_class_noise_fold_pearson=residual,
                  mean_model_person_pearson=float(np.mean(model_agreements)),
                  mean_person_rest_pearson=float(np.mean(human_agreements)), uniform_range=panel_range,
                  random_uniform=summarize_null(rand_corr, actual),
                  shuffled_humans=summarize_null(shuffle_corr, actual),
                  grouped_shuffled_humans=summarize_null(strat_corr, residual),
                  three_bin_agreement=agreement, bin_counts=dict(human=np.bincount(category(y),minlength=3).tolist(),
                  model=np.bincount(category(model),minlength=3).tolist()),
                  three_bin_shuffled=summarize_null(shuffle_agree, agreement),
                  three_bin_grouped_agreement=group_agreement,
                  three_bin_grouped_shuffled=summarize_null(strat_agree, group_agreement))
    return result, (y, model, y_residual, m_residual, rand_corr, shuffle_corr, strat_corr, index)


def run():
    require(not OUT.exists(), "Preserve any previous confidence audit")
    OUT.mkdir()
    plan = register()
    protocol = read(checked(plan["inputs"]["protocol"]))
    results, plot = zip(*(analyze(p) for p in panels(plan, protocol)), strict=True)
    principal = results[:2]
    order = sorted(principal, key=lambda p: p["grouped_shuffled_humans"]["p_one_sided"])
    cutoff = 0.
    for i,p in enumerate(order):
        cutoff = max(cutoff, min(1., (2-i)*p["grouped_shuffled_humans"]["p_one_sided"]))
        p["primary_holm_p"] = cutoff
    for result, arrays in zip(results, plot, strict=True):
        y, confidence_values, _, _, _, _, _, index = arrays
        with (OUT / (result["name"]+".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["stimulus_index", "human_mean_confidence", "model_mean_confidence"])
            writer.writerows(zip(index, y, confidence_values, strict=True))
    save_new(OUT / "results.json", dict(registration=bind(OUT / "registration.json"), results=results,
             conclusion_scope="Locked model image association, not independent participants or overall human fit"))
    draw(principal, plot[:2])
    print(json.dumps(results, indent=2))


def draw(results, plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.13, wspace=.39, hspace=.50)
    fig.text(.08,.963,"Does Wang confidence track the same images as human confidence?",fontsize=17,weight="bold")
    for row, (result, (y, m, _, _, uniform, shuffled, grouped, _)) in enumerate(zip(results, plots, strict=True)):
        a,b,c = axes[row]
        title = "t11 · 3-choice · held R1" if row == 0 else "W0 · 4-choice · held R10"
        a.scatter(y,m,s=12,alpha=.42,color="#007b72",linewidths=0)
        a.set(xlim=(0,100),ylim=(0,100),xlabel="Mean human confidence",ylabel="Mean model confidence",
              title=title+f" · n={len(y)}")
        for data, color, label in ((uniform,"#b19562","Uniform"),(shuffled,"#4379a5","Shuffled images")):
            b.hist(data,bins=32,alpha=.48,density=True,color=color,label=label)
        b.axvline(result["pearson"],color="#14283e",lw=2,label="Observed")
        b.set(title=f"Raw correlation · r={result['pearson']:.2f}",xlabel="Pearson r",ylabel="Density")
        b.legend(frameon=False,fontsize=8)
        c.hist(grouped,bins=40,color="#74a6ad",alpha=.85,density=True)
        c.axvline(result["within_class_noise_fold_pearson"],color="#14283e",lw=2)
        c.set(title="Beyond class and noise",xlabel="Pearson r after removing cell means",ylabel="Density")
        for ax in (a,b,c):
            ax.spines[["top","right"]].set_visible(False)
    fig.text(.08,.026,"Shuffled profiles retain all five noise versions within each class and source fold. Black lines mark the actual correlations.",fontsize=9,color="#496074")
    fig.savefig(OUT/"confidence_controls.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run()
