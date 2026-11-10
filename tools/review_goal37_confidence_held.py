"""Independent scalar replay of the separately released locked K3 transfer.

No fit, neural simulation, family selection or change to the producer occurs.
Human outcomes are read only after the exact release/input-review chain passes.
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc, rankdata
from tools.protected_kinetic_api import bind, read, sha
from tools.kaggle_parallel_vision import write_json


def require(value, message):
    if not value:
        raise ValueError(message)


def bound(spec):
    require(bind(spec["path"]) == spec, "Independent review input SHA changed")
    return read(spec["path"])


def balanced_mean(rows, values, human):
    """Explicit condition -> person -> source -> observation equal weighting."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row, value in zip(rows, values):
        if not np.isfinite(value):
            continue
        group = float(row["noise_level"]), int(row["true_label_vision"] if human else row["label"])
        person = row["subject_id"] if human else "native"
        groups[group][person][row["source_id"]].append(float(value))
    if not groups:
        return None
    return float(np.mean([np.mean([np.mean([np.mean(v) for v in sources.values()])
                                      for sources in persons.values()]) for persons in groups.values()]))


def predictions(rows, past_strength, model):
    dimension = 3 if model["family"] == "M2_past_strength" else 2
    require(model["status"] == "converged" and model["family"] in ("M1", "M2_past_strength"), "Only locked converged models")
    theta = np.asarray(model["theta"], float)
    scale = model["scales"]
    require(len(theta) == dimension + 2 and len(scale["mean"]) == len(scale["rms"]) == dimension,
            "Locked observer geometry differs")
    # Recreate the original fixed Sobol -> normal nodes independently.
    uniforms = qmc.Sobol(d=3, scramble=True, seed=0).random_base2(6)
    nodes = ndtri(np.clip(uniforms, 1e-12, 1-1e-12))[:, 2]
    result = np.full((len(rows), 64), np.nan)
    for i, row in enumerate(rows):
        if row["choice"] < 0:
            require(np.isnan(past_strength[i]), "Omission acquired a sensory report")
            continue
        features = [np.log1p(float(row["gap_hz"])), np.log(max(float(row["L_s"]), .0001))]
        if dimension == 3:
            features.append(float(past_strength[i]))
        normalized = (np.asarray(features) - scale["mean"]) / scale["rms"]
        logits = float(theta[0] + sum(theta[j+1] * normalized[j] for j in range(dimension)))
        result[i] = 100. / (1. + np.exp(-(logits + theta[-1] * nodes)))
    return result


def confidence_valid(row):
    return row["valid_C"] == "True" and np.isfinite(row["C"]) and 0 <= row["C"] <= 100


def human_rows(path, allowed):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["task"] != "3class" or raw["source_id"] not in allowed:
                continue
            row = dict(raw)
            row["noise_level"] = float(row["noise_level"])
            row["true_label_vision"] = int(row["true_label_vision"])
            row["choice_vision"] = int(row["choice_vision"]) if row["choice_vision"] else -1
            for field, name in (("confidence_0_100", "C"), ("decision_time_s", "DT"), ("reaction_time_s", "RT")):
                row[name] = float(row[field]) if row[field] else np.nan
            for name in ("valid_C", "valid_DT", "valid_RT", "valid_choice"):
                require(row[name] in ("True", "False"), "Original validity flags required")
            require(row.get("source_context_valid", "True") != "False", "Unexpected excluded original source context")
            rows.append(row)
    require(len(rows) == 2400 and len({r["subject_id"] for r in rows}) == 20
            and Counter(r["source_id"] for r in rows) == Counter({s: 100 for s in allowed}),
            "Original all-person and held-source support changed")
    return rows


def check_close(actual, expected, *, message="Independent scalar replay differs"):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=message)


def rank_correlation(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or len(set(a[keep])) < 2 or len(set(b[keep])) < 2:
        return dict(n=int(keep.sum()), rho=None)
    return dict(n=int(keep.sum()), rho=float(np.corrcoef(rankdata(a[keep]), rankdata(b[keep]))[0, 1]))


def compare_correlation(actual, expected):
    require(actual["n"] == expected["n"], "Correlation support changed")
    if actual["rho"] is None or expected["rho"] is None:
        require(actual["rho"] is expected["rho"], "Missing association support changed")
    else:
        check_close(actual["rho"], expected["rho"])


def plot_curves(groups, human, models, noimage, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharex=True, sharey=True)
    for label, (name, ax) in enumerate(zip(("Cow", "Dog", "Horse"), axes)):
        ids = [i for i,g in enumerate(groups) if g[1] == label]
        noise = [100 * groups[i][0] for i in ids]
        lines = [(human, "Human", "#243347", "o", "-"), (models["candidate"]["M2"], "t11 + M2 (locked primary)", "#008b91", "s", "-"),
                 (models["candidate"]["M1"], "t11 + M1 (secondary)", "#8894a3", "^", "--"),
                 (models["reference"]["M2"], "Reference + M2", "#b96824", "D", "--"),
                 (noimage, "No-image TRAIN control", "#7956a5", None, ":")]
        for values, text, color, marker, style in lines:
            ax.plot(noise, [values[i] for i in ids], label=text, color=color, marker=marker, linestyle=style, linewidth=2, markersize=5)
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 100); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xticks([68, 74, 80, 86, 92])
        ax.set_xlabel("Gray-pixel noise (%)"); ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean reported confidence (0–100)")
    fig.suptitle("Locked confidence transfer | 3-choice source-held context", fontsize=16, fontweight="bold", y=.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .91), ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(top=.71, bottom=.22, left=.065, right=.985, wspace=.13)
    fig.text(.065, .10, "20 participants · 2,400 held observations · 120 images · one cached neural repeat per image", fontsize=10, color="#435267")
    fig.text(.065, .055, "Conditional, adaptive internal transfer with a frozen human-TRAIN head. No new fitting; no-image confidence remains better.", fontsize=9, color="#435267")
    paths = []
    for suffix in ("png", "svg"):
        path = output / ("K3_locked_confidence_transfer_by_class." + suffix)
        fig.savefig(path, dpi=180, facecolor="white")
        paths.append(bind(path))
    plt.close(fig)
    return paths


def review(comparison, output, *, with_plot=False):
    comparison, output = Path(comparison).resolve(), Path(output).resolve()
    require(not output.exists(), "Preserve independent held reviews")
    started, cpu = time.monotonic(), time.process_time()
    result = read(comparison)
    require(result["schema"] == "goal37_locked_K3_confidence_held_comparison_v1" and result["status"] == "locked_single_context_evaluated"
            and result["primary_family"] == "M2" and result["secondary_family"] == "M1"
            and result["new_selection"] is False and result["new_fits"] == result["new_neural_paths"] == 0,
            "Only the released fixed-family scalar comparison may be reviewed")
    reg, prep, input_review, release = [bound(result[key]) for key in ("registration", "preparation", "input_review", "release")]
    require(reg["schema"] == "goal37_locked_K3_confidence_transfer_v1" and release["held_evaluation_authorized"] is True
            and release["new_fitting_authorized"] is False and release["registration"] == result["registration"]
            and release["input_review"] == result["input_review"]
            and input_review["preparation"] == result["preparation"] and input_review["registration"] == result["registration"]
            and input_review["status"] == "verified_without_human_outcomes"
            and prep["registration"] == result["registration"], "Separate prospective release/input-review chain differs")
    require(bind(result["source"]["path"]) == result["source"] == input_review["source"], "Sealed producer source changed")
    for name, value in reg["source_sha256"].items():
        require(sha(ROOT/name) == value, "A frozen prediction source changed")
    protocol = bound(reg["protocol"])
    fold = protocol["tasks"]["3class"]["folds"]["source"][0]
    groups = [(n, c) for n in (.68, .74, .8, .86, .92) for c in range(3)]
    require(result["groups"] == [list(g) for g in groups], "Original class/noise order differs")
    trials = protocol["dataset"]
    require(sha(trials["trials_path"]) == trials["trials_sha256"], "Original human table changed")
    humans = human_rows(trials["trials_path"], set(fold["validation_ids"]))
    human_values = [r["C"] if confidence_valid(r) else np.nan for r in humans]
    human_means = [balanced_mean([r for r in humans if (r["noise_level"], r["true_label_vision"]) == g],
                                  [v for r,v in zip(humans, human_values) if (r["noise_level"], r["true_label_vision"]) == g], True)
                   for g in groups]
    check_close(human_means, result["human_C"])
    margin = float(fold["human_human_margins"]["C"])
    require(margin > 0, "Original TRAIN confidence margin required")
    checks, models, noimage = {}, {}, None
    for arm, prepared in prep["arms"].items():
        rows = bound(prepared["native"])
        require(len(rows) == 120 and set(r["source_id"] for r in rows) == set(fold["validation_ids"]), "Native held image support changed")
        require(bind(prepared["predictions"]["path"]) == prepared["predictions"], "Frozen confidence predictions changed")
        with np.load(prepared["predictions"]["path"], allow_pickle=False) as npz:
            arrays = {key: npz[key].copy() for key in npz.files}
        arm_checks, models[arm] = {}, {}
        for family in ("M1", "M2"):
            model = bound(reg["arms"][arm][family])
            independent = predictions(rows, arrays["strength"], model)
            check_close(independent, arrays[family])
            means = [float(independent[i].mean()) if r["choice"] >= 0 else np.nan for i,r in enumerate(rows)]
            cells = [balanced_mean([r for r in rows if (r["noise_level"], r["label"]) == g],
                                   [v for r,v in zip(rows,means) if (r["noise_level"], r["label"]) == g], False) for g in groups]
            unavailable = sum(v is None for v in cells)
            saved = result["arms"][arm]["confidence"][family]
            require(saved["missing_model_groups"] == unavailable, "Missing confidence groups changed")
            check_close(cells, saved["model"])
            raw = float(np.mean(np.abs(np.asarray(cells) - human_means))) if not unavailable else None
            if raw is not None:
                check_close(raw, saved["raw_C_MAE"]); check_close(raw/margin, saved["original_margin_scaled"])
            check_close(balanced_mean(rows,means,False), saved["pooled_model_C"])
            check_close(balanced_mean(humans,human_values,True), saved["pooled_human_C"])
            conditional = []
            for noise in (.68, .74, .8, .86, .92):
                for correct in (False, True):
                    h = [(r,v) for r,v in zip(humans,human_values) if r["noise_level"] == noise and r["valid_choice"] == "True"
                         and (r["choice_vision"] == r["true_label_vision"]) == correct]
                    m = [(r,v) for r,v in zip(rows,means) if r["noise_level"] == noise and r["choice"] >= 0
                         and (r["choice"] == r["label"]) == correct]
                    conditional.append(dict(human_C=balanced_mean([r for r,v in h],[v for r,v in h],True),
                                            model_C=balanced_mean([r for r,v in m],[v for r,v in m],False)))
            for actual, expected in zip(conditional,result["arms"][arm]["secondary"][family]["correct_error"]):
                for key in ("human_C", "model_C"):
                    if actual[key] is None or expected[key] is None:
                        require(actual[key] is expected[key], "Unavailable correct/error group changed")
                    else: check_close(actual[key],expected[key])
            models[arm][family] = cells
            arm_checks[family] = dict(raw_C_MAE=raw, original_margin_scaled=None if raw is None else raw/margin,
                                     pooled_model_C=saved["pooled_model_C"], all15_group_means_verified=not unavailable,
                                     all_locked_quadrature_predictions_verified=True, correct_error_means_verified=True)
        mapping = bound(reg["arms"][arm]["noimage"])
        ni = [mapping[str(float(noise))]["C"] for noise,label in groups]
        check_close(ni,result["arms"][arm]["noimage_model"])
        raw = float(np.mean(np.abs(np.asarray(ni)-human_means)))
        check_close(raw,result["arms"][arm]["noimage_C_MAE"])
        require(sum(r["tie"] for r in rows) == result["arms"][arm]["ties"]
                and sum(r["timeout"] for r in rows) == result["arms"][arm]["omissions"], "Omissions or ties changed")
        checks[arm] = dict(families=arm_checks, noimage_C_MAE=raw, native_paths=120,
                           ties=result["arms"][arm]["ties"], omissions=result["arms"][arm]["omissions"])
        if noimage is not None: check_close(ni,noimage)
        noimage = ni
    output.mkdir(parents=True)
    figures = plot_curves(groups,human_means,models,noimage,output) if with_plot else []
    record = dict(schema="independent_goal37_locked_confidence_held_review_v1", status="verified",
                  comparison=bind(comparison), registration=result["registration"], release=result["release"], input_review=result["input_review"],
                  source=bind(__file__), source_computation="Independent hierarchical means, raw MAE/margin and per-path frozen Sobol-logistic formula; no producer evaluators reused.",
                  human_rows=2400, native_paths=240, original_C_margin=margin, checks=checks, figures=figures,
                  noimage_remains_better=all(v["noimage_C_MAE"] < v["families"]["M2"]["raw_C_MAE"] for v in checks.values()),
                  new_fits=0, new_neural_paths=0, new_selection=False, native_choices_DT_RT_unchanged=True,
                  conditional_single_source_context=True, same_cohort_adaptive_internal=True,
                  human_fit_accepted=False, best_replaced=False, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started,
                  reviewed_at=datetime.now(timezone.utc).isoformat())
    write_json(output/"review.json",record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--plot",action="store_true")
    args=parser.parse_args()
    result=review(args.comparison,args.output,with_plot=args.plot)
    print(json.dumps(dict(status=result["status"],checks=result["checks"],new_fits=0,new_selection=False)))
