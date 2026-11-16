"""Plot pooled and class-wise human/Wang curves with separate uncertainty."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from tools import score_final_wang_additive_dt as additive

import numpy as np
from scipy.special import expit

from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_protocol import NOISES, make_grid
from tools.compare_goal38_sensory_reporting import save_new
from tools.prepare_goal47_regional_rates import bind, checked, read, require


SCHEMA = "final_wang_error_bars_v1"
DRAWS = 2000
SEED = 20261116
METRIC_LABELS = ("Correct choices (%)", "Mean reported DT (s)", "Mean confidence (0–100)")
METRIC_NAMES = ("accuracy_percent", "mean_DT_seconds", "mean_confidence")
PANEL_TITLES = ("Psychometric", "Chronometric", "Confidence")
COLORS = {"human": "#202c3e", "reference": "#687989", "candidate": "#008078"}
SYMBOLS = {"human": "o", "reference": "s", "candidate": "D"}


def available_mean(values, axis):
    n = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), n, out=np.full(n.shape, np.nan), where=n > 0)


def human_curves(grid, draws, seed):
    """Common subject draws across classes and intact five-noise source profiles."""
    rng = np.random.default_rng(seed)
    means, estimates = [], []
    people = len(grid["subjects"])
    sampled_people = rng.integers(people, size=(draws, people))
    for label, cube in enumerate(grid["arrays"]):
        response = cube[..., 0]
        correct = np.where(np.isfinite(response), response == label, np.nan)
        values = np.stack((100. * correct, cube[..., 1], cube[..., 3]), axis=-1)
        means.append(available_mean(available_mean(values, axis=1), axis=0))
        sources = cube.shape[1]
        samples = rng.integers(sources, size=(draws, sources))
        bootstrap = []
        for start in range(0, draws, 32):
            chunk = slice(start, start + 32)
            selected = values[sampled_people[chunk, :, None], samples[chunk, None, :]]
            bootstrap.append(available_mean(available_mean(selected, axis=2), axis=1))
        estimates.append(np.concatenate(bootstrap))
    return np.stack(means), np.stack(estimates, axis=1)


def native_values(endpoints, grid, calibration, offset):
    repeats = max(rep for _, rep in endpoints) + 1
    sizes = {len(s) for s in grid["sources"]}
    require(len(sizes) == 1, "Original balanced source groups required")
    source_count, = sizes
    shape = (repeats, grid["k"], source_count, len(NOISES))
    output = np.full((*shape, len(METRIC_NAMES)), np.nan)
    states = np.full(shape, -1, dtype=np.int8)
    ids = [{source: i for i, source in enumerate(group)} for group in grid["sources"]]
    theta = np.asarray(calibration["C"]["theta"])
    z = quadrature(0)[:, 2]
    for (idx, repeat), row in endpoints.items():
        label = row["label"]
        loc = repeat, label, ids[label][row["source_id"]], NOISES.index(row["noise_level"])
        require(idx == row["index"] and repeat == row["repeat"] and states[loc] == -1,
                "Native image/replicate/class/noise mismatch or duplicate")
        choice = row["choice"]
        states[loc] = choice if choice >= 0 else grid["k"] + int(row["timeout"])
        output[loc + (0,)] = 100. * (choice == label)
        if choice >= 0:
            dt = row["L_s"] + offset
            require(np.isfinite(dt) and dt > 0, "Nonpositive additive DT has no valid error bars")
            confidence = 100. * expit(theta[0] + theta[1] * np.log1p(row["gap_hz"]) + theta[2] * z).mean()
            output[loc + (1,)] = dt
            output[loc + (2,)] = confidence
    require(np.all(states >= 0), "Every actual native repeat must contain every stimulus")
    return output, states


def neural_curves(values, states, k, draws, seed):
    """Resample actual all-image blocks on the fixed corpus."""
    point = available_mean(values, axis=(0, 2))
    omit = (100. * np.stack((states == k, states == k+1), axis=-1)).mean(axis=(1, 2))
    repeats = values.shape[0]
    if repeats == 1:
        return point, None, omit[0], None
    sums = np.nansum(values, axis=2)
    count = np.isfinite(values).sum(axis=2)
    sample = np.random.default_rng(seed).integers(repeats, size=(draws, repeats))
    totals = count[sample].sum(axis=1)
    boot = np.divide(sums[sample].sum(axis=1), totals, out=np.full(totals.shape, np.nan), where=totals > 0)
    return point, boot, omit.mean(axis=0), omit[sample].mean(axis=1)


def intervals(point, bootstrap):
    if bootstrap is None:
        return dict(mean=point.tolist(), lower95=None, upper95=None)
    require(np.isfinite(bootstrap).any(axis=0).all(), "Every cell needs an estimable bootstrap draw")
    lower, upper = np.nanquantile(bootstrap, (.025, .975), axis=0)
    return dict(mean=point.tolist(), lower95=lower.tolist(), upper95=upper.tolist())


def export(fig, output, stem):
    result = {}
    for suffix in ("png", "pdf"):
        path = output / f"{stem}.{suffix}"
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        result[suffix] = bind(path)
    return result


def styles(repeats):
    return dict(human="Human", reference=f"Wang reference (R{repeats})", candidate=f"Wang candidate (R{repeats})")


def row_plot(ax, series, captions, metric):
    for (name, values), dx in zip(series.items(), np.linspace(-.24, .24, len(series)), strict=True):
        x = 100. * np.asarray(NOISES) + dx
        col = COLORS[name]
        ax.plot(x, np.asarray(values["mean"])[..., metric], color=col, marker=SYMBOLS[name],
                linewidth=1.55, markersize=4.2 if name == "human" else 3.8,
                markerfacecolor=col if name == "human" else "white", label=captions[name])
        if values["lower95"] is not None:
            lower, upper = (np.asarray(values[field])[..., metric] for field in ("lower95", "upper95"))
            ax.vlines(x, lower, upper, color=col, linewidth=1., alpha=.77)
            ax.hlines(lower, x-.33, x+.33, color=col, linewidth=.95, alpha=.87)
            ax.hlines(upper, x-.33, x+.33, color=col, linewidth=.95, alpha=.87)
    ax.set(xticks=(68, 74, 80, 86, 92), xlabel="Gray-pixel noise (%)")
    ax.grid(alpha=.19)
    ax.spines[["top", "right"]].set_visible(False)


def figures(output, task, classes, draws, repeats, curves, responses, omissions, human_missing, counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = {}
    caption = styles(repeats)
    for scope, entries in (("pooled", ["Pooled classes"]), ("by_class", classes)):
        fig, axes = plt.subplots(len(entries), 3, squeeze=False, figsize=(11.3, 2.4*len(entries)+1.25))
        for i, (entry, row) in enumerate(zip(entries, axes, strict=True)):
            series = {name: (data[scope] if scope == "pooled" else
                              {key: arr[i] if arr is not None else None for key, arr in data[scope].items()})
                      for name, data in curves.items()}
            for metric, ax in enumerate(row):
                row_plot(ax, series, caption, metric)
                ax.set(title=f"{entry.capitalize()} · {PANEL_TITLES[metric]}", ylabel=METRIC_LABELS[metric])
                if metric in (0, 2):
                    ax.set_ylim(0, 103)
                if metric == 0:
                    ax.axhline(100. / len(classes), color=".7", linewidth=.9, linestyle=":")
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94),
                   ncols=len(labels), frameon=False)
        fig.suptitle(f"{task[0]} choices · Human and Wang behavior", fontsize=16, fontweight="bold")
        neural = "Wang: actual repeat blocks on the fixed stimulus corpus." if repeats > 1 else "Wang: one repeat."
        if repeats > 1 and all(record["distinct_seeds"] == 1 for record in counts.values()):
            neural = "Wang: repeat blocks with rotated replica slots under one seed."
        fig.text(.02, .005, f"95% intervals from {draws:,} draws. Humans: people × whole source images. {neural}\n"
                 "Wang DT and confidence are conditional on unique circuit decisions.", size=8, color="#43546a")
        fig.tight_layout(rect=(0, .10 if scope == "pooled" else .04, 1, .88 if scope == "pooled" else .91))
        stem = "pooled_curves" if scope == "pooled" else "class_noise_curves"
        plots[stem] = export(fig, output, stem)
        plt.close(fig)
    fig, axes = plt.subplots(len(responses), len(NOISES), figsize=(14, 2.5 * len(responses)+1),
                             squeeze=False, layout="constrained")
    names = [c.capitalize() for c in classes]
    columns = names + ["Tie", "No decision"]
    for (name, matrix), row in zip(responses.items(), axes, strict=True):
        for noise, ax in enumerate(row):
            values = matrix[noise] * 100.
            img = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            for i,j in np.ndindex(values.shape):
                ax.text(j, i, f"{values[i,j]:.0f}", ha="center", va="center", size=7,
                        color="white" if values[i,j] > 52 else "#1e2d40")
            ax.set(title=f"{caption[name]} · {NOISES[noise]:.0%}", xticks=range(len(columns)),
                   xticklabels=columns, yticks=range(len(names)) if noise == 0 else (),
                   yticklabels=names if noise == 0 else ())
            ax.tick_params(axis="x", labelrotation=48, labelsize=8)
    fig.colorbar(img, ax=axes.ravel(), shrink=.76, label="Response frequency (%)")
    fig.suptitle("Response distributions by stimulus class and noise", fontsize=15, fontweight="bold")
    plots["response_matrix"] = export(fig, output, "response_matrix")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = 100. * np.array(NOISES)
    for name, summary in omissions.items():
        for metric, (label, style) in enumerate((("ties", ":"), ("no decision", "-"))):
            ax.plot(x, np.asarray(summary["mean"])[:,metric], color=COLORS[name], marker=SYMBOLS[name],
                    linestyle=style, label=f"{caption[name]} {label}")
            if summary["lower95"] is not None:
                ax.fill_between(x, np.asarray(summary["lower95"])[:,metric], np.asarray(summary["upper95"])[:,metric],
                                color=COLORS[name], alpha=.12)
    ax.plot(x, human_missing, color=COLORS["human"], marker="o", linestyle="--",
            label="Human missing or invalid choice")
    ax.set(xticks=(68,74,80,86,92), xlabel="Gray-pixel noise (%)", ylabel="Trials (%)",
           title="Missing choices and Wang ties")
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, fontsize=8)
    plots["missing_choices"] = export(fig, output, "missing_choices")
    plt.close(fig)
    return plots


def paired_banks(bank_path, verification_path, spec, identities, task, repeats):
    validator = additive.fixed.old
    bank = read(bank_path) if bank_path else None
    supplement = None
    if verification_path:
        certificate = read(verification_path)
        require(task == "3class" and certificate["schema"] == "verified_exact_t11_full_confidence_R10_v1"
                and certificate["status"] == "verified" and certificate["native_paths"] == 5400
                and certificate["images"] == 540 and certificate["repeats_per_image"] == 10
                and certificate["identical_frozen_input_schedules"] is True, "Verified exact t11 reference R10 required")
        supplement = certificate["endpoints"]
        checked(supplement)
    if bank:
        require(bank["task"] == task and bank["status"] == "verified" and bank["repeats_per_image"] == repeats
                and bank["native_controls_eligible"] is True and
                (not supplement or bank["reference_endpoints"] == supplement), "Verified paired native candidate required")
        supplement = bank.get("reference_endpoints", supplement)
    reference = validator.reference_rows(spec, identities, task, repeats, supplement)
    arms = {"reference": reference}
    if bank:
        candidate = validator.validate_native(validator.rows(bank["endpoints"]), task, identities,
                                              spec["matched_conditions"], repeats)
        setting = next(iter(candidate.values()))["setting"]
        require(all(r["setting"] == setting for r in candidate.values()), "One frozen candidate per figure required")
        validator.pair(candidate, reference)
        arms["candidate"] = candidate
    return arms, supplement or spec["archived_baseline"]


def write_csv(path, series, classes):
    with path.open("x", newline="", encoding="utf-8") as stream:
        csv_out = csv.writer(stream)
        csv_out.writerow(("arm", "class", "noise", "metric", "mean", "lower95", "upper95"))
        for arm, data in series.items():
            for scope, names in (("by_class", classes), ("pooled", ["pooled"])):
                summary = data[scope]
                arrays = [np.asarray(summary[k]) if summary[k] is not None else None
                          for k in ("mean", "lower95", "upper95")]
                for i, name in enumerate(names):
                    for j, noise in enumerate(NOISES):
                        for k, metric in enumerate(METRIC_NAMES):
                            key = (i,j,k) if scope == "by_class" else (j,k)
                            csv_out.writerow((arm, name, noise, metric, *(a[key] if a is not None else "" for a in arrays)))


def run(registration, task, repeats, output, *, bank=None, verified_reference=None, draws=DRAWS, seed=SEED):
    registered, lock, old, pooled = additive.open_lock(registration)
    human = additive.fixed.old.trials(pooled["trials"])
    spec, identity, target, margins = additive.fixed.pooled_spec(pooled, task, human)
    classes, n = spec["classes"], target.k
    grid = make_grid(human[task], n)
    arms, reference_ref = paired_banks(bank, verified_reference, spec, identity, task, repeats)
    point, boot = human_curves(grid, draws, seed)
    classes_ix = np.arange(n)
    human_matrix = target.matrix.reshape(len(NOISES), n, n+2)
    expected = np.stack((100. * human_matrix[:, classes_ix, classes_ix], target.means["DT"].reshape(5,n),
                         target.means["C"].reshape(5,n)), axis=-1).transpose(1,0,2)
    np.testing.assert_allclose(point, expected, rtol=0, atol=1e-9)
    result = {"human": dict(by_class=intervals(point, boot), pooled=intervals(point.mean(axis=0), boot.mean(axis=1)))}
    human_missing = np.asarray([100. * (1. - np.isfinite(a[..., 0]).mean(axis=(0,1))) for a in grid["arrays"]]).mean(axis=0)
    response, omissions, counts = {"human": human_matrix}, {}, {}
    offset = lock["tasks"][task]["DT"]["offset_s"]
    calibration = old["tasks"][task]["calibration"]
    for name, endpoints in arms.items():
        values, states = native_values(endpoints, grid, calibration, offset)
        point, boot, missing, sample_missing = neural_curves(values, states, n, draws, seed+1)
        score = additive.native_arm(target, endpoints, calibration, offset, margins)
        expected = [[100. * row["model_accuracy"], row["model"]["DT"], row["model"]["C"]] for row in score["conditions"]]
        np.testing.assert_allclose(point, np.asarray(expected).reshape(5,n,3).transpose(1,0,2), rtol=0, atol=1e-9)
        result[name] = dict(by_class=intervals(point, boot),
                            pooled=intervals(point.mean(axis=0), boot.mean(axis=1) if boot is not None else None))
        response[name] = np.eye(n+2)[states].mean(axis=(0,2)).transpose(1,0,2)
        expected_response = np.asarray([row["model_response"] for row in score["conditions"]]).reshape(5,n,n+2)
        np.testing.assert_allclose(response[name], expected_response, rtol=0, atol=1e-9)
        omissions[name] = intervals(missing, sample_missing)
        counts[name] = dict(native_paths=len(endpoints), unique_decisions=score["native_unique_decisions"],
                            distinct_seeds=len({r["native_seed"] for r in endpoints.values()}),
                            repeats_by_index=dict(Counter(r["repeat"] for r in endpoints.values())))
    output.mkdir(parents=False, exist_ok=False)
    data_path = output / "curves.csv"
    write_csv(data_path, result, classes)
    visual = figures(output, task, classes, draws, repeats, result, response, omissions, human_missing, counts)
    return save_new(output / "report.json", dict(
        schema=SCHEMA, status="verified_plots_generated", task=task, registration=registered, repeats=repeats,
        scope=additive.fixed.old.SCOPE, source=bind(__file__), candidate_bank=bind(bank) if bank else None,
        reference_endpoints=reference_ref, verified_reference=bind(verified_reference) if verified_reference else None,
        figures=visual, curves_csv=bind(data_path), curves=result, response_by_noise={k:v.tolist() for k,v in response.items()},
        model_omissions=omissions, human_invalid_choice_percent=human_missing.tolist(), classes=classes,
        confidence_map_frozen=True, additive_DT_offset_s=offset, RT_reported=False, n_human_trials=len(target.rows),
        n_participants=len(grid["subjects"]), n_sources=sum(map(len, grid["sources"])), noise_levels=list(NOISES),
        counts=counts, bootstrap=dict(draws=draws, seed=seed, interval_percentiles=[2.5,97.5],
            human="Crossed people and original source clusters stratified by class; five noise versions kept together",
            neural="Actual all-image repeat blocks, matched draw indices across arms, fixed corpus and observers",
            same_seed_scope="For common seed/rotated slots, intervals are conditional finite-repeat uncertainty",
            single_repeat="Omit neural intervals when only one actual repeat exists"),
        scope_note="Same-cohort reconstruction. DT/C conditional on valid human reports and unique neural decisions. "
                   "Tie and timeout count as model choice errors. Pooled curves give equal weight to true classes.",
        participant_level_outputs=False, new_neural_simulations=0, new_observer_fits=0, goal_complete=False,
    ))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--registration", type=Path, required=True)
    cli.add_argument("--task", choices=("3class", "4class"), required=True)
    cli.add_argument("--repeats", type=int, choices=(1,3,10), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--bank", type=Path)
    cli.add_argument("--reference-bank", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.registration, args.task, args.repeats, args.output,
                         bank=args.bank, verified_reference=args.reference_bank)))
