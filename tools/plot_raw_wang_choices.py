"""Plot raw Wang decisions against the humans who saw the same noisy stimuli."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from math import log2
from pathlib import Path

from tools.protected_kinetic_api import bind, read


WORK = Path(__file__).resolve().parents[2] / "work"
ARCHIVE = WORK / "pooled_human_fit_20261111_v38"
REGISTRATION = ARCHIVE / "full_corpus_choice_reporting_registration_03.json"
HUMAN_REVIEW = ARCHIVE / "full_corpus_choice_reporting_review_01/independent_review.json"
REFERENCE_SHA = "ff1a4e1405fbae4e15f704724769cc0a33764fdedcb53805470cff5bd8f02fcb"
REVIEW_SHA = "061e402c4dddcf67f89547def28c11c2ce6dbcfe9f753e65861954b041a383ee"
TASKS = {"3class": ("t11", ("Cow", "Dog", "Horse"), 1),
         "4class": ("W0", ("Car", "Cow", "Cup", "Pear"), 10)}
FOCAL = {"3class": ((0, 1),), "4class": ((2, 3), (3, 2))}
LEVELS = (.68, .74, .8, .86, .92)
HUMAN, WANG = "#191c22", "#79828e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    path = Path(path).resolve(strict=True)
    require(bind(path)["sha256"] == digest, f"Archive hash mismatch for {path.name}")
    return path


def tally(task, spec, target):
    identity, classes, repeats = TASKS[task]
    k = len(classes)
    settings = {"t11": "joint-2ea97de7c3e9", "W0": "case-baseline"}
    endpoint = checked(spec["endpoints"]["path"], spec["endpoints"]["sha256"])
    counts, base_counts, per_image = Counter(), Counter(), {}
    physical = set()
    with endpoint.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            require(row["task"] == task and row["split"] == "test_noisy"
                    and row["setting"]["id"] == settings[identity] and 0 <= row["label"] < k
                    and row["noise_level"] in LEVELS, "Native identity or stimulus differs")
            index, repeat = row["index"], row["repeat"]
            identity_key = (row["source_id"], row["label"], row["noise_level"])
            prior, seen = per_image.setdefault(index, (identity_key, set()))
            require(prior == identity_key and 0 <= repeat < repeats and repeat not in seen,
                    "Duplicated or mismatched native image/repeat")
            path = row["physical_native_path"]
            key = tuple(path[field] for field in ("ref", "version", "batch", "slot", "seed"))
            require(key not in physical and path["version"] == 1 and path["slot"] == row["slot"]
                    and path["seed"] == row["native_seed"], "Unverified or duplicated physical repeat")
            physical.add(key)
            seen.add(repeat)
            choice = row["choice"]
            if choice < 0:
                require(choice == -1 and row["tie"] != row["timeout"], "Unknown native rejection")
                choice = k + int(row["timeout"])
            else:
                require(0 <= choice < k and not (row["tie"] or row["timeout"]), "Invalid native response")
            condition = (row["noise_level"], row["label"], choice)
            counts[condition] += 1
            if repeat == 0:
                base_counts[condition] += 1
    require(set(per_image) == set(range(180 * k)) and len({meta for meta, _ in per_image.values()}) == 180 * k
            and all(seen == set(range(repeats)) for _, seen in per_image.values()), "Incomplete original repeat support")
    require(len(target["human_group_choices"]) == len(target["cells"]) == 5*k, "Missing original human choice cells")
    cells = []
    gaps, divergences = [], []
    for j, cell in enumerate(target["cells"]):
        noise, label = cell["noise_level"], cell["label"]
        n = sum(counts[noise, label, choice] for choice in range(k+2))
        native = [counts[noise, label, choice] for choice in range(k+2)]
        observed = target["human_group_choices"][j]
        require(n == 36*repeats and abs(sum(observed) - 1) < 1e-10
                and abs(observed[label] - cell["human_accuracy"]) < 1e-10
                and abs(base_counts[noise, label, label]/36 - cell["original_native_accuracy"]) < 1e-10,
                "Repeat-zero reference and verified human cell did not replay")
        model = [count / n for count in native]
        midpoint = [(a + b) / 2 for a, b in zip(observed, model, strict=True)]
        divergences.append(sum(.5 * p * log2(p / m) for arm in (observed, model)
                               for p, m in zip(arm, midpoint, strict=True) if p > 0.))
        gaps.append(abs(model[label] - observed[label]))
        cells.append(dict(task=task, model=identity, noise=noise, stimulus=classes[label],
                          human_accuracy=observed[label], wang_accuracy=native[label]/n, wang_paths=n,
                          wang_ties=native[k], wang_timeouts=native[k+1]))
    focal = []
    for label, choice in FOCAL[task]:
        j = (len(LEVELS) - 1) * k + label
        focal.append(dict(task=task, stimulus=classes[label], answer=classes[choice], noise=.92,
                          human=target["human_group_choices"][j][choice],
                          native=counts[.92,label,choice]/(36*repeats),
                          native_choices=counts[.92,label,choice], native_paths=36*repeats))
    return dict(model=identity, images=len(per_image), repeats=repeats, class_noise_accuracy_mae=sum(gaps)/len(gaps),
                class_noise_choice_jsd=sum(divergences)/len(divergences), native_paths=len(physical),
                human_observations=target["original_observations"],
                ties=sum(count for (*_, choice), count in counts.items() if choice == k),
                timeouts=sum(count for (*_, choice), count in counts.items() if choice == k+1),
                at_92={arm: sum(c[f"{arm}_accuracy"] for c in cells if c["noise"] == .92)/k for arm in ("human", "wang")},
                focal=focal, cells=cells)


def render(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1.8, 1]})
    fig.suptitle("Direct Wang choices vs. human responses", fontsize=17, fontweight="semibold")
    for i, (task, row) in enumerate(result.items()):
        ax, bar = axes[i]
        labels = TASKS[task][1]
        repeat_label = f"{row['repeats']} native " + ("repeat" if row["repeats"] == 1 else "repeats") + " per image"
        for arm, color, marker in (("human", HUMAN, "o"), ("wang", WANG, "s")):
            y = [100 * sum(c[f"{arm}_accuracy"] for c in row["cells"] if c["noise"] == noise)/len(labels)
                 for noise in LEVELS]
            ax.plot([100*noise for noise in LEVELS], y, color=color, marker=marker, linewidth=2.4, zorder=3)
        ax.set(title=f"{len(labels)} choices · {row['model']} · {repeat_label}",
               ylim=(25, 100), ylabel="Correct responses", xticks=[100*noise for noise in LEVELS],
               xlabel="Gray-pixel noise (%)" if i else None)
        ax.yaxis.set_major_formatter(PercentFormatter())
        for j, cell in enumerate(row["focal"]):
            bar.barh(j - .15, 100*cell["human"], height=.25, color=HUMAN, zorder=3)
            bar.barh(j + .15, 100*cell["native"], height=.25, color=WANG, zorder=3)
            for offset, arm in ((-.15, "human"), (.15, "native")):
                value = 100*cell[arm]
                bar.text(value + .65, j + offset, f"{value:.1f}%", va="center", fontsize=9)
        bar.set(title="Specific wrong choices at 92% noise", xlim=(0, 35), xticks=(0, 10, 20, 30),
                yticks=list(range(len(row["focal"]))),
                yticklabels=[f"{c['stimulus']} → {c['answer']}" for c in row["focal"]])
        bar.invert_yaxis()
        bar.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y", alpha=.18)
        bar.grid(axis="x", alpha=.18)
        for axis in (ax, bar):
            axis.spines[["right", "top"]].set_visible(False)
    fig.legend(handles=[Line2D([0],[0], color=color, lw=2.4, marker=marker, label=label)
                        for label, color, marker in (("Human", HUMAN, "o"), ("Wang · raw choice", WANG, "s"))],
               loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(output):
    import numpy as np

    registration = read(checked(REGISTRATION, REFERENCE_SHA))
    review = read(checked(HUMAN_REVIEW, REVIEW_SHA))
    prior = read(checked(review["comparison"]["path"], review["comparison"]["sha256"]))
    require(prior["registration"] == bind(REGISTRATION), "Reference and human review differ")
    result = {}
    for task in TASKS:
        r = prior["results"][task]["result"]
        archive = read(checked(r["path"], r["sha256"]))["arrays"]
        with np.load(checked(archive["path"], archive["sha256"]), allow_pickle=False) as z:
            target = dict(review["results"][task], human_group_choices=z["human_group_choices"].copy())
        result[task] = tally(task, registration["tasks"][task], target)
    require(sum(row["human_observations"] for row in result.values()) == 25200, "Missing original human rows")
    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "Use a fresh report under work")
    output.mkdir()
    cells = [cell for row in result.values() for cell in row["cells"]]
    table = output / "raw_choice_curves.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    figure = output / "raw_wang_vs_humans.png"
    render(result, figure)
    report = output / "comparison.json"
    with report.open("x", encoding="utf-8") as stream:
        json.dump(dict(status="verified_raw_archived_choices", source=bind(__file__), prior_human_review=bind(HUMAN_REVIEW),
            raw_reference=bind(REGISTRATION), tasks=result, figure=bind(figure), table=bind(table),
            new_neural_paths=0, post_decision_calibration_used=False, independent_test_claim=False), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return bind(report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
