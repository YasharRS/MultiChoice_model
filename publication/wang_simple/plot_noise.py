"""Render the six Appendix H panels from aggregate CSV data at 173.8 × 158 mm."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D

NOISE = np.array([68, 74, 80, 86, 92])
LABELS = ("Human", "Wang (R10)", "Simple accumulator")
COLORS = ("#1A1A1A", "#397DB8", "#C55C1B")
STYLES = ("solid", "solid", (0, (3.7, 2.1)))
ENDPOINTS = ("accuracy_percent", "departure_ms", "confidence_0_100")
YLAB = ("Accuracy (%)", "Decision time (ms)", "Confidence (0–100)")
WIDTH, HEIGHT = 173.8, 158
PANELS = {
    (3, 0): ((35, 80), [40, 50, 60, 70, 80]),
    (4, 0): ((55, 100), [60, 70, 80, 90, 100]),
    (3, 1): ((540, 880), [550, 625, 700, 775, 850]),
    (4, 1): ((390, 730), [400, 475, 550, 625, 700]),
    (3, 2): ((35, 85), [40, 50, 60, 70, 80]),
    (4, 2): ((55, 90), [55, 65, 75, 85]),
}


def read_values(path):
    """Require each task, series and noise level once. Only human SEMs are optional."""
    fields = {"task", "series", "noise_percent", "unit_n", *ENDPOINTS}
    fields.update(name + "_SEM" for name in ENDPOINTS)
    entries = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (
            not reader.fieldnames
            or set(reader.fieldnames) != fields
            or len(reader.fieldnames) != len(fields)
        ):
            raise ValueError(
                "Expected the noise_values.csv columns with one mean and SEM per endpoint"
            )
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Wrong column count on line {line}")
            key = row["task"], row["series"], int(row["noise_percent"])
            if key in entries:
                raise ValueError(f"Duplicate row for {key}")
            if int(row["unit_n"]) != (20 if row["series"] == "Human" else 10):
                raise ValueError(f"Expected 20 participants or 10 model repeats on line {line}")
            entries[key] = row

    expected = {
        (task, label, noise) for task in ("3AFC", "4AFC") for label in LABELS for noise in NOISE
    }
    if entries.keys() != expected:
        raise ValueError("Expected all 30 combinations of task, series and noise level")
    human_missing = [
        row[field + "_SEM"] == ""
        for row in entries.values()
        if row["series"] == "Human"
        for field in ENDPOINTS
    ]
    if any(human_missing) and not all(human_missing):
        raise ValueError("Provide all 30 human SEMs or leave all 30 fields blank")
    public = all(human_missing)
    curves = {}
    for k in (3, 4):
        for i, label in enumerate(LABELS):
            rows = [entries[f"{k}AFC", label, noise] for noise in NOISE]
            for j, field in enumerate(ENDPOINTS):
                center = np.array([float(row[field]) for row in rows])
                lo, hi = PANELS[k, j][0]
                if not np.all((lo < center) & (center < hi)):
                    raise ValueError(f"Invalid or out-of-range {field} for {k}AFC {label}")
                sem = None
                if i != 0 or not public:
                    sem = np.array([float(row[field + "_SEM"]) for row in rows])
                    if not np.all((sem >= 0) & (center - sem > lo) & (center + sem < hi)):
                        raise ValueError(f"Invalid or clipped {field} SEM for {k}AFC {label}")
                curves[k, j, i] = center, sem
    return curves, public


def draw(curves, output, public):
    """Preserve the manuscript layout and omit unavailable human error bars."""
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.62,
            "axes.edgecolor": "#6A7A89",
            "axes.labelcolor": "#1E3040",
            "xtick.color": "#344556",
            "ytick.color": "#344556",
            "xtick.major.width": 0.62,
            "ytick.major.width": 0.62,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "svg.fonttype": "none",
            "svg.hashsalt": "noise-comparison",
            "pdf.fonttype": 42,
            "lines.linewidth": 1.0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )
    fonts = {
        findfont(FontProperties(family="Arial", weight=w), fallback_to_default=False)
        for w in ("normal", "bold")
    }
    if len(fonts) != 2:
        raise ValueError("Install both Arial Regular and Arial Bold")

    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))

    def at(x, y):
        return x / WIDTH, y / HEIGHT

    handles = [
        Line2D([], [], lw=1.15, color=c, ls=ls, label=label)
        for c, ls, label in zip(COLORS, STYLES, LABELS)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=at(WIDTH / 2, 152.2),
        frameon=False,
        ncol=3,
        columnspacing=2.45,
        handlelength=2.8,
        handletextpad=0.7,
        fontsize=8.5,
    )
    main = "#23394C"
    rects = []
    for col, k in enumerate((3, 4)):
        x0 = (17.1, 103.0)[col]
        w = 66.25
        fig.text(
            *at(x0 + w / 2, 143.5),
            f"{k}AFC",
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            color=main,
        )
        for x1, x2 in [(x0, x0 + w / 2 - 8.3), (x0 + w / 2 + 8.3, x0 + w)]:
            fig.add_artist(
                Line2D(
                    [x1 / WIDTH, x2 / WIDTH],
                    [143.5 / HEIGHT] * 2,
                    transform=fig.transFigure,
                    color="#CBD7DF",
                    lw=0.65,
                )
            )
        for row, y0 in enumerate((104.2, 59.0, 13.8)):
            h = 31.7
            ax = fig.add_axes([x0 / WIDTH, y0 / HEIGHT, w / WIDTH, h / HEIGHT])
            pane = chr(ord("A") + 2 * row + col)
            fig.text(
                *at(x0 - 14.3, y0 + h + 1.45),
                pane,
                fontsize=10.5,
                weight="bold",
                color=main,
                va="center",
                ha="left",
            )
            limits, ticks = PANELS[k, row]
            ax.set(xlim=(66.8, 93.2), xticks=NOISE, ylim=limits, yticks=ticks, ylabel=YLAB[row])
            if row == 2:
                ax.set_xlabel("Noise level (%)", labelpad=4.4)
            ax.yaxis.set_label_coords(-0.175, 0.50)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DCE5EB", lw=0.45)
            for i in range(3):
                center, sem = curves[k, row, i]
                ax.plot(NOISE, center, ls=STYLES[i], color=COLORS[i], lw=1.05, zorder=2 + i)
                if sem is not None:
                    ax.errorbar(
                        NOISE,
                        center,
                        yerr=sem,
                        fmt="none",
                        ecolor=COLORS[i],
                        elinewidth=0.8,
                        capsize=3,
                        capthick=0.8,
                        zorder=5 + i * 0.1,
                    )
            rects.append((pane, ax))
    fig.canvas.draw()
    for pane, ax in rects:
        bb = ax.get_tightbbox(fig.canvas.get_renderer())
        if not (0 < bb.x0 < bb.x1 < fig.bbox.x1 and 0 < bb.y0 < bb.y1 < fig.bbox.y1):
            raise ValueError(f"Panel {pane} extends beyond the figure")
    output.mkdir(parents=True, exist_ok=False)
    stem = "noise_comparison_public" if public else "noise_comparison"
    for ext in ("svg", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", metadata={"Creator": "R10 comparison, plot_noise.py"})
    plt.close(fig)
    print(f"Wrote {stem}.pdf and {stem}.svg at {WIDTH} x {HEIGHT} mm to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", required=True, type=Path, help="Aggregate noise_values.csv")
    parser.add_argument("--out", required=True, type=Path, help="New folder outside the repository")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose a new folder outside the repository")
    try:
        curves, public = read_values(args.values)
        if public:
            print(
                "Human SEMs are unavailable. The public plot shows error bars for the two models only."
            )
        draw(curves, output, public)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
