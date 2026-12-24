"""R10 comparison figures at manuscript scale. Only published aggregates are read.

Use --out to write editable SVG and vector PDF files to a single directory.
By default export to the corresponding A44 or A39 record. For a source package,
keep posthoc.csv and postchoice_stats.csv together and pass --data DIR.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
A44 = ROOT / "04_statistics" / "A44_strengths" / "files"
A39 = ROOT / "05_neural" / "A39_wang" / "files"
INK, SUB, GRID = "#183650", "#435F77", "#D8E2E9"
TEAL, BLUE, RUST = "#007B71", "#215DA4", "#A14B23"
WIDTH = 173.8
TASKS = ("3class", "4class")
for weight in ("normal", "bold"):
    font_manager.findfont(font_manager.FontProperties(family="Arial", weight=weight),
                          fallback_to_default=False)
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#8FA6B8",
    "axes.linewidth": .55, "xtick.color": SUB, "ytick.color": SUB,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.3, "ytick.major.size": 2.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.0, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "pdf.use14corefonts": False, "svg.fonttype": "none",
    "svg.hashsalt": "R10-conditional-comparisons", "figure.facecolor": "white"
})


def source(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sheet(height):
    return plt.figure(figsize=(WIDTH/25.4, height/25.4))


def panel(fig, x, y, w, h):
    H = fig.get_figheight()*25.4
    return fig.add_axes([x/WIDTH, 1-(y+h)/H, w/WIDTH, h/H])


def label(fig, x, y, text, size=8, bold=False, align="left", color=INK):
    fig.text(x/WIDTH, 1-y/(25.4*fig.get_figheight()), text, ha=align, va="center",
             color=color, size=size, weight="bold" if bold else "normal")


def header(fig, x, y, letter, text):
    label(fig, x, y, letter, 10.5, True)
    label(fig, x+6, y, text, 9, True)


def key(fig, y, styles):
    handles = [legend_item(title, color, shape, ls) for title, color, shape, ls in styles]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1-y/(fig.get_figheight()*25.4)),
               ncol=len(handles), columnspacing=2.4, handletextpad=.55, handlelength=2.4,
               borderaxespad=0, fontsize=8)


def legend_item(title, color, shape, ls):
    if ls == "None":
        return Line2D([], [], label=title, marker=shape, ms=3.8, color=color, mew=.75, ls=ls)
    return Line2D([], [], label=title, marker=shape, ms=4.8 if shape == "s" else 4,
                  mfc="white" if shape == "s" else color, mew=.85 if shape == "s" else .6,
                  mec=color if shape == "s" else "white",
                  color=color, ls=ls, lw=1.0)


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "svg"):
        meta = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {"Date": None}
        fig.savefig(folder / (name+"."+fmt), metadata=meta)
    plt.close(fig)


def brier(src, out):
    """173.8 x 107 mm. Equal participant and category weights."""
    table = source(src, "posthoc.csv")
    levels = [68, 74, 80, 86, 92]
    fig = sheet(107)
    key(fig, 3.4, [("Wang", TEAL, "o", "-"), ("Simple accumulator", RUST, "s", "--"),
                   ("Uniform choice", SUB, "None", ":")])
    for j, task in enumerate(TASKS):
        rows = sorted([r for r in table if r["task"] == task], key=lambda r:int(r["replacement_pct"]))
        assert [int(r["replacement_pct"]) for r in rows] == levels
        assert all(int(r["n"]) == 20 and int(r["df"]) == 19 for r in rows)
        x = j * 87.6
        header(fig, x+1, 10.5, "AB"[j], ["Three choices", "Four choices"][j])
        header(fig, x+1, 51.8, "CD"[j], "Paired difference")
        a = panel(fig, x+16, 15.3, 67.8, 28)
        b = panel(fig, x+16, 56.8, 67.8, 28)
        for ax in (a, b):
            ax.set(xlim=(64.9, 95.1), xticks=levels)
            ax.grid(axis="y", color=GRID, lw=.48)
            ax.tick_params(pad=2.2)
        a.set(ylim=(0, 1.44), yticks=[0, .4, .8, 1.2], ylabel="Brier score")
        a.axhline(1-1/(3+j), color=SUB, lw=.95, ls=":")
        for col, color, marker, ls in [("accumulator", RUST, "s", "--"), ("wang", TEAL, "o", "-")]:
            a.plot(levels, [float(r[col]) for r in rows], color=color, ls=ls, marker=marker,
                   ms=5.3 if marker == "s" else 3.8, mfc="white" if marker == "s" else color,
                   mec=color if marker == "s" else "white", mew=.87 if marker == "s" else .45, lw=1.05)
        b.set(ylim=(-.022,.12), yticks=[0,.05,.10], ylabel="Brier difference")
        b.axhline(0, color=SUB, lw=.75, ls="--")
        for level, r in zip(levels, rows):
            v, lo, hi, p = [float(r[col]) for col in ("advantage","low95","high95","p_holm10")]
            assert math.isclose(v, float(r["accumulator"])-float(r["wang"]), abs_tol=1e-10)
            assert lo < v < hi
            passed = r["passes_both"] == "True"
            assert passed == (p < .05 and r["interaction_pass"] == "True")
            b.errorbar(level, v, yerr=[[v-lo], [hi-v]], fmt="o", color=BLUE, mfc=BLUE if passed else "white",
                       mew=1, ms=4.1, elinewidth=.95, capsize=2.5, zorder=4)
            xpos = x+16+67.8*(level-64.9)/(95.1-64.9)
            label(fig, xpos, 93.6, "<0.001" if p < .001 else f"{p:.4f}", 7.8,
                  align="center", color=BLUE if passed else SUB)
        b.set_xlabel("Foreground replacement (%)", labelpad=27.9)
        label(fig, x+1.2, 93.6, "Holm p", 8, True)
    save(fig, out, "brier_by_level")


def competition(src, out):
    """173.8 x 89 mm. Same eligible error paths at both follow-up times."""
    rows = source(src, "postchoice_stats.csv")
    fig = sheet(89)
    key(fig, 3.4, [("50 ms after choice", BLUE, "o", "None"),
                   ("100 ms after choice", TEAL, "s", "None")])
    header(fig, 1, 58.5, "C", "Change in the share of errors led by the target")
    c = panel(fig, 27, 62.8, 88, 13.4)
    c.set(yticks=[1, 0], yticklabels=["Three choices", "Four choices"],
          ylim=(-.55, 1.55), xticks=[0, 5, 10, 15, 20], xlim=(-1, 20.5),
          xlabel="Change (percentage points)")
    c.grid(axis="x", color=GRID, lw=.55)
    c.axvline(0, ls="--", lw=.75, color=SUB)
    c.tick_params(axis="y", length=0, pad=4)
    c.spines["left"].set_visible(False)
    label(fig, 145, 58.5, "Estimate [adjusted interval]", 8, True, "center")
    for j, task in enumerate(TASKS):
        taskrows = {r["state"]:r for r in rows if r["task"] == task}
        hit = taskrows["target"]
        total = int(hit["eligible"])
        x = 87.5*j
        header(fig, x+1, 10.8, "AB"[j], ["Three choices", "Four choices"][j])
        label(fig, x+83.8, 10.8, f"{total:,} eligible errors", align="right", color=SUB)
        a = panel(fig, x+27, 15, 56.8, 27)
        a.set(yticks=[2,1,0], yticklabels=["Chosen option", "Target", "Other error"],
              xticks=[0,20,40,60,80], xlim=(-3,89), ylim=(-.58,2.58),
              xlabel="Share of eligible errors (%)")
        a.grid(axis="x", color=GRID, lw=.55)
        a.tick_params(axis="y", length=0, pad=4)
        a.spines["left"].set_visible(False)
        for t, dy, symbol, color in [("50",.165,"o",BLUE), ("100",-.165,"s",TEAL)]:
            assert sum(int(r["n"+t]) for r in taskrows.values()) == total
            for y, state in enumerate(["other", "target", "chosen"]):
                r = taskrows[state]
                v, lo, hi = (float(r[col+t]) for col in ("pct", "lo", "hi"))
                assert lo <= v <= hi and abs(v-100*int(r["n"+t])/total)<1e-7
                a.errorbar(v, y+dy, xerr=[[v-lo],[hi-v]], fmt=symbol, ms=3.8,
                           capsize=2.0, lw=.95, elinewidth=.95, mew=.75, color=color)
        v, lo, hi = (float(hit[k]) for k in ("change_pp","lo_bonf","hi_bonf"))
        assert math.isclose(v, float(hit["pct100"])-float(hit["pct50"]), abs_tol=1e-7)
        c.errorbar(v, 1-j, xerr=[[v-lo],[hi-v]], fmt="o", color=INK, capsize=2.5, ms=4.1,
                   elinewidth=1.05)
        label(fig, 145, 62.8+13.4*(.55+j)/2.1, f"{v:+.2f}   [{lo:.2f}, {hi:.2f}]", 8.5,
              align="center")
    save(fig, out, "postchoice_followup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with both aggregate source tables")
    parser.add_argument("--out", type=Path, help="Single destination for all figures")
    args = parser.parse_args()
    if args.data is None and all((HERE / name).exists() for name in ("posthoc.csv", "postchoice_stats.csv")):
        args.data = HERE
    if args.data and args.out is None:
        args.out = HERE / "rebuilt"
    brier(args.data or A44, args.out or A44)
    competition(args.data or A39, args.out or A39)
