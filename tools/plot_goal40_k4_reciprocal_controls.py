"""Plot the sealed Goal40 K4 r1 device-0 cup and pear rotating controls."""
from argparse import ArgumentParser
from pathlib import Path

from tools import score_goal40_k4_reciprocal_nmda as score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from decision.goal40_reciprocal_nmda_cuda import control_schedules
from decision.readout import causal_rates
from tools.protected_kinetic_api import bind, read
from tools.windows_artifact_inventory import WindowsArtifactInventory


PREP_SHA = "3d6684a0a374179f86d560a15d89f4d88f08f697c7bb60ac5ae703f32c502ca8"
REF = "ibrainbytes/wang-g40-rnmda-4c-r1-20261112t024136z"
REPORT_SHA = "8671ab327f96da83a35427fef8c56d2eb022e44ae8eb5cd1610ec0d2f0af990b"
ACTIVITY_SHA = {
    "zero": "0e09b9a1d503e718cf8563a059f884eaecffdb423457d0e911048fab270d0049",
    "reciprocal": "5f1e9aed8470df00e2ce7c880fd7f1cd67fc38111252bf43cd4b2d743a2904cb",
}
COLORS = {"target": "#09696d", "rival": "#b64022", "drive": "#e3e9f2", "ink": "#243447"}


def load(preparation):
    _, prep, _, _ = score.load_preparation(preparation, PREP_SHA)
    root = preparation.parent
    manifest = score.read_ref(prep["jobs_manifest"])
    job, = (j for j in manifest["jobs"] if j["kernel_slug"] == REF)
    deployment = read(root / "deployment.json")["jobs"][job["job"]]
    inv = WindowsArtifactInventory(root / "artifact_inventory" / (job["job"] + ".json"), job, deployment, root)
    score.require(inv.value["backup_complete"] and inv.value["version_number"] == 1,
                  "Complete preserved r1 version-1 artifact inventory required")
    prefix = "human_outputs/gpu_validation/preferred_controls"
    report_path = inv.get(prefix + "/report.json")
    report = read(report_path)
    policy = job["decision_readout"]
    score.require(bind(report_path)["sha256"] == REPORT_SHA
                  and report["status"] == "failed_preferred_controls"
                  and report["decision_readout_policy"] == policy and policy["threshold_hz"] == 20.,
                  "The exact measured device-0 rotating control is required")
    schedules, labels = control_schedules(score.CFG)
    score.require(labels.tolist() == report["rotating_preferred_slot_labels"], "Rotating control slots differ")
    results = {}
    for arm, fraction in (("zero", 0.), ("reciprocal", score.FRACTION)):
        name = arm + "_rotating"
        case = report["cases"][name]
        receipt_path = prefix + "/" + name + "_arguments.json"
        receipt = score.fraction_receipt(inv, receipt_path, schedules["rotating"].rates_hz, score.CFG, fraction)
        score.verify_receipt_hash(inv, receipt_path, receipt, case["runtime_argument_receipt"])
        activity = inv.get(prefix + "/" + name + ".npz")
        score.require(bind(activity)["sha256"] == case["output_sha256"] == ACTIVITY_SHA[arm],
                      "Sealed rotating control spike counts changed")
        raw = score.arrays(activity)
        values = score.policy_values(raw, policy)
        score.require(all(np.array_equal(raw["decision_" + key], value, equal_nan=True)
                          for key, value in values.items()), "Saved decisions differ from the raw spikes")
        rates = causal_rates(raw["pool_counts"], dt_ms=score.CFG.dt_ms, pool_size=score.CFG.pool_size, window_ms=50.)
        results[arm] = raw["time_ms"], rates, values
    return labels, policy["threshold_hz"], results


def plot(preparation, output):
    labels, threshold, results = load(preparation)
    score.require(output.suffix.lower() == ".png" and not output.exists(), "Use a fresh PNG output")
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.5), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.091, right=.972, top=.84, bottom=.19, hspace=.42, wspace=.15)
    for row, target in enumerate((2, 3)):
        members = labels == target
        score.require(members.sum() == 4, "Exactly four preferred slots per class")
        rival = 5 - target
        for column, (arm, title) in enumerate((("zero", "Protected W0"), ("reciprocal", "Reciprocal NMDA .25"))):
            ax = axes[row, column]
            clock, rates, outcomes = results[arm]
            ax.axvspan(score.CFG.stim_on_ms, score.CFG.stim_off_ms, color=COLORS["drive"], lw=0, zorder=0)
            for pool, role in ((target, "target"), (rival, "rival")):
                selected = rates[members, pool]
                ax.fill_between(clock, selected.min(axis=0), selected.max(axis=0), color=COLORS[role], alpha=.16)
                ax.plot(clock, selected.mean(axis=0), color=COLORS[role], lw=1.45)
            ax.axhline(threshold, color="#566578", lw=.9, ls=(0, (5, 3)))
            correct = int((outcomes["choice"][members] == target).sum())
            timeouts = int(outcomes["timeout"][members].sum())
            wrong = int(members.sum()) - correct - timeouts
            timeout_label = "timeout" if timeouts == 1 else "timeouts"
            text = f"{correct}/4 correct   |   {timeouts} {timeout_label}"
            if wrong:
                text += f"   |   {wrong} wrong"
            ax.text(.985, .965, text, ha="right", va="top", transform=ax.transAxes,
                    fontsize=8.4, color=COLORS["ink"],
                    bbox=dict(boxstyle="round,pad=.24", fc="white", ec="none", alpha=.86))
            ax.set_title(f"{score.archive.CLASSES[target].title()} preferred · {title}",
                         color=COLORS["ink"], loc="left", fontsize=10, weight="bold")
            ax.set_xlim(0, 3000)
            ax.set_ylim(0, 49)
            ax.set_yticks([0, 10, 20, 30, 40])
            ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#8c99a7")
            ax.tick_params(colors=COLORS["ink"], labelsize=8.5, length=3)
            if column == 0:
                ax.set_ylabel("Population rate (Hz)", fontsize=9, color=COLORS["ink"])
    fig.text(.091, .953, "Reciprocal NMDA suppresses the preferred cup and pear responses",
             fontsize=15, weight="bold", color=COLORS["ink"])
    fig.text(.091, .912, "K4 rotating-drive control, r1 v1 device 0 · paired physical slots · no human trials",
             fontsize=9.3, color=COLORS["ink"])
    fig.supxlabel("Simulation time (ms)", y=.132, fontsize=9, color=COLORS["ink"])
    fig.legend(
        handles=[
            Line2D([], [], lw=1.6, color=COLORS["target"], label="Preferred pool"),
            Line2D([], [], lw=1.6, color=COLORS["rival"], label="Reciprocal pool"),
            Line2D([], [], lw=.9, ls=(0, (5, 3)), color="#566578", label="20 Hz threshold"),
            Patch(facecolor=COLORS["drive"], label="Drive on · 50–1,050 ms"),
        ],
        loc="lower center", bbox_to_anchor=(.53, .067), ncol=4, frameon=False, fontsize=8.6,
    )
    fig.text(.091, .045, "Curves show the mean and min–max across four slots per class. Rates use the causal 50 ms window.",
             fontsize=8, color=COLORS["ink"])
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=200, metadata={"Source": REF + " v1 device 0",
                    "W0 rotating SHA256": ACTIVITY_SHA["zero"],
                    "Reciprocal rotating SHA256": ACTIVITY_SHA["reciprocal"]})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.preparation.resolve(strict=True), args.output.resolve())
    print(bind(args.output))
