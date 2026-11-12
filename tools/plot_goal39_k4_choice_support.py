"""Plot the sealed four-choice empirical native support audit."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.audit_goal39_k4_w0_choice_support import SCHEMA, archive


def render(report_path, output):
    report=archive.read(report_path)
    archive.require(report["schema"]==SCHEMA and report["status"]=="ownTRAIN_choice_support_complete"
                    and report["held_outcomes_read"] is False and not output.exists(), "Use a fresh output for the sealed report")
    rows=sorted(report["by_noise"].items(),key=lambda row:float(row[0]))
    labels=[f"{100*float(level):.0f}%" for level,_ in rows]
    x=np.arange(len(rows))
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    left,right=axes
    percentages=[100*row["missing_fraction_of_human_wrong_trials"] for _,row in rows]
    left.bar(x,percentages,color="#245F73",width=.57)
    for pos,ratio in zip(x,percentages,strict=True):
        left.text(pos,ratio-4,f"{ratio:.1f}%",color="white",ha="center",va="top",fontsize=9)
    left.set(title="Human wrong choices missing from the 10 repeats",
             ylabel="Share of human wrong choices (%)",ylim=(0,105))
    for key,label,color,line in (
        ("mean_image_empirical_jsd","Observed 10-repeat distribution","#245F73","-"),
        ("mean_image_observed_support_minimum_jsd","Best possible reweighting of observed choices","#AA572F","--"),
    ):
        right.plot(x,[row[key] for _,row in rows],line,marker="o",markersize=4,color=color,label=label)
    right.set(title="Image-level choice-distribution gap",ylabel="Mean Jensen–Shannon divergence (bits)",ylim=(0,.3))
    right.legend(loc="upper left",frameon=False,fontsize=8)
    for ax in axes:
        ax.set(xticks=x,xticklabels=labels,xlabel="Image noise")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.18)
    fig.suptitle(f"Four-choice protected Wang model · {report['overall']['images']} training images",fontsize=15)
    fig.savefig(output,dpi=190,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    render(args.report,args.output)
