"""Plot paired four-choice sensory effects without interpreting dose as behavior."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools import audit_goal44_k4_t6_leader_floor as audit
from tools.compare_goal38_sensory_reporting import save_new


REPORT_SHA = "10635dde5c7596d6da82d1916e910059b4b480d5b32868424ea275e27436b590"
STYLES = (("W0", "#233549", "-"), ("t6", "#b95d20", "--"), ("Per-bin floor", "#087f78", "-."))


def series(values, widths, option, omission):
    sums = np.cumsum(values * widths[:, None], axis=0)
    lead = sums[:, option]
    if omission:
        return (lead-np.max(np.delete(sums,option,axis=1),axis=1))/np.cumsum(widths)
    total = sums.sum(axis=1)
    return np.divide(100*lead,total,out=np.full(len(total),np.nan),where=total>0.)


def main(output):
    report = audit.ref(audit.OUT)
    audit.require(report["sha256"]==REPORT_SHA and output.suffix==".png" and not output.exists()
                  and output.parent.resolve()==audit.WORK.resolve(), "Use the exact screen and a fresh plot path")
    diagnostic = audit.read(audit.bound(report))
    lock = audit.read(audit.bound(diagnostic["registration"]))
    _,_,refs,_,_,selected,t6,*_ = audit.build.inputs()
    protocol = audit.read(audit.bound(refs["protocol"]))
    path,digest = audit.sensory.FILES["visual_inspection"]
    w0,gain,_,_,ticks = audit.sensory.frozen_inputs(
        audit.read(audit.bound(dict(path=str(path),sha256=digest))),protocol)
    widths = np.diff(ticks)
    endpoints = (ticks[1:]-ticks[0])*.1
    fig,axes = plt.subplots(2,2,figsize=(10.6,6.9),sharex=True,sharey="row",layout="constrained")
    details = audit.read(audit.bound(lock["physical"]))["changes"]
    items = [item for item in details if item["became_timeout"]] + [item for item in details if item["lost_easy_correct"]]
    audit.require(len(items)==4, "Expected the four verified protection failures")
    for ax,item in zip(axes.flat,items,strict=True):
        i,option = item["index"],item["original_state"]
        omission = item["became_timeout"]
        audit.require(i in selected, "Failure path escaped the locked gate")
        base,original = w0[i]*gain,t6[i]*gain
        protected,_,matched = audit.transfer(base,original)
        for (name,color,line),v in zip(STYLES,(base,original,protected),strict=True):
            ax.plot(endpoints,series(v,widths,option,omission),label=name,color=color,ls=line,lw=2)
        base_endpoint = series(base,widths,option,omission)[-1]
        matched_endpoint = series(matched,widths,option,omission)[-1]
        floor = .5*base_endpoint if omission else .5*(base_endpoint+matched_endpoint)
        ax.axhline(floor,color="#687581",ls=":",lw=1.3,label="Full-window target")
        ax.set_title(f'{"Omission" if omission else "Easy correct response lost"} · {item["label"]} {int(item["noise"]*100+.5)}%',loc="left",fontsize=11)
        ax.grid(axis="y",color="#e8edf0")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(0,1000)
    axes[0,0].set_ylabel("Gap for W0’s chosen option (Hz)")
    axes[1,0].set_ylabel("W0’s chosen option share (%)")
    for ax in axes[1]:
        ax.set_xlabel("Elapsed sensory input (ms)")
    fig.suptitle("Four-choice sensory dose at four verified protection failures",fontsize=14,fontweight="bold")
    axes[0,1].legend(loc="best",fontsize=9,frameon=False)
    with output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=180,facecolor="white")
    plt.close(fig)
    return save_new(output.with_suffix(".json"),dict(status="plot_from_exact_archived_schedules",
                    source=audit.ref(Path(__file__)),report=report,image=audit.ref(output),
                    selected_cases=4,raw_human_rows_read=False,held_outcomes_read=False,new_native_paths=0))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    print(main(parser.parse_args().output))

