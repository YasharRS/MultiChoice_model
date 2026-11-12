"""Bound class/noise fit from the protected K4 observed R10 choice support."""
from argparse import ArgumentParser
from pathlib import Path

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_k4_w0_choice_support as support_audit
from tools import goal39_k4_archive as archive
import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_k4_R10_aggregate_support_bound_v1"


def register(output):
    path = probe.OUT/"k4_w0_r10_choice_support_01.json"
    previous = read(path)
    require(previous["schema"]==support_audit.SCHEMA and not previous["held_outcomes_read"],
            "Exact earlier observed support is required")
    return save_new(output,dict(schema=SCHEMA,status="locked_before_aggregate_support_analysis",
        source=bind(__file__),prior=bind(path),adapter=bind(archive.__file__),
        method="Permit arbitrary image-specific weights on outcomes observed in its ten exact native repeats. "
               "For each event subset the aggregate probability is confined to the proportion of images with "
               "support contained in that subset through the proportion with any support in it. Binary JSD of "
               "the closest allowable mass lower-bounds full JSD by data processing. Take the maximum of 62 "
               "nonempty proper subsets per cell. For accuracy the single correct-class event gives the "
               "exact independent lower bound. Average over the original equally weighted class/noise cells.",
        scope="source_0 ownTRAIN only. Bounds apply to reweighting the finite observed archive. They neither "
              "qualify an oracle or establish the true latent support of the simulator.",
        held_outcomes_allowed=False,recorded_at=now()))


def binary_jsd(p,q):
    human = np.stack([p,1-p],axis=1)
    model = np.stack([q,1-q],axis=1)
    return support_audit.jsd(human,model)


def cell_bound(human,native,label):
    k=native.shape[1]
    states=(np.arange(1,2**k-1)[:,None] & (1<<np.arange(k))) != 0
    present=native>0
    possible=(present.astype(int)@states.T.astype(int))>0
    required=~((present.astype(int)@(~states).T.astype(int))>0)
    lo,hi=required.mean(0),possible.mean(0)
    empirical=human.mean(0)
    observed=native.mean(0)
    p=states@empirical
    q=states@observed
    require(np.all(lo<=q+1e-12) and np.all(q<=hi+1e-12),"Actual choice mass violates support bounds")
    close=np.clip(p,lo,hi)
    j=binary_jsd(p,close)
    worst=int(np.argmax(j))
    singleton=np.flatnonzero(states[:,label] & (states.sum(1)==1)).item()
    measured_jsd=float(support_audit.jsd(empirical[None],observed[None])[0])
    require(j[worst]<=measured_jsd+1e-12,"Observed full divergence must be above bound")
    return dict(observed_jsd=measured_jsd,jsd_lower_bound=float(j[worst]),
        observed_accuracy_error=float(abs(empirical[label]-observed[label])),
        accuracy_error_lower_bound=float(abs(p[singleton]-close[singleton])),
        strongest_event=[int(x) for x in np.flatnonzero(states[worst])],
        strongest_event_human_mass=float(p[worst]),strongest_event_interval=[float(lo[worst]),float(hi[worst])],
        correct_human_mass=float(p[singleton]),correct_interval=[float(lo[singleton]),float(hi[singleton])])


def run(registration,digest,output):
    lock=read(registration)
    require(bind(registration)["sha256"]==digest and lock["schema"]==SCHEMA and lock["source"]==bind(__file__)
            and lock["adapter"]==bind(archive.__file__) and lock["held_outcomes_allowed"] is False,
            "Use the prospectively registered aggregate audit")
    checked(lock["prior"])
    d=archive.load()
    human=np.pad(d["full"]/20.,((0,0),(0,2)))
    native=d["native"]
    cells=[]
    for label in range(4):
        for noise in probe.LEVELS:
            use=(d["labels"]==label)&(d["noise"]==noise)
            require(use.sum()==28,"Original equal class/noise support required")
            cells.append(dict(label=label,noise=noise,**cell_bound(human[use],native[use],label)))
    keys=("observed_jsd","jsd_lower_bound","observed_accuracy_error","accuracy_error_lower_bound")
    summary={k:float(np.mean([row[k] for row in cells])) for k in keys}
    fold=read(checked(d["provenance"]["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    margins=dict(choice_jsd=fold["norms"]["choice_jsd"],accuracy_mae=fold["accuracy_margin"])
    outside=dict(choice_jsd=summary["jsd_lower_bound"]>margins["choice_jsd"],
                 accuracy_mae=summary["accuracy_error_lower_bound"]>margins["accuracy_mae"])
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_observed_support_aggregate_bound_complete",
        registration=bind(registration),images=560,actual_paths=5600,human_rows=11200,
        metrics=summary,margin_reference=margins,excludes_margin_even_with_oracle_reweighting=outside,
        cells=cells,held_outcomes_read=False,new_native_paths=0,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    lock=sub.add_parser("register")
    score=sub.add_parser("run")
    score.add_argument("--registration",type=Path,required=True)
    score.add_argument("--sha256",required=True)
    for cmd in (lock,score):
        cmd.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(register(args.output) if args.action=="register" else run(args.registration,args.sha256,args.output))
