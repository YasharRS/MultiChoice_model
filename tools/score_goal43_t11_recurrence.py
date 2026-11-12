"""Score one verified paired t11 mechanism bank on the original ownTRAIN choices."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal42_k3_conv2_increment as own
from tools import score_goal42_k3_input_off_choice as reference
from tools import score_goal38_descriptive_native as metrics
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = own.WORK/"pooled_human_fit_20261112_v43"
PROPOSAL = OUT/"t11_accumulated_system_attribution_proposal_01.json"
PROPOSAL_SHA = "98a873740babc922724ef3e90159a03f110dae8ca0a5e13d1f81022306b898af"
SCHEMA = "goal43_t11_mechanism_ownTRAIN_choice_v1"
BANK_SCHEMA = "goal43_t11_recurrence_verified_bank_v1"
ARMS = ("original_t11", "direct_sensory_dose", "fixed_ON", "fixed_OFF", "accumulated_ON", "accumulated_OFF")
POLICY = dict(
    endpoint="Exact 420 source_0 ownTRAIN stimuli at original R0 slots and 8,400 human choices. "
             "Preserve the original 15 balanced true-class/noise cells. No trial-level human rows.",
    mechanistic="Fixed ON versus OFF unique pooled spike-count winner from physical 50–1050ms inclusive. "
                "Tie and silence remain separate outcomes. Same inputs and original seed/slot.",
    separate_system="Identical accumulation algorithm for ON and OFF with 250ms exposure, 50ms dwell, "
                    "5ms step and cutoff at 1000ms. Only the prospectively frozen arm-specific blank boundary differs. "
                    "The 20Hz OFF nominal failure remains in force.",
    comparisons="Unmodified protected t11 native choices, fixed dose, matched ON and the original TRAIN no-image map. "
                "Report pooled and class/noise distribution, accuracy, bias, tie and timeout. "
                "Focal contrast is Cow92 Dog; report image-wise Brier separately from aggregate metrics.",
    uncertainty="Paired 2,000 bootstrap draws by source within true class, seed 0, keep the five noise versions and "
                "all observed arms together. Conditions on the archived physical seed, no neural-repeat interval.",
    scope="An R0 ownTRAIN mechanism comparison cannot accept a behavioral fit or promote an OFF identity. "
          "No held targets, DT, RT or confidence fitting, and no new selection from these comparisons.",
)


def fresh(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and path.suffix == ".json" and not path.exists(), "Use a fresh Goal43 report")
    return path


def plan():
    proposal = own.fixed(PROPOSAL,PROPOSAL_SHA)
    require(read(checked(proposal))["comparison"]["paths_target"] == 420, "Expected the registered mechanism comparison")
    refs = own.inputs()
    return dict(schema=SCHEMA, status="locked_before_native_and_target_scoring", policy=POLICY,
                proposal=proposal, original=dict(protocol=refs["protocol"],scope=refs["t11_scope"],
                    worker=refs["worker_plan"], targets=refs["sealed_ownTRAIN_counts"]),
                prior_comparators=reference.refs(),
                sources=[bind(p) for p in (__file__, own.__file__, reference.__file__, metrics.__file__)],
                held_outcomes_allowed=False, raw_human_rows_allowed=False)


def hist(rows, cells):
    z = np.zeros((15,5),dtype=np.int64)
    np.add.at(z,(cells,rows),1)
    return z


def comparisons(target, choices, cells, null, labels, noise, y):
    matrices = {arm:hist(choice,cells)/28. for arm,choice in choices.items()}
    matrices["no_image"] = null
    result = {arm:metrics.choice_only(target,z) for arm,z in matrices.items()}
    focus = (labels == 0) & (noise == .92)
    for arm,choice in choices.items():
        result[arm]["focal_cow92_dog"] = dict(
            wins=int((choice[focus] == 1).sum()), images=int(focus.sum()),
            model_share=float(np.mean(choice[focus] == 1)), human_share=float(y[focus,1].mean()),
            image_brier=float(np.mean(((choice[focus] == 1)-y[focus,1])**2)))
    return matrices,result


def intervals(y, choices, labels, noise, cells, sources, groups):
    rng = np.random.default_rng(0)
    grouped = [np.stack([np.flatnonzero(sources == item) for item in np.unique(sources[labels == k])])
               for k in range(3)]
    require(all(g.shape == (28,5) and np.all(labels[g] == i)
                and all(len(set(noise[row])) == 5 for row in g) for i,g in enumerate(grouped)),
            "Source bootstrap must preserve full five-noise profiles")
    arms = ("fixed","accumulated")
    fields = ("choice_jsd","accuracy_mae","max_response_bias","tie_fraction","timeout_fraction","cow92_dog_share")
    samples = {arm:[] for arm in arms}
    for _ in range(2000):
        select = np.concatenate([g[rng.integers(0,len(g),len(g))].ravel() for g in grouped])
        cell = cells[select]
        h = np.zeros((15,5))
        np.add.at(h,cell,y[select])
        t = SimpleNamespace(matrix=h/28.,groups=groups,k=3)
        focal = (labels[select] == 0) & (noise[select] == .92)
        for arm in arms:
            on, off = (choices[f"{arm}_{kind}"][select] for kind in ("ON","OFF"))
            before, after = (metrics.choice_only(t,hist(z,cell)/28.) for z in (on,off))
            samples[arm].append([after[k]-before[k] for k in fields[:-1]]
                                + [float(np.mean(off[focal] == 1)-np.mean(on[focal] == 1))])
    return {arm:dict(zip(fields,np.quantile(s,[.025,.975],axis=0).T.tolist(),strict=True)) for arm,s in samples.items()}


def run(lock_path, digest, bank_path, bank_digest, output):
    cpu, wall = process_time(), perf_counter()
    output = fresh(output)
    proof_path = fresh(output.with_name(output.stem+"_pretarget.json"))
    reg = own.fixed(lock_path,digest)
    lock = read(checked(reg))
    require({k:v for k,v in lock.items() if k != "recorded_at"} == plan(), "Original scoring lock differs")
    bank_ref = own.fixed(bank_path,bank_digest)
    bank = read(checked(bank_ref))
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified_exact_paired_t11_bank"
            and bank["proposal"] == lock["proposal"] and bank["scoring_registration"] == reg
            and bank["paths"] == 420 and bank["native_nominal_gates_passed"]
            and not bank["held_outcomes_opened"] and not bank["human_targets_opened"],
            "Verified exact paired native bank is required")
    refs = own.inputs()
    with reserve(OUT.parent/"cpu_fit_slots",timeout=30), threadpool_limits(limits=1):
        samples, ids, splits = own.scope_metadata(refs)
        labels, noise, _, inner, _ = own.group_rows(samples,ids)
        sources = np.array([samples[i]["source_id"] for i in ids])
        paired = {r["index"]:r for r in bank["rows"]}
        require(len(bank["rows"]) == len(paired) == len(ids) and set(paired) == set(ids),
                "Paired ownTRAIN stimuli differ")
        rr = lock["prior_comparators"]
        simple = read(checked(rr["dose"]))
        archived = {r["index"]:r for r in simple["paths"]}
        require(set(archived) == set(paired), "Fixed dose original comparator indices differ")
        choices = {arm:[] for arm in ARMS}
        for index,label,level,source_id in zip(ids,labels,noise,sources,strict=True):
            row, dose = paired[index], archived[index]
            require((row["label"],row["noise"],row["source_id"]) == (label,level,source_id)
                    and (dose["label"],dose["noise"]) == (label,level), "Aligned stimuli differ")
            choices["original_t11"].append(dose["native_choice"])
            choices["direct_sensory_dose"].append(dose[reference.CLOCK]["choice"])
            for arm in ARMS[2:]:
                choices[arm].append(row[arm])
        choices = {arm:np.asarray(z,dtype=np.int64) for arm,z in choices.items()}
        require(all(z.shape == (420,) and np.isin(z,np.arange(5)).all() for z in choices.values()),
                "Every candidate choice must preserve explicit tied/silent values")
        groups = sorted(set(zip(noise.tolist(),labels.tolist(),strict=True)))
        position = {row:i for i,row in enumerate(groups)}
        cells = np.array([position[float(n),int(l)] for n,l in zip(noise,labels,strict=True)])
        require(Counter(cells) == Counter(dict.fromkeys(range(15),28)), "Original class/noise balance differs")
        pretarget = save_new(proof_path,dict(registration=reg, verified_bank=bank_ref,
                    choices={arm:own.seal_array(z) for arm,z in choices.items()},
                    ordered_ids=own.seal_array(ids), behavioral_targets_opened=False))
        y = own.own_train_targets(refs["sealed_ownTRAIN_counts"],ids,inner,splits)
        y = np.pad(y,((0,0),(0,2)))
        h = np.zeros((15,5))
        np.add.at(h,cells,y)
        target = SimpleNamespace(matrix=h/28.,groups=groups,k=3)
        null = read(checked(rr["noimage"]))["tasks"]["3class"]["contexts"]["source_0"]
        noise_map = {r["noise"]:r["response"] for r in null["noise_map"]}
        null_matrix = np.array([noise_map[n] for n,_ in groups])
        expected = np.array([target.matrix[[i for i,g in enumerate(groups) if g[0] == n]].mean(0)
                             for n,_ in groups])
        np.testing.assert_allclose(null_matrix,expected,rtol=0.,atol=1e-12)
        matrices, scores = comparisons(target,choices,cells,null_matrix,labels,noise,y)
        previous = read(checked(rr["targets"]))
        old = read(checked(previous["exact_t11_objective"]))["choice_metrics"]["candidate"]
        for name,value in old.items():
            np.testing.assert_allclose(scores["original_t11"][name],value,rtol=0.,atol=1e-12)
        uncertainty = intervals(y,choices,labels,noise,cells,sources,groups)
    margins = previous["locked_original_margins"]
    return save_new(output,dict(schema=SCHEMA,status="verified_ownTRAIN_mechanism_choice_comparison",
        registration=reg, pretarget=pretarget, verified_bank=bank_ref, observations=8400, stimuli=420,
        scores=scores, paired_OFF_minus_ON_source_intervals_95=uncertainty,
        matrices={arm:z.tolist() for arm,z in matrices.items()}, human=target.matrix.tolist(),
        cells=[dict(noise=n,label=l) for n,l in groups],
        original_margins=dict(choice_jsd=margins["choice_jsd"],accuracy_mae=margins["accuracy"]),
        raw_subject_rows_opened=False, held_outcomes_opened=False, fits=0, human_fit_accepted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("register","run"):
        command=sub.add_parser(action)
        command.add_argument("--output",type=Path,required=True)
        if action=="run":
            for flag in ("lock-path","bank-path"):
                command.add_argument("--"+flag,type=Path,required=True)
            command.add_argument("--digest",required=True)
            command.add_argument("--bank-digest",required=True)
    args=vars(parser.parse_args())
    if args.pop("action")=="register":
        print(save_new(fresh(args["output"]),dict(**plan(),recorded_at=now())))
    else:
        print(run(**args))
