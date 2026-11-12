"""Screen one target-free paired corruption direction around the protected K3 t11 head."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal42_k3_conv2_increment as original

import numpy as np
from scipy import sparse

from bridge.cumulative_kernel import CumulativeKernelEvidenceModel, anchored_features, frequencies, project_prefixes
from tools import fit_goal38_descriptive_connectors as t11
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = original.WORK/"pooled_human_fit_20261112_v44"
SCHEMA = "goal44_K3_paired_visual_noise_projection_v1"
LEVELS = (0., .68, .74, .92)
N_PER_CLASS, GROUPS, DIM = 50, 5, 256
TICKS = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)
SELECTION_SALT = "goal44-k3-nuisance-source-v1"
ETA, THRESHOLD, TOL = .5, .02, 1e-10
DESIGN = dict(
    hypothesis="A shared dominant within-source corruption direction in fixed RFF features may disturb physical t11 evidence, "
               "even when projected away from the clean visual class-centroid contrasts.",
    scope="150 deterministic class-balanced original visual TRAIN sources from the exact protected cache. Clean and 68/74/92% "
          "versions share source and archived cumulative noise ordering. Five source groups, all versions travel together.",
    direction="Compute duration-mean RFF for the first 250 modeled ms, then matched 92%-minus-clean rows. Remove the rank-two "
              "clean visual class-centroid contrast span estimated only on that split's fitting sources. Take the leading right "
              "singular vector v of the remaining uncentered difference rows, with a unique leading eigenvalue required.",
    operator="Apply one fixed causal rank-one head correction W'=W−0.5 v(vᵀW) independently in every bin. "
             "The basis, rectification, scalar gain, q95 and mean-preserving physical contrast are unchanged. "
             "The transformation receives no label, noise, image identity or future features.",
    visual_gate="At 92% gain at least .02 in balanced accuracy pooled, positive Dog recall gain pooled, no 92% balanced "
                "accuracy regression in any complementary visual source group, and nonworse per-class recall at clean/68/74 "
                "in the pooled assessment. No newly zero visual schedules across any noise.",
    sensory_gate="With direction fitted to all 150 visual TRAIN sources, reuse only the exact 420 source_0 image schedules. "
                 "Require strictly more Cow92 Dog dose ranks at 250ms and at input-off than the archived t11 at those clocks, "
                 "no changes to reference correct easy ranks at either clock, no new ties or zeros and a valid Hz range. "
                 "Image labels and noise are evaluation strata only.",
    limits="The unchanged visual checkpoint, RFF basis and t11 head were previously developed. This is conditional diagnostics "
           "for one correction, with no claim of new population validation or choice probabilities. A pass is prerequisite to "
           "a separate registered ownTRAIN behavioral test. There is no GPU, Wang run, human outcome or promotion here.",
)


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and path.suffix == ".json" and not path.exists(), "Use a new Goal44 result")
    return path


def inputs():
    bindings = t11.input_bindings("3class")
    fixed = bindings["frozen"]
    prior = original.inputs()
    basis = checked(fixed["fixed_visual_mapping"])
    result = dict(cache=fixed["spike_cache_proof"],visual_samples=bindings["clean_visual_samples"],
                  mapping=fixed["fixed_visual_mapping"],mapping_metadata=bind(basis.with_suffix(".json")),
                  presented_phi=fixed["phi"],clean_visual_phi=fixed["clean_phi"],head=bindings["starting_head"],
                  protocol=prior["protocol"],worker=prior["worker_plan"],rates=prior["frozen_t11_rates"])
    require(result["cache"]["sha256"] == original.CACHE_SHA256
            and result["mapping"]["sha256"] == "5ffa78db6547a7ff901ca5dfc5dcf4091ecf6da2a2b2f945a61b69ef8ea50d67"
            and result["head"]["sha256"] == t11.K3_HEAD
            and bindings["physical"] == dict(gain=16.,contrast=.25,q95=1.0730018794008156,input_window_ms=[50.,1050.]),
            "Require exact protected K3 case and operating point")
    return result


def plan():
    return dict(schema=SCHEMA,status="locked_before_feature_projection_or_any_targets",design=DESIGN,inputs=inputs(),
        source_files=[bind(__file__),bind(project_prefixes.__code__.co_filename),bind(t11.__file__),*original.sources()],
        seed_salt=SELECTION_SALT,visual_sources=3*N_PER_CLASS,source_groups=GROUPS,noise_levels=list(LEVELS),
        eta=ETA,required_visual_92_balanced_accuracy_gain=THRESHOLD,
        ownTRAIN_images=420,human_outcomes_opened=False,held_outcomes_opened=False,new_native_paths=0)


def register(path):
    return save_new(fresh(path),dict(**plan(),recorded_at=now()))


def visual_scope(samples_ref):
    rows = read(checked(samples_ref))
    require(len(rows) == 6732 and all(row["row_index"] == i and row["split"] == "train_augmented"
                                      for i,row in enumerate(rows)),"Original visual TRAIN row ordering changed")
    by_source = defaultdict(dict)
    for row in rows:
        by_source[row["source_id"]][row["noise_level"]] = row
    levels = {0.,.68,.74,.8,.86,.92}
    require(len(by_source) == 1122 and all(set(group) == levels and len({row["label"] for row in group.values()}) == 1
                                          for group in by_source.values()),"Visual corruption pairs differ")
    selected = []
    for c in range(3):
        candidates = [source for source in by_source if by_source[source][0.]["label"] == c]
        require(len(candidates) == 374,"Original balanced visual TRAIN count differs")
        ordered = sorted(candidates,key=lambda source:(sha256(f"{SELECTION_SALT}|{source}".encode()).hexdigest(),source))
        selected.extend((c,source,i % GROUPS) for i,source in enumerate(ordered[:N_PER_CLASS]))
    require(Counter((c,g) for c,_,g in selected) == Counter({(c,g):10 for c in range(3) for g in range(GROUPS)}),
            "Group separation or class balance differs")
    clean = {row["source_id"]:i for i,row in enumerate(row for row in rows if row["noise_level"] == 0.)}
    wanted = {}
    for i,(c,source,g) in enumerate(selected):
        baseline = by_source[source][0.]
        base = baseline["input"]
        for j,level in enumerate(LEVELS):
            row = by_source[source][level]
            data = row["input"]
            require(data["kind"] == "generated_visual_TRAIN"
                    and data["spec"] == dict(level=level,mode="cumulative",seed=42,gray=127,jpeg_quality=95)
                    and data["mask_sha256"] == base["mask_sha256"] and data["derived_seed"] == base["derived_seed"]
                    and data["selected_pixels"] == int(np.floor(data["visible_pixels"]*level)),
                    "Paired mask or generated corruption identity differs")
            wanted[row["row_index"]] = (i,j,row)
    return selected,wanted,np.array([clean[s] for _,s,_ in selected],dtype=np.int32)


def projected_visual(refs,selected,wanted,clean_ids):
    proof = read(checked(refs["cache"]))
    require(proof["status"] == "verified" and proof["cases"]["trained"]["checkpoint_sha256"] == original.CHECKPOINT
            and not proof["human_data_used"] and proof["splits"]["train_augmented"]["samples_sha256"] == refs["visual_samples"]["sha256"],
            "Protected visual case or source manifest differs")
    model = CumulativeKernelEvidenceModel.load(checked(refs["mapping"]))
    require(model.representation == "regional_sum" and model.weights.shape == (DIM,3)
            and model.positive_scale95 == .8100139739149754 and tuple(model.classes) == ("cow","dog","horse"),
            "Exact causal t11 visual RFF model required")
    clean = np.load(checked(refs["clean_visual_phi"]),mmap_mode="r",allow_pickle=False)
    require(clean.shape == (1122,30,DIM) and clean.dtype == np.float64,"Unexpected clean visual archive")
    out = np.empty((len(selected),len(LEVELS),30,DIM),dtype=np.float64)
    omega = frequencies(len(model.inverse_rms),DIM//2,model.seed)
    seen,chunks = set(),[]
    fields = ("source_id","label","noise_level","canonical_index","input")
    for chunk in proof["chunks"]:
        row_ref = dict(path=chunk["rows_path"],sha256=chunk["rows_sha256"])
        rows = read(checked(row_ref))
        candidates = [(j,row["row_index"]) for j,row in enumerate(rows)
                      if row["split"] == "train_augmented" and row["row_index"] in wanted]
        if not candidates:
            continue
        array = dict(path=chunk["array_path"],sha256=chunk["sha256"])
        offsets = []
        for j,index in candidates:
            _,_,expected = wanted[index]
            require(index not in seen and all(rows[j][field] == expected[field] for field in fields),
                    "Protected visual matched-source rows differ")
            offsets.append(j)
            seen.add(index)
        with np.load(checked(array),allow_pickle=False) as cache:
            source = cache["trained__regional_sum"]
            require(source.shape == (len(rows),30,400,3,3) and source.dtype == np.uint8,
                    "Original regional first-event geometry differs")
            events = sparse.csr_matrix(source[offsets].reshape(-1,3600),dtype=np.float64)
        phi = anchored_features(project_prefixes(events,np.arange(len(offsets)),model.inverse_rms,omega,range(1,31)),
                                model.gamma)
        for k,(_,index) in enumerate(candidates):
            i,j,_ = wanted[index]
            out[i,j] = phi[k]
        chunks.append(dict(rows=row_ref,arrays=array,selected_rows=len(offsets)))
    require(seen == set(wanted) and np.isfinite(out).all(),"Protected visual matched-source coverage incomplete")
    clean_ref = clean[clean_ids]
    np.testing.assert_allclose(out[:,0],clean_ref,rtol=TOL,atol=TOL)
    return out,chunks,float(np.max(np.abs(out[:,0]-clean_ref)))


def width(ms):
    return np.clip(500+10*ms-TICKS[:-1],0,np.diff(TICKS))


def time_mean(values,ms):
    weights = width(ms)
    return np.einsum("...tk,t->...k",values,weights)/weights.sum()


def learn_direction(clean,high,label):
    mu = np.stack([clean[label == c].mean(axis=0) for c in range(3)])
    centered = mu-mu.mean(axis=0)
    _,sv,q = np.linalg.svd(centered,full_matrices=False)
    require(sv[1] > 1e-10 and sv[2] < 1e-10,"Clean visual class-centroid span is not rank two")
    q = q[:2]
    pairs = high-clean
    residual = pairs - (pairs@q.T)@q
    _,s,v = np.linalg.svd(residual,full_matrices=False)
    require(s[0] > 0. and s[0]-s[1] > 1e-10,"No distinct leading nuisance direction")
    direction = v[0]
    # Independently replay the leading eigenvector equation via the 256-square Gram matrix.
    gram = residual.T@residual
    eig = np.linalg.eigvalsh(gram)
    error = float(np.linalg.norm(gram@direction-eig[-1]*direction)/max(eig[-1],1e-12))
    protection = float(np.max(np.abs(centered@direction)))
    require(np.isclose(np.linalg.norm(direction),1.,rtol=0.,atol=1e-12) and error < 1e-10 and protection < 1e-10
            and abs(eig[-1]-s[0]**2)/eig[-1] < 1e-10,"Nuisance eigenvector or class-centroid protection differs")
    return direction,dict(top_eigenvalue=float(eig[-1]),runner_eigenvalue=float(eig[-2]),
                          relative_eigen_residual=error,centroid_direction_max_abs=protection)


def corrected_head(head,v):
    corrected = head-ETA*np.outer(v,v@head)
    independently = (np.eye(len(v))-ETA*np.outer(v,v))@head
    np.testing.assert_allclose(corrected,independently,rtol=0.,atol=1e-12)
    return corrected


def rates(features,head):
    positive = np.maximum(features@head,0.)
    value = t11.protected_contrast(positive,.25)*(40.*16./1.0730018794008156)
    require(np.isfinite(value).all() and (value>=0.).all() and value.max() <= 10000.,"Physical domain exceeded")
    return value


def rank(rates_,ms):
    dose = time_mean(rates_,ms)
    top = np.partition(dose,-2,axis=-1)[...,-2:]
    return np.where(top[...,1] == 0., -1,
                    np.where(top[...,1]-top[...,0] <= TOL, -2, dose.argmax(axis=-1)))


def recall(values,label):
    return [float(np.mean(values[label==c] == c)) for c in range(3)]


def visual_screen(visual,labels,groups,head):
    baseline = rank(rates(visual,head),1000)
    candidate = np.empty_like(baseline)
    zeros_before = np.all(rates(visual,head) == 0.,axis=(-2,-1))
    new_zeros = 0
    early = time_mean(visual,250)
    per_group = []
    for g in range(GROUPS):
        train,val = groups != g,groups == g
        v,proof = learn_direction(early[train,0],early[train,-1],labels[train])
        corrected = corrected_head(head,v)
        altered = rates(visual[val],corrected)
        candidate[val] = rank(altered,1000)
        new_zeros += int((np.all(altered==0.,axis=(-2,-1)) & ~zeros_before[val]).sum())
        recall_a,recall_b = (recall(x[val,-1],labels[val]) for x in (baseline,candidate))
        per_group.append(dict(group=g,sources=int(val.sum()),fit_sources=int(train.sum()),proof=proof,
                              baseline_92_recall=recall_a,corrected_92_recall=recall_b,
                              gain_92_BA=float(np.mean(recall_b)-np.mean(recall_a))))
    summary = {}
    for i,level in enumerate(LEVELS):
        orig,new = (recall(values[:,i],labels) for values in (baseline,candidate))
        summary[str(level)] = dict(baseline_recall=orig,corrected_recall=new,gain_BA=float(np.mean(new)-np.mean(orig)),
                                   baseline_balanced_accuracy=float(np.mean(orig)),corrected_balanced_accuracy=float(np.mean(new)))
    top = summary["0.92"]
    pass_ = (top["gain_BA"] >= THRESHOLD-TOL and top["corrected_recall"][1] > top["baseline_recall"][1]
             and all(r["gain_92_BA"] >= -TOL for r in per_group)
             and all(all(b >= a-TOL for a,b in zip(summary[str(level)]["baseline_recall"],
                                                  summary[str(level)]["corrected_recall"],strict=True))
                     for level in LEVELS[:-1]) and new_zeros == 0)
    return dict(pooled=summary,folds=per_group,new_zero_schedules=new_zeros,eligible=pass_)


def presented_inputs(refs):
    protocol = read(checked(refs["protocol"]))
    fold = protocol["tasks"]["3class"]["folds"]["source"][0]
    worker = read(checked(refs["worker"]))
    samples = worker["features"]["samples"]
    allowed = set(fold["train_ids"])
    ids = np.array([i for i,row in enumerate(samples) if row["source_id"] in allowed])
    selected = [samples[i] for i in ids]
    labels,noise = (np.array([row[field] for row in selected]) for field in ("label","noise_level"))
    require(len(ids)==420 and len(allowed)==84 and not allowed & set(fold["validation_ids"])
            and fold["train_signature"] == original.archive.protected.SIGNATURE
            and Counter(zip(labels,noise)) == Counter({(c,n):28 for c in range(3) for n in original.probe.LEVELS}),
            "Original source_0 image ownership differs")
    with np.load(checked(refs["rates"]),allow_pickle=False) as archive:
        for key,values in (("index",ids),("labels",labels),("noise",noise),
                           ("source_ids",[row["source_id"] for row in selected])):
            np.testing.assert_array_equal(archive[key],values)
        physical = archive["physical_additional_rates_Hz"]
    phi = np.load(checked(refs["presented_phi"]),mmap_mode="r",allow_pickle=False)
    require(phi.shape == (540,30,DIM) and phi.dtype == np.float64,"Protected presented feature bank differs")
    return ids,labels,noise,phi[ids],physical


def sensory_screen(features,old,head,new,labels,noise):
    old_replay = rates(features,head)
    np.testing.assert_allclose(old_replay,old,rtol=TOL,atol=TOL)
    actual = rates(features,new)
    blank = np.zeros((1,30,DIM))
    np.testing.assert_array_equal(rates(blank,new),np.zeros((1,30,3)))
    altered = features[:2].copy()
    altered[:,8:] += 1.
    np.testing.assert_array_equal(rates(altered,new)[:,:8],actual[:2,:8])
    np.testing.assert_array_equal(rates(features[::-1],new)[::-1],actual)
    focal = (labels==0)&(noise==.92)
    easy = noise <= .74
    results = {}
    for ms in (250,1000):
        before,after = rank(old,ms),rank(actual,ms)
        np.testing.assert_array_equal(before,rank(old_replay,ms))
        protected = easy & (before==labels)
        count_a,count_b = (int(((arm==1)&focal).sum()) for arm in (before,after))
        changed = int((protected & (after!=before)).sum())
        rejects = int(((before>=0)&(after<0)).sum())
        results[str(ms)] = dict(baseline_Cow92_Dog=count_a,corrected_Cow92_Dog=count_b,
            focal_images=int(focal.sum()),easy_protected=int(protected.sum()),easy_rank_changed=changed,
            new_ties_or_zeros=rejects,eligible=count_b>count_a and changed==rejects==0)
    return dict(clock_results=results,original_rate_replay_max_abs=float(np.max(np.abs(old-old_replay))),
                peak_corrected_Hz=float(actual.max()),zero_causality_and_order_verified=True,
                eligible=all(v["eligible"] for v in results.values()))


def run(registration,digest,output):
    cpu,wall = process_time(),perf_counter()
    output = fresh(output)
    lock_ref = original.fixed(registration,digest)
    lock = read(checked(lock_ref))
    require({k:v for k,v in lock.items() if k!="recorded_at"} == plan(),"Exact prospective K3 nuisance specification differs")
    refs = lock["inputs"]
    stage = "visual_scope"
    try:
        with original.reserve(original.WORK/"cpu_fit_slots",timeout=60),original.threadpool_limits(limits=1):
            selected,wanted,clean_ids = visual_scope(refs["visual_samples"])
            stage = "paired_features"
            visual,chunks,clean_error = projected_visual(refs,selected,wanted,clean_ids)
            label = np.array([c for c,_,_ in selected])
            groups = np.array([g for _,_,g in selected])
            head = np.load(checked(refs["head"]),allow_pickle=False)
            require(head.shape == (DIM,3) and head.dtype == np.float64 and np.isfinite(head).all(),"Unexpected t11 head")
            stage = "visual_screen"
            visual_result = visual_screen(visual,label,groups,head)
            early = time_mean(visual,250)
            v,proof = learn_direction(early[:,0],early[:,-1],label)
            altered_head = corrected_head(head,v)
            stage = "physical_scope"
            ids,labels,noise,features,physical = presented_inputs(refs)
            stage = "physical_screen"
            sensory = sensory_screen(features,physical,head,altered_head,labels,noise)
        return save_new(output,dict(schema=SCHEMA,status="verified_target_free_nuisance_projection",
            registration=lock_ref,visual_result=visual_result,sensory_result=sensory,
            qualifies_separate_ownTRAIN_behavior_screen=bool(visual_result["eligible"] and sensory["eligible"]),
            direction=v.tolist(),direction_proof=proof,head_sha256=original.seal_array(altered_head),
            direction_sha256=original.seal_array(v),visual_feature_sha256=original.seal_array(visual),
            source_0_ID_sha256=original.seal_array(ids),visual_sources=[dict(label=c,source=s,group=g) for c,s,g in selected],
            archive_chunks=chunks,clean_phi_replay_max_abs=clean_error,human_outcomes_opened=False,
            held_outcomes_opened=False,new_native_paths=0,model_promoted=False,
            process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))
    except Exception as error:
        save_new(output,dict(schema=SCHEMA,status="technical_stop_preserved",registration=lock_ref,stage=stage,
            error_type=type(error).__name__,error=str(error),human_outcomes_opened=False,held_outcomes_opened=False,
            new_native_paths=0,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    register_parser,run_parser = sub.add_parser("register"),sub.add_parser("run")
    for action in (register_parser,run_parser):
        action.add_argument("--output",type=Path,required=True)
    run_parser.add_argument("--registration",type=Path,required=True)
    run_parser.add_argument("--digest",required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(register(args["output"]))
    else:
        print(run(**args))
