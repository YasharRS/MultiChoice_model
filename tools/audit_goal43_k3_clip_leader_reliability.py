"""Qualify one frozen visual-margin cue for exact t11 early leader agreement."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal42_k3_conv2_increment as ownership
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = ownership.OUT.parent
OUT = WORK / "pooled_human_fit_20261112_v43"
SCHEMA = "goal43_K3_clip_margin_t11_leader_reliability_v1"
CLIP = WORK / "pooled_human_fit_20261112_v39" / "k3_frozen_clip_features_01" / "features_manifest.json"
CLIP_SHA = "7be6c21b5890ecfcbf5c763a52fc1f47ebe94d2ee998a26bf2ce2b2775b908c7"
CLIP_ARRAY_SHA = "e6ce2f84f0c48d10f914b720e318e296a9e0dce6b2ed67f15026c011aadc93e1"
PRIOR = WORK / "pooled_human_fit_20261111_v38" / "K3_early_strength_information_01.json"
PRIOR_SHA = "785451dbacbca9673339d7ac7ba782d3b35ff7874cdfc32f78552a93973aa1ce"
PIXELS_SHA = "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100"
RATES_SHA = "861af5bb32f89e0777af7691947ffdb490aa8b98c05936eb84418a418ac34740"
TARGET_SHA = "2a71df4c3937be593284647100c9b8822ca5fafad1fdcc22592f464c27f84799"
ALPHA = 1.
BOOTSTRAPS = 2000
SEED = 0
EPS = 1.e-12
N = 420
ELAPSED_TICKS = 2500
EASY = (.68,.74)
POLICY = dict(
    scope="Original K3 source_0 ownTRAIN, 420 original presented v32 images, 84 sources, 8400 aggregate choices. "
          "Original three inner source groups. All five masks of a source stay together.",
    clock="250ms elapsed after input onset (300ms simulation); exact 0.1ms partial-bin overlap.",
    target="Pooled human agreement with the fixed t11 early delivered-Hz leader. Average original "
           "human shares over tied leaders, with all-zero input contributing a uniform 1/3. "
           "No inferred neural choice, no change to the true t11 ties or omissions.",
    physical="Duration-weighted mean exact t11 additional sensory Hz, log1p(total Hz), and (top−runner-up)/total. "
             "Zero normalized gap at zero dose. Same original fixed contrast, gain and SNN.",
    candidate="Add one label-invariant CLIP cosine margin between top two source-centroid similarities. "
              "Each class centroid is formed from unit outcome-blind CLIP embeddings of the complementary "
              "training sources after subtracting that set's grand mean. For every fitting source remove "
              "all five of its images before mean/centroid computation. Assessment sources are absent from their "
              "complement; their labels and noise are not regression inputs.",
    fitting="Two matched standardized Ridge1 models with a free intercept, per complementary source fold. "
            "Estimate centering and population SD only on fitting rows, clip final agreement forecasts to [0,1].",
    controls="Also show exact uncalibrated early physical dose share of the leader and a complementary "
             "training intercept-only no-image agreement predictor. Neither physical dose nor CLIP score is a sensory probability.",
    primary="Paired squared fractional agreement error. Require positive pooled and each original inner-group "
            "gain over the t11-only Ridge, pooled advantage over dose and no-image, no worse easy-cell agreement "
            "at either fixed noise, paired 499 restricted shuffle tail <=.05 and positive paired source bootstrap lower bound.",
    uncertainty="Seed0, 499 existing whole-source five-noise permutations inside true class × source fold. "
                "Permute full human categorical share profiles, then project to fixed destination leaders; "
                "refit both ridge coefficient sets for every permutation, keeping the outcome-blind features fixed. "
                "2,000 source bootstrap draws inside true class × fold with frozen OOF residuals.",
    limits="Conditional ownTRAIN agreement diagnostic on the same cohort with a previously human-supervised head. "
           "A pass addresses potential difficulty/overcommitment only. There is no inferred gain in Dog choices, "
           "DT, RT, confidence or native circuit performance.",
)


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and path.parent.is_dir() and not path.exists(), "Use a fresh v43 work file")
    return path


def sources():
    return [bind(p) for p in (Path(__file__),Path(ownership.__file__),Path(ownership.probe.__file__))]


def inputs():
    original = ownership.inputs()
    clip = ownership.fixed(CLIP,CLIP_SHA)
    prior = ownership.fixed(PRIOR,PRIOR_SHA)
    visual = read(checked(clip))
    old = read(checked(prior))
    require(visual["status"] == "outcome_blind_features_verified" and visual["task"] == "3class"
            and visual["images"] == N and visual["human_outcomes_read"] is False
            and visual["data"]["sha256"] == CLIP_ARRAY_SHA and visual["pixel_manifest"]["sha256"] == PIXELS_SHA
            and original["frozen_t11_rates"]["sha256"] == RATES_SHA
            and original["sealed_ownTRAIN_counts"]["sha256"] == TARGET_SHA
            and old["status"] == "closed_conditional_information_gate_failed_no_fit" and not old["held_outcomes_read"],
            "Original CLIP, t11 ownTRAIN, or prior sensory-cue proof differs")
    return dict(original=original, clip=clip, clip_data=visual["data"], pixels=visual["pixel_manifest"],
                related_early_physical_screen=prior)


def register(output):
    return save_new(fresh(output),dict(
        schema=SCHEMA,status="locked_before_visual_features_or_targets",recorded_at=now(),
        policy=POLICY,sources=sources(),inputs=inputs(),target_arrays_opened=False,
        raw_human_rows_allowed=False,held_outcomes_allowed=False))


def normalize_rows(x):
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    require(np.all(norm > EPS), "Undefined centered visual norm")
    return x/norm


def centroid_margin(x,labels,training,assessment):
    center = x[training].mean(0)
    fit = normalize_rows(x[training]-center)
    reference = normalize_rows(np.stack([fit[labels[training]==c].mean(0) for c in range(3)]))
    query = normalize_rows(x[assessment]-center)
    values = np.sort(query @ reference.T,axis=1)
    return values[:,2]-values[:,1]


def visual_cue(x,labels,sources,inner):
    cue = np.empty((3,len(x)))
    for f in range(3):
        train = inner != f
        cue[f,~train] = centroid_margin(x,labels,train,~train)
        for source in np.unique(sources[train]):
            use = sources == source
            require(np.count_nonzero(use) == 5 and np.all(train[use]), "Source masks crossed calibration fold")
            cue[f,use] = centroid_margin(x,labels,train & ~use,use)
    return cue


def early_physical(rates,widths):
    ticks = np.rint(widths/.0001).astype(int)
    np.testing.assert_array_equal(ticks,np.diff(np.rint(np.linspace(50.,1050.,31)/.1).astype(int)))
    boundaries = np.r_[0,ticks.cumsum()]
    active = np.clip(ELAPSED_TICKS-boundaries[:-1],0,ticks)
    require(active.sum() == ELAPSED_TICKS, "Exact 250ms prefix duration differs")
    mean = np.einsum("ntk,t->nk",rates,active)/ELAPSED_TICKS
    total = mean.sum(1)
    ordered = np.sort(mean,axis=1)
    leader = mean == ordered[:,2,None]
    top = np.divide(ordered[:,2],total,out=np.full(len(mean),1./3),where=total>0)
    gap = np.divide(ordered[:,2]-ordered[:,1],total,out=np.zeros(len(mean)),where=total>0)
    return np.column_stack((np.log1p(total),gap)),leader,top,total==0,active


def prep(registration,sha256,output,features):
    cpu,wall = process_time(),perf_counter()
    output,features = fresh(output),fresh(features)
    require(features != output, "Use separate lock and design paths")
    reg_ref = ownership.fixed(registration,sha256)
    lock = read(checked(reg_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_visual_features_or_targets"
            and lock["policy"] == POLICY and lock["sources"] == sources() and lock["inputs"] == inputs(),
            "Exact prospective feature lock required")
    refs = lock["inputs"]
    with reserve(WORK/"cpu_fit_slots",timeout=1200),threadpool_limits(limits=1):
        samples,ids,_ = ownership.scope_metadata(refs["original"])
        labels,noise,_,inner,shuffles = ownership.group_rows(samples,ids)
        image_sources = np.array([samples[i]["source_id"] for i in ids])
        with np.load(checked(refs["clip_data"]),allow_pickle=False) as z:
            for key,value in (("indices",ids),("sources",image_sources),("labels",labels),("noise",noise)):
                np.testing.assert_array_equal(z[key],value)
            embedding = z["features"].astype(np.float64)
        require(embedding.shape == (N,512) and np.isfinite(embedding).all(),
                "Archived frozen visual feature geometry differs")
        np.testing.assert_allclose(np.linalg.norm(embedding,axis=1),1.,atol=2.e-6,rtol=0.)
        with np.load(checked(refs["original"]["frozen_t11_rates"]),allow_pickle=False) as z:
            for key,value in (("index",ids),("source_ids",image_sources),("labels",labels),("noise",noise)):
                np.testing.assert_array_equal(z[key],value)
            rates,widths = z["physical_additional_rates_Hz"],z["bin_lengths_seconds"]
        require(rates.shape == (N,30,3) and rates.dtype == np.float64
                and np.isfinite(rates).all() and (rates >= 0.).all(), "Original physical rate geometry differs")
        base,leader,dose,silent,active = early_physical(rates,widths)
        cue = visual_cue(embedding,labels,image_sources,inner)
        require(silent.sum() == 3 and np.all(leader.sum(1)[~silent] == 1)
                and np.isfinite(cue).all() and (cue >= 0.).all(),
                "Original fixed leader/dose or visual margin changed")
        with features.open("xb") as stream:
            np.savez_compressed(stream,ids=ids,sources=image_sources,labels=labels,noise=noise,
                               inner=inner,shuffles=shuffles,base=base,leader=leader,dose=dose,
                               silent=silent,cue=cue,active_ticks=active)
    return save_new(output,dict(
        schema=SCHEMA,status="features_and_groups_frozen_before_targets",recorded_at=now(),
        registration=reg_ref,design=bind(features),images=N,sources=84,per_inner_images=np.bincount(inner).tolist(),
        silent=int(silent.sum()),positive_ties=int(np.sum(leader.sum(1)[~silent]>1)),target_arrays_opened=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))


def project_agreement(share,leader,shuffle):
    # Whole response profiles move; the receiving image retains its own fixed leader.
    return (share[shuffle]*leader[None,:,:]).sum(2)/leader.sum(1)[None,:]


def predict(features,y,inner):
    out = np.empty_like(y)
    noimage = np.empty_like(y)
    proofs = []
    for f in range(3):
        train = inner != f
        x = features[f]
        offset,sd = x[train].mean(0),x[train].std(0)
        scale = np.where(sd > 0.,sd,1.)
        z = (x[train]-offset)/scale
        intercept = y[:,train].mean(1)
        lhs = z.T@z+ALPHA*np.eye(z.shape[1])
        rhs = z.T@(y[:,train]-intercept[:,None]).T
        beta = np.linalg.solve(lhs,rhs)
        np.testing.assert_allclose(lhs@beta,rhs,atol=1.e-10,rtol=1.e-12)
        out[:,~train] = np.clip((beta.T@((x[~train]-offset)/scale).T)+intercept[:,None],0.,1.)
        noimage[:,~train] = intercept[:,None]
        proofs.append(dict(fold=f,mean=offset.tolist(),scale=scale.tolist(),
                           observed_intercept=float(intercept[0]),observed_slopes=beta[:,0].tolist(),
                           maximum_residual=float(np.max(abs(lhs@beta-rhs)))))
    return out,noimage,proofs


def interval(pair,sources,labels,inner):
    rng = np.random.default_rng(SEED)
    n = 0
    draws = np.zeros(BOOTSTRAPS)
    for label in range(3):
        for fold in range(3):
            group = (labels == label)&(inner == fold)
            members = sorted(set(sources[group]))
            require(members, "Missing original bootstrap stratum")
            sample = np.array([pair[sources==s].mean() for s in members])
            draws += sample[rng.integers(len(sample),size=(BOOTSTRAPS,len(sample)))].sum(1)
            n += len(sample)
    require(n == 84, "Source resampling changed")
    return np.quantile(draws/n,[.025,.975]).tolist()


def score(registration,sha256,prepared,prepared_sha256,output):
    cpu,wall = process_time(),perf_counter()
    output = fresh(output)
    reg_ref,prep_ref = ownership.fixed(registration,sha256),ownership.fixed(prepared,prepared_sha256)
    lock,proof = read(checked(reg_ref)),read(checked(prep_ref))
    require(lock["status"] == "locked_before_visual_features_or_targets" and lock["schema"] == SCHEMA
            and lock["policy"] == POLICY and lock["sources"] == sources() and lock["inputs"] == inputs()
            and proof["status"] == "features_and_groups_frozen_before_targets"
            and proof["schema"] == SCHEMA and proof["registration"] == reg_ref
            and not proof["target_arrays_opened"], "Exact outcome-blind feature seal required")
    refs = lock["inputs"]["original"]
    samples,ordered,parts = ownership.scope_metadata(refs)
    with np.load(checked(proof["design"]),allow_pickle=False) as z:
        ids,sources_,labels,noise,inner,shuffle,base,leader,dose,silent,cue = (z[k] for k in
            ("ids","sources","labels","noise","inner","shuffles","base","leader","dose","silent","cue"))
    expected = ownership.group_rows(samples,ordered)
    for left,right in zip((ids,labels,noise,inner,shuffle,sources_),
                          (ordered,expected[0],expected[1],expected[3],expected[4],
                           [samples[i]["source_id"] for i in ids]),strict=True):
        np.testing.assert_array_equal(left,right)
    require(base.shape == (N,2) and cue.shape == (3,N) and leader.shape == (N,3)
            and dose.shape == silent.shape == (N,) and leader.dtype == silent.dtype == bool,
            "Frozen design layout differs")
    with reserve(WORK/"cpu_fit_slots",timeout=1200),threadpool_limits(limits=1):
        share = ownership.own_train_targets(refs["sealed_ownTRAIN_counts"],ids,inner,parts)
        y = project_agreement(share,leader,shuffle)
        np.testing.assert_allclose(y[:,silent],1./3,atol=1.e-12,rtol=0.)
        physical = np.broadcast_to(base,(3,N,2))
        extra = np.concatenate((physical,cue[:,:,None]),axis=2)
        p0,null,baseline = predict(physical,y,inner)
        p1,null_replay,candidate = predict(extra,y,inner)
        np.testing.assert_array_equal(null,null_replay)
        errors = {name:(value-y[0])**2 for name,value in
                  (("t11_only",p0[0]),("clip_margin",p1[0]),("direct_dose",dose),("no_image",null[0]))}
        paired = (p0-y)**2-(p1-y)**2
        gain = paired.mean(1)
        tail = float((1+(gain[1:]>=gain[0]).sum())/len(gain))
        bounds = interval(paired[0],sources_,labels,inner)
    def report(mask):
        return {k:float(v[mask].mean()) for k,v in errors.items()}
    pooled = report(np.ones(N,dtype=bool))
    folds = [dict(fold=f,sources=len(set(sources_[inner==f])),scores=report(inner==f)) for f in range(3)]
    easy = {str(level):report(noise==level) for level in EASY}
    gates = dict(pooled_better_than_all=pooled["clip_margin"]<min(v for k,v in pooled.items() if k!="clip_margin"),
                 all_groups_improve=all(f["scores"]["clip_margin"]<f["scores"]["t11_only"] for f in folds),
                 no_easy_regression=all(v["clip_margin"]<=v["t11_only"]+EPS for v in easy.values()),
                 paired_shuffle_tail_at_most_05=tail<=.05, paired_source_interval_positive=bounds[0]>0.)
    return save_new(output,dict(
        schema=SCHEMA,status="verified_grouped_K3_clip_leader_agreement",recorded_at=now(),registration=reg_ref,
        feature_seal=prep_ref,images=N,original_human_aggregates=8400,pooled=pooled,folds=folds,easy=easy,
        pooled_gain=float(gain[0]),paired_shuffle_tail=tail,paired_source_interval_95=bounds,
        source_fit_proofs=dict(t11_only=baseline,clip_margin=candidate),gates=gates,
        cue_qualifies_agreement_diagnostic=all(gates.values()),new_native_paths=0,
        candidate_modifies_t11_choices=False,raw_human_rows_opened=False,held_outcomes_opened=False,
        model_promoted=False,human_fit_accepted=False,process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="stage",required=True)
    stages.add_parser("register").add_argument("--output",required=True,type=Path)
    for name in ("prep","score"):
        cmd=stages.add_parser(name)
        cmd.add_argument("--registration",required=True,type=Path)
        cmd.add_argument("--sha256",required=True)
        cmd.add_argument("--output",required=True,type=Path)
        if name=="prep":
            cmd.add_argument("--features",required=True,type=Path)
        else:
            cmd.add_argument("--prepared",required=True,type=Path)
            cmd.add_argument("--prepared-sha256",required=True)
    args=vars(parser.parse_args())
    method=args.pop("stage")
    print({"register":register,"prep":prep,"score":score}[method](**args))
