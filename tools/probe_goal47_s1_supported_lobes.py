"""Screen support-normalized S1 contrast on the exact original TRAIN images."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time

from tools import prepare_goal47_regional_rates as pre
from tools import probe_goal47_early_regional_order as order
from tools import probe_goal47_paired_noise_rivals as paired
from tools.probe_goal47_visible_pixel_pairs import OLD, PIXEL_DIGESTS

import numpy as np
from PIL import Image
from scipy.linalg import solve
from scipy.ndimage import correlate
from threadpoolctl import threadpool_limits

from tools.audit_goal43_s1_amplitude import summarize
from tools.audit_latency_encoder_information import sources as encoder_sources
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.score_goal46_conv3_spatial import averages, kernel, simplex


SCHEMA = "goal47_s1_supported_lobe_contrast_v1"
FLOOR, PATCH_SUPPORT, THRESHOLD = 12., 0.15, 50.
SMALL = 1e-12
CANDIDATE = "support_normalized_S1"
SUPPORT_ROOT = pre.WORK / "kaggle_parallel_vision/goal47-local-support-s1-20261113t121758z"
PAST = {
    "pixel_geometry": (paired.OUT/"visible_pixel_pairs_01/independent_review.json",
                       "a470eae9526f18f1475b6a954a17ab610ce07c124f9ab5c03b17b08c6b5bd06c"),
    "hard_support": (SUPPORT_ROOT/"k4_support_s1_TRAIN_review_01.json",
                     "8c23b68e4634d6db6bc61b018dd1d01902b2f78645f565f85c225b44e1f3cf8c"),
}


def registration():
    previous = {k: dict(path=str(p), sha256=digest) for k,(p,digest) in PAST.items()}
    reviews = {k:pre.read(pre.checked(v)) for k,v in previous.items()}
    pre.require(reviews["pixel_geometry"]["status"] == "verified_no_native_candidate"
                and not reviews["hard_support"]["native_pilot_eligible"], "Require the two preceding negative checks")
    pixels = {task: dict(path=str(OLD/f"k{task[0]}_presented_images_01/manifest.json"),sha256=sha)
              for task,sha in PIXEL_DIGESTS.items()}
    for ref in pixels.values():
        pre.checked(ref)
    return dict(
        schema=SCHEMA, status="registered_before_discovery_outcome_replay", source=pre.bind(__file__),
        panel=paired.PANEL, discovery={k:pre.bind(v) for k,v in paired.DISCOVERY_PATHS.items()},
        previous=previous, exact_JPEGs=pixels, original_encoder=encoder_sources(),
        tested_change="Split each original signed DoG kernel into positive and negative lobes. "
                      "Exclude samples within 12 luminance units of 127; compute each lobe weighted mean on "
                      "the remaining original JPEG pixels. Use zero where either lobe retains less than 15% "
                      "of its weight. Rescale the mean difference by the original positive lobe mass and keep "
                      "the original threshold 50, local normalization radius 8 and 30-bin rank encoding. Fully visible patches use the matched original unnormalized convolution to preserve it exactly. "
                      "The visibility mask is a heuristic from the single input, not a recorded corruption mask.",
        control="A matched DoG arm turns the same low-contrast pixels gray but does not normalize by the "
                "remaining lobe mass. Also compare exact original S1, a noise-only model and class/noise.",
        feature="First completed five ordinal bins, count and normalized response magnitude over the same "
                "nine spatial regions and two polarities. This is a diagnostic measured before Conv1. "
                "No claim of SNN parity or changed input to Wang.",
        scoring="One fixed Ridge1 residual over complementary class/noise, one within each original discovery "
                "source split, with identical feature width and scaling for original, masked and normalized arms. "
                "Count and amplitude features multiplied by the same fit protocol for each arm.",
        criterion="Conditional wrong-option Brier improves over all four controls in pooled and all groups "
                  "and each original .92 focal direction. Preserve .68 and .74 accuracy Brier relative to "
                  "both original and masked S1, and require a positive gain with source-shuffle p <= .025 per task.",
        provenance=[pre.bind(prep) for prep in (paired.__file__,order.__file__)],
        held_outcomes_allowed=False, locked_screen_or_confirmation_allowed=False,
    )


def split_lobes(kernels):
    pos = np.maximum(kernels,0.)
    neg = np.maximum(-kernels,0.)
    pp, pn = [k.sum(axis=(1,2)) for k in (pos,neg)]
    np.testing.assert_allclose(pp,pn,rtol=0.,atol=2e-6)
    pre.require(np.all(pp>0.) and np.all(pn>0.), "Expected balanced DoG lobes")
    return pos, neg, pp, pn


def responses(gray, weights, mode):
    pos, neg, pp, pn = weights
    target = np.pad(gray.astype(np.float64),6,constant_values=127.)
    valid = np.abs(target-127.) >= FLOOR
    support = valid.astype(np.float64)
    raw = (target-127.)*support
    result = []
    for kp, kn, sp, sn in zip(pos,neg,pp,pn,strict=True):
        a = correlate(raw,kp,mode="constant")[3:-3,3:-3]
        b = correlate(raw,kn,mode="constant")[3:-3,3:-3]
        if mode == "masked":
            result.append(a-b)
            continue
        w = correlate(support,kp,mode="constant")[3:-3,3:-3]
        z = correlate(support,kn,mode="constant")[3:-3,3:-3]
        keep = (w >= PATCH_SUPPORT*sp) & (z >= PATCH_SUPPORT*sn)
        fully_supported = np.isclose(w, sp, rtol=0., atol=1e-12) & np.isclose(z, sn, rtol=0., atol=1e-12)
        left = np.divide(a,w,out=np.zeros_like(a),where=keep)
        right = np.divide(b,z,out=np.zeros_like(b),where=keep)
        result.append(np.where(fully_supported, a-b, sp*(left-right)))
    return np.stack(result).astype(np.float32)


def feature_checks(weights):
    zero = np.full((256,256),127,np.uint8)
    pre.require(not responses(zero, weights, "normalized").any(), "Neutral gray acquired a response")
    pattern = np.random.default_rng(17).choice(np.array([1,254],dtype=np.uint8),size=(256,256))
    got = responses(pattern,weights,"normalized")
    fixed = responses(pattern,weights,"masked")
    np.testing.assert_array_equal(got[:,6:-6,6:-6],fixed[:,6:-6,6:-6])
    # At a supported sample, use scalar weighted sums to verify both spatial lobes.
    y,x = 122,115
    grid = pattern.astype(np.float64)-127.
    pixel = grid[y-6:y+1,x-6:x+1]
    scalar = (weights[0][0]*pixel).sum()-(weights[1][0]*pixel).sum()
    np.testing.assert_allclose(fixed[0,y,x],scalar,atol=3e-5,rtol=0.)
    held = zero.copy()
    held[128,128] = 0
    pre.require(not np.any(responses(held,weights,"normalized")>=THRESHOLD), "One visible pixel passed lobe support")
    return dict(blank_exact_zero=True, fully_visible_interior_consistent=True, scalar_DoG_replay=True,
                isolated_single_pixel_has_no_threshold_source=True, counterexamples=4)


def images_for(part):
    archive = pre.read(pre.checked(part))
    original = {r["index"]:r for r in archive["rows"]}
    parent = Path(part["path"]).parent.resolve()
    pre.require(archive["status"] == "original_JPEGs_verified" and archive["dataset"] == "yasharrs/eth-animal"
                and archive["version"] == 32 and len(original) == len(archive["rows"]), "Wrong pixel archive")
    return parent, original


def extract(jpeg, rows, prep, weights):
    import torch
    from SpykeTorch import functional as sf
    from vision.preprocessing import safe_latency

    root, originals = images_for(jpeg)
    all_values = {name:[] for name in ("original_S1","masked_S1",CANDIDATE)}
    details = {name:[] for name in all_values}
    with torch.inference_mode():
        for row in rows:
            item = originals[row["index"]]
            path = Path(item["path"]).resolve()
            pre.require(path.is_relative_to(root) and row["jpeg_sha256"] == item["sha256"]
                        and all(item[k] == row[k] for k in ("source_id","noise_level","label")),
                        "Original stimulus identity differs")
            raw = pre.checked(dict(path=str(path),sha256=item["sha256"])).read_bytes()
            with Image.open(BytesIO(raw)) as im:
                pre.require(im.format == "JPEG" and im.size == (256,256), "Wrong frozen JPEG geometry")
                gray = np.asarray(im.convert("L"))
                controls = {"original_S1":prep.dog(im)}
            for label, mode in (("masked_S1","masked"),(CANDIDATE,"normalized")):
                values = responses(gray,weights,mode)
                values[values < THRESHOLD] = 0.
                controls[label] = torch.from_numpy(values[None])
            for name,v in controls.items():
                amplitude = sf.local_normalization(v,8)
                flags = safe_latency(amplitude,30)
                values = summarize(amplitude[0].numpy(),flags.numpy())[:,:18]
                all_values[name].append(values.ravel())
                details[name].append(int(flags[4].sum()))
    return {k:np.stack(v) for k,v in all_values.items()}, details


def predict(y, features, cells, noise, groups):
    k = y.shape[-1]
    models = ("noise_only", "class_noise", "original_S1", "masked_S1", CANDIDATE)
    estimates = {arm:np.empty_like(y) for arm in models}
    errors = {}
    for group in np.unique(groups):
        fit, check = groups != group, groups == group
        counts = y[:,fit].transpose(1,0,2).reshape(fit.sum(),-1)
        axes = (int(check.sum()),len(y),k)
        for arm, levels in (("noise_only",noise),("class_noise",cells)):
            estimates[arm][:,check] = averages(counts,levels,fit,check).reshape(axes).transpose(1,0,2)
        residual = counts-averages(counts,cells,fit,fit)
        baseline = averages(counts,cells,fit,check)
        for arm,value in features.items():
            centered = value.copy()
            for use in (fit,check):
                centered[use] -= averages(value[fit],cells,fit,use)
            gram, cross = kernel(centered,fit,check)
            gram.flat[::len(gram)+1] += 1.
            coefficient = solve(gram,residual,assume_a="pos")
            error = float(np.max(np.abs(gram@coefficient-residual)))
            pre.require(error < 1e-10,"Grouped ridge did not solve the registered objective")
            errors[f"{group}/{arm}"] = error
            estimates[arm][:,check] = simplex((baseline+cross@coefficient).reshape(axes)).transpose(1,0,2)
    return estimates, errors


def measures(task, labels, noise, groups, y, estimates):
    mapped = {
        "noise_only":estimates["noise_only"],"class_noise":estimates["class_noise"],
        "sensory_Hz":estimates["original_S1"],"unordered_spikes":estimates["masked_S1"],order.CANDIDATE:estimates[CANDIDATE],
    }
    score = order.score(task,labels,noise,groups,y,mapped)
    names = {"sensory_Hz":"original_S1","unordered_spikes":"masked_S1",order.CANDIDATE:CANDIDATE}
    for section in ("wrong_option_Brier","focal_wrong_option_Brier","easy_accuracy_Brier"):
        score[section] = {k:{names.get(arm,arm):v for arm,v in values.items()} for k,values in score[section].items()}
    score["qualifies_connector_design"] &= score["gain_vs_best"] > 0.
    return score


def task_results(task, panel, protocol, prep, weights, plan, registration_ref, output):
    rows, folds = paired.discovery_scope(task,panel,protocol)
    _,_,labels,noise,groups,_,shuffled = paired.partition(task,panel,protocol,rows,folds)
    cells = labels*len(panel["noise_levels"])+np.unique(noise,return_inverse=True)[1]
    features, details = extract(plan["exact_JPEGs"][task],rows,prep,weights)
    archive = output/f"{task}_before_targets.npz"
    indices = [row["index"] for row in rows]
    with archive.open("xb") as dest:
        np.savez_compressed(dest,index=indices,label=labels,noise=noise,group=groups,**features)
    seal = save_new(output/f"{task}_pretarget.json",dict(
        registration=registration_ref,features=pre.bind(archive),exact_images=len(indices),
        original_JPEGs=plan["exact_JPEGs"][task],first_five_event_counts=details,
        fitted_or_human_outcomes_opened=False))
    target = paired.fractions(task,protocol,rows)
    y = target[shuffled]
    estimates, residual = predict(y,features,cells,noise,groups)
    destination = output/f"{task}_out_of_group_predictions.npz"
    with destination.open("xb") as dest:
        np.savez_compressed(dest,index=indices,label=labels,noise=noise,group=groups,
                            human_counts=np.rint(20*target).astype(np.uint8),
                            **{k:value[0] for k,value in estimates.items()})
    return dict(images=len(rows),actual_observations=len(rows)*20,grouped_sources=len(folds),
                pretarget=seal,predictions=pre.bind(destination),normal_equations=residual,
                **measures(task,labels,noise,groups,y,estimates))


def run(output,digest):
    import torch
    from vision.preprocessing import S1Transform

    start,wall = process_time(),perf_counter()
    ref = pre.bind(output/"registration.json")
    plan = pre.read(pre.checked(ref))
    pre.require(ref["sha256"]==digest and plan==registration()
                and not any(p for p in output.iterdir() if p.name not in ("registration.json","registration.json.lock")),
                "Use the original registration once")
    panel = pre.read(pre.checked(plan["panel"]))
    protocol = pre.read(pre.checked(panel["protocol"]))
    torch.set_num_threads(1)
    prep = S1Transform("gray_background",timesteps=30)
    weights = split_lobes(prep.filter.kernels.numpy().astype(np.float64)[:,0])
    try:
        with reserve(pre.WORK/"cpu_fit_slots",timeout=60),threadpool_limits(limits=1):
            checks = feature_checks(weights)
            results = {}
            for task in PIXEL_DIGESTS:
                print(f"{task}: comparing original and support-normalized S1 responses",flush=True)
                results[task] = task_results(task,panel,protocol,prep,weights,plan,ref,output)
        outcome = dict(status="completed_original_discovery",tasks=results,independent_pixel_checks=checks)
    except Exception as failure:
        save_new(output/"report.json",dict(status="execution_failed",registration=ref,error_type=type(failure).__name__,
                 error=str(failure),process_seconds=process_time()-start,wall_seconds=perf_counter()-wall))
        raise
    return save_new(output/"report.json",dict(schema=SCHEMA,registration=ref,**outcome,held_outcomes_read=False,
                    gpu_submissions=0,new_native_paths=0,fit_accepted=False,
                    process_seconds=process_time()-start,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","run"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--digest")
    args=parser.parse_args()
    if args.action=="register":
        plan=registration()
        args.output.mkdir(parents=True,exist_ok=False)
        print(save_new(args.output/"registration.json",plan))
    else:
        print(run(args.output,args.digest))

