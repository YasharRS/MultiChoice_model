"""Measure which rival a masked-image geometry cue can predict on grouped TRAIN."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time

from tools import prepare_goal47_regional_rates as frozen
from tools import probe_goal47_paired_noise_rivals as paired

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.score_goal46_conv3_spatial import averages
from tools.score_goal47_direct_choices import FOCAL


SCHEMA = "goal47_visible_pixel_pair_geometry_v1"
SIDE = 256
CELL = 64
CENTRE = 127
CONTRAST_FLOOR = 12
LAGS = ((0, 8), (8, 0), (8, 8), (8, -8),
        (0, 24), (24, 0), (24, 24), (24, -24),
        (0, 48), (48, 0), (48, 48), (48, -48))
OLD = frozen.WORK / "pooled_human_fit_20261112_v39"
PIXEL_DIGESTS = {
    "3class": "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100",
    "4class": "5604a5ca9a4c2f456e2c8dc640bea79c929701881f5efdd7ad6ec64e45c56162",
}
CANDIDATE = "spatial_pairs"
BASE = "pixel_marginals"
ARMS = ("noise_only", "class_noise", BASE, CANDIDATE)
PRIMARY_COMPARATORS = ARMS[:-1]
EPS = 1e-12
MAX_SLOPE = 16.
SMOOTHING = 8.
CELL_INDEX = ((np.arange(SIDE)[:,None]//CELL)*(SIDE//CELL) + np.arange(SIDE)[None,:]//CELL)


def registration():
    visual = dict(path=str(frozen.WORK/"pooled_human_fit_20261112_v45/K4_visual_rival_affinity_01.json"),
                  sha256="ad859047697492f2983b924e1b2d031c2bf378f8fdfc19c64429d3edf076e5b6")
    first_order = dict(path=str(paired.OUT/"early_regional_order_01/independent_review.json"),
                       sha256="c08b4ce63d8a985a6060be8b0e8c5e3fd4f1e4e3090f5ee41a79fdbf95175999")
    require = frozen.require
    external, closed = (frozen.read(frozen.checked(ref)) for ref in (visual, first_order))
    require(external["result"]["supports_spike_cue"] and closed["status"] == "verified_no_connector_promotion",
            "Need the verified external affinity gain and the rejected spike-order test")
    pixels = {task: dict(path=str(OLD/f"k{task[0]}_presented_images_01/manifest.json"), sha256=digest)
              for task, digest in PIXEL_DIGESTS.items()}
    for ref in pixels.values():
        frozen.checked(ref)
    return dict(
        schema=SCHEMA, status="locked_before_discovery_targets", source=frozen.bind(__file__),
        previous_visual_affinity=visual, previous_spike_order=first_order, panel=paired.PANEL,
        discovery={key: frozen.bind(path) for key,path in paired.DISCOVERY_PATHS.items()}, pixels=pixels,
        affected="Local outcome-blind pixel diagnostic. The original presented JPEGs, SNN, t11 and W0 are unchanged.",
        novelty="Use original pixel pairs at 8, 24, and 48 px before downsampling. Both endpoints must differ "
                "from gray 127 by at least 12. Take the signed product of their clipped contrast, stratified "
                "by origin cell and directed displacement. Remove the expected product under independent "
                "marginals, with finite opportunity shrinkage. No clean parent image, external embedding or "
                "denoising reconstruction is supplied.",
        parameters=dict(native_size=SIDE, region_size=CELL, contrast_floor=CONTRAST_FLOOR,
                        contrast_scale=128, ordered_pixel_offsets=[list(pair) for pair in LAGS],
                        opportunity_shrinkage=SMOOTHING, affinity_max_slope=MAX_SLOPE),
        comparators="A class/noise baseline, noise-only alternative frequencies, and the same estimator "
                    "on marginal contrast and co-visibility only. The marginal comparator sees every pair "
                    "opportunity count and each endpoint mean without the paired contrast product.",
        model="On complementary 68% discovery images only, learn one class prototype for each view, with "
              "zero or nonvarying feature coordinates zeroed by complementary TRAIN. Combined class "
              "affinity is the equal average of marginal and spatial pair cosine affinities. A single "
              "nonnegative scalar slope 0..16 adapts conditional wrong-option counts on complementary "
              "all-noise discovery responses. True class/noise are used only by the diagnostic baseline, "
              "centering and scoring. No classifier outputs drive Wang.",
        criterion="Positive prelocked conditional Brier gain over all controls by pooled score, all three "
                  "groups, each task-specific .92 rival, and both .68 and .74 easy scores. The same 499 "
                  "whole-source profile shuffles, p <= .025 per task and positive pooled gain required. "
                  "An eligible diagnostic warrants a future sensory redesign proposal, not a native result.",
        expected_images=paired.EXPECTED, held_outcomes_allowed=False,
        locked_screen_outcomes_allowed=False, raw_human_upload=False,
    )


def slices(dr, dc):
    left = (slice(max(0, -dr), min(SIDE, SIDE-dr)), slice(max(0, -dc), min(SIDE, SIDE-dc)))
    right = (slice(max(0, dr), min(SIDE, SIDE+dr)), slice(max(0, dc), min(SIDE, SIDE+dc)))
    return left, right


def pair_features(rgb):
    """Texture of visible JPEG residue, with co-visibility and first moments separated."""
    frozen.require(rgb.shape == (SIDE, SIDE, 3) and rgb.dtype == np.uint8, "Original JPEG geometry differs")
    spread = np.ptp(rgb, axis=2)
    frozen.require(not spread.any(), "Unexpected chroma in the original diagnostic JPEGs")
    gray = rgb[..., 0].astype(np.float64)
    z = (gray - CENTRE)/128.
    valid = np.abs(gray-CENTRE) >= CONTRAST_FLOOR
    cells = CELL_INDEX.ravel()
    n = (SIDE//CELL)**2
    total = np.bincount(cells, weights=valid.ravel(), minlength=n)
    observed = np.bincount(cells, weights=(z*valid).ravel(), minlength=n)
    square = np.bincount(cells, weights=(z*z*valid).ravel(), minlength=n)
    regional = np.stack((total/(CELL*CELL), observed/(total+SMOOTHING), square/(total+SMOOTHING)))
    marginal, dependence = [regional.ravel()], []
    for dr, dc in LAGS:
        left, right = slices(dr, dc)
        good = valid[left] & valid[right]
        region = CELL_INDEX[left][good]
        a, b = z[left][good], z[right][good]
        m, pa, pb, pab = [np.bincount(region, weights=value, minlength=n)
                          for value in (None, a, b, a*b)]
        scale = m+SMOOTHING
        product_of_means = np.divide(pa*pb, m, out=np.zeros(n), where=m > 0)
        dependence.append((pab-product_of_means)/scale)
        marginal.append(np.r_[m/(CELL*CELL), pa/scale, pb/scale])
    return np.concatenate(marginal), np.concatenate(dependence)


def feature_checks():
    blank = np.full((SIDE, SIDE, 3), CENTRE, dtype=np.uint8)
    for value in pair_features(blank):
        frozen.require(not value.any(), "Neutral gray produces a pixel cue")
    # Negating contrast on both ends preserves centered products and negates each signed marginal.
    rng = np.random.default_rng(17)
    original = rng.integers(0, 255, size=(SIDE, SIDE, 1), dtype=np.uint8).repeat(3, axis=2)
    marginal, dependence = pair_features(original)
    _, reversed_contrast = pair_features(254-original)
    np.testing.assert_array_equal(dependence, reversed_contrast)
    dr, dc = LAGS[6]
    a, b = [], []
    for row in range(CELL):
        for col in range(CELL):
            x = int(original[row, col, 0])-CENTRE
            y = int(original[row+dr, col+dc, 0])-CENTRE
            if abs(x) >= CONTRAST_FLOOR and abs(y) >= CONTRAST_FLOOR:
                a.append(x/128.); b.append(y/128.)
    manual = (sum(x*y for x,y in zip(a,b,strict=True))-sum(a)*sum(b)/len(a))/(len(a)+SMOOTHING)
    np.testing.assert_allclose(dependence[6*16], manual, atol=1e-15, rtol=0.)
    return dict(blank_zero=True, global_contrast_inversion_invariant=True, independent_sampled_cell=1,
                marginal_features=len(marginal), pair_features=len(dependence))


def feature_bank(pixel_ref, rows):
    file = Path(pixel_ref["path"])
    manifest = frozen.read(frozen.checked(pixel_ref))
    frozen.require(manifest["status"] == "original_JPEGs_verified" and manifest["dataset"] == "yasharrs/eth-animal"
                   and manifest["version"] == 32, "Require original version-32 presented stimuli")
    pixels = {row["index"]: row for row in manifest["rows"]}
    frozen.require(len(pixels) == len(manifest["rows"]), "Repeated JPEG index")
    result = {}
    modes = Counter()
    for row in rows:
        pixel = pixels[row["index"]]
        item = (file.parent/pixel["path"]).resolve()
        frozen.require(item.is_relative_to(file.parent.resolve()) and item == Path(pixel["path"]).resolve()
                       and pixel["sha256"] == row["jpeg_sha256"]
                       and all(pixel[f] == row[f] for f in ("source_id","label","noise_level")),
                       "Exact discovery stimulus differs from the archived JPEG")
        payload = frozen.checked(dict(path=str(item), sha256=pixel["sha256"])).read_bytes()
        with Image.open(BytesIO(payload)) as image:
            frozen.require(image.format == "JPEG", "Expected original JPEG bytes")
            modes[image.mode] += 1
            rgb = np.asarray(image.convert("RGB"))
        result[row["index"]] = pair_features(rgb)
    marginal, joint = map(np.stack, zip(*result.values(), strict=True))
    return marginal, joint, dict(verified_original_jpegs=len(result), source_file_modes=dict(modes),
                                 decoded_RGB_channels_equal=len(result))


def affinity(features, usable, labels, fit):
    x = features.copy()
    rms = np.sqrt(np.mean(x[fit]**2, axis=0))
    x = np.divide(x, rms, out=np.zeros_like(x), where=rms > EPS)
    unit = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, unit, out=np.zeros_like(x), where=unit > EPS)
    centres = np.stack([x[fit & usable & (labels == cls)].mean(axis=0) for cls in np.unique(labels)])
    norm = np.linalg.norm(centres, axis=1, keepdims=True)
    frozen.require((norm > EPS).all(), "A 68% visual template has no evidence")
    return x @ (centres / norm).T


def tilt(prior, score, slope):
    p = prior * np.exp(slope[:,None,None] * score)
    return p / p.sum(axis=-1, keepdims=True)


def fit_tilt(y, prior, score):
    total = y.sum(axis=-1)
    observed = np.sum(y*score, axis=(1, 2))

    def gradient(slope):
        return (total * (tilt(prior, score, slope) * score).sum(axis=-1)).sum(axis=1) - observed

    low = np.zeros(len(y))
    high = np.full(len(y), MAX_SLOPE)
    at_low, at_high = gradient(low) >= 0, gradient(high) <= 0
    for _ in range(30):
        mid = (low+high)/2
        larger = gradient(mid) > 0
        low, high = np.where(larger, low, mid), np.where(larger, mid, high)
    slope = np.where(at_low, 0., np.where(at_high, MAX_SLOPE, (low+high)/2))
    grad = gradient(slope)[0]
    frozen.require((slope[0]==0. and grad >= 0.) or (slope[0]==MAX_SLOPE and grad <= 0.)
                   or abs(grad)<=2e-6, "Observed scalar loss did not solve the bounded optimum")
    return slope


def pretarget_scores(marginal, pairs, cells, labels, noise, groups):
    levels = np.unique(cells)
    evidence = {}
    for group in np.unique(groups):
        fit = groups != group
        a = affinity(marginal, noise == .68, labels, fit)
        b = affinity(pairs, noise == .68, labels, fit)
        values = {BASE: a, CANDIDATE: .5*(a+b)}
        for score in values.values():
            for level in levels:
                group_mask = cells == level
                score[group_mask] -= score[group_mask & fit].mean(axis=0)
        evidence[int(group)] = values
    return evidence


def conditional_probes(y, evidence, label, noise, cells, groups):
    wrong_mask = ~np.eye(y.shape[-1], dtype=bool)[label]
    counts = np.where(wrong_mask, y, 0.)
    predictions = {arm: np.empty_like(counts) for arm in ARMS}
    slopes = {}
    for group, raw in evidence.items():
        train, check = groups != group, groups == group
        from_noise = averages(counts[:,train].transpose(1,0,2).reshape(train.sum(), -1), noise, train, check)
        raw_prior = from_noise.reshape(check.sum(), len(y), -1).transpose(1,0,2)
        weighted = np.where(wrong_mask[check], raw_prior, 0.)
        normal = weighted.sum(axis=-1, keepdims=True)
        uniform = wrong_mask[check]/(y.shape[-1]-1)
        predictions["noise_only"][:,check] = np.divide(weighted, normal,
            out=np.broadcast_to(uniform,weighted.shape).copy(), where=normal > 0)

        # Use the fixed half-count for sparse class/noise cells.
        keys = np.unique(cells)
        lookup = np.stack([counts[:,train & (cells == v)].sum(axis=1) for v in keys], axis=1)
        allowed = np.array([wrong_mask[cells == v][0] for v in keys])
        prior = (lookup + .5*allowed) / (lookup + .5*allowed).sum(axis=-1, keepdims=True)
        per_image = prior[:, np.searchsorted(keys,cells)]
        predictions["class_noise"][:,check] = per_image[:,check]
        slopes[group] = {}
        for arm, score in raw.items():
            slope = fit_tilt(counts[:,train],per_image[:,train],score[train])
            predictions[arm][:,check] = tilt(per_image[:,check],score[check],slope)
            slopes[group][arm] = float(slope[0])
    for p in predictions.values():
        np.testing.assert_allclose(p.sum(axis=-1), 1., rtol=0., atol=1e-12)
        frozen.require(not p[:,~wrong_mask].any(), "Conditional prediction includes the correct class")
    return counts, predictions, slopes


def measure(task, counts, predictions, labels, noise, groups):
    mass = counts.sum(axis=-1, keepdims=True)
    pmf = np.divide(counts, mass, out=np.zeros_like(counts), where=mass > 0.)
    error = {k: (p-pmf)**2 * mass for k,p in predictions.items()}

    def scores(mask, option=None):
        denominator = mass[0,mask].sum()
        frozen.require(denominator > 0, "No wrong choices in a registered scope")
        return {arm: float((a[0,mask,:] if option is None else a[0,mask,option]).sum()/denominator)
                for arm,a in error.items()}

    scopes = {"pooled":scores(np.ones(len(labels), dtype=bool))}
    for g in np.unique(groups):
        scopes[f"group_{g}"] = scores(groups==g)
    for level in (.68,.74):
        scopes[f"easy_{int(100*level)}"] = scores(noise==level)
    focal = {f"{label}_to_{rival}_92":scores((labels==label)&(noise==.92),rival)
             for label,rival in FOCAL[task]}
    loss = {arm:value.sum(axis=(1,2))/mass.sum(axis=(1,2)) for arm,value in error.items()}
    delta = np.minimum.reduce([loss[arm] for arm in PRIMARY_COMPARATORS])-loss[CANDIDATE]
    tail = float(np.mean(delta >= delta[0]-EPS))
    guards = {scope:values[CANDIDATE] < min(values[arm] for arm in PRIMARY_COMPARATORS)-EPS
              for scope,values in (scopes | focal).items()}
    guards["whole_source_shuffle"] = bool(delta[0] > EPS and tail <= .025)
    return dict(loss=scopes, focal=focal, permutation_tail=tail, pooled_gain_vs_best_control=float(delta[0]),
                guards=guards, supports_distinct_sensory_proposal=all(guards.values()))


def run_task(task, panel, protocol, lock_ref, plan, output):
    rows, folds = paired.discovery_scope(task, panel, protocol)
    _, _, labels, noise, groups, _, shuffles = paired.partition(task, panel, protocol, rows, folds)
    cells = labels*len(panel["noise_levels"])+np.unique(noise,return_inverse=True)[1]
    marginal, geometry, provenance = feature_bank(plan["pixels"][task], rows)
    affinities = pretarget_scores(marginal, geometry, cells, labels, noise, groups)
    feature_path = output / f"{task}_image_features.npz"
    with feature_path.open("xb") as stream:
        np.savez_compressed(stream,index=[row["index"] for row in rows],marginal=marginal,
                            spatial_pairs=geometry, label=labels, group=groups, noise=noise)
    before = save_new(output / f"{task}_pretarget.json",
        dict(registration=lock_ref, images=provenance, features=frozen.bind(feature_path),
             exact_jpegs=plan["pixels"][task], held_outcomes_read=False))
    observed = paired.fractions(task,protocol,rows)
    counts, predictions, scales = conditional_probes(observed[shuffles],affinities,labels,noise,cells,groups)
    path = output/f"{task}_out_of_group_predictions.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,index=[row["index"] for row in rows],counts=np.rint(20*observed).astype(np.uint8),
                            label=labels, group=groups, noise=noise, **{key:value[0] for key,value in predictions.items()})
    return dict(images=len(rows),original_sources=len(folds),observed_choices=20*len(rows),pretarget=before,
                predictions=frozen.bind(path),slopes=scales,**measure(task,counts,predictions,labels,noise,groups))


def run(output, digest):
    wall, cpu = perf_counter(), process_time()
    lock = frozen.bind(output/"registration.json")
    plan = frozen.read(frozen.checked(lock))
    frozen.require(lock["sha256"] == digest and plan == registration()
                   and not any(p for p in output.iterdir() if p.name not in ("registration.json","registration.json.lock")),
                   "Use the registered untouched analysis only")
    panel = frozen.read(frozen.checked(plan["panel"]))
    protocol = frozen.read(frozen.checked(panel["protocol"]))
    try:
        with reserve(frozen.WORK/"cpu_fit_slots",timeout=60), threadpool_limits(limits=1):
            checks = feature_checks()
            tasks = {}
            for task in PIXEL_DIGESTS:
                print(f"{task}: measuring original JPEG contrast at visible pixel pairs",flush=True)
                tasks[task] = run_task(task,panel,protocol,lock,plan,output)
        result = dict(status="completed_discovery_probe",checks=checks,tasks=tasks)
    except Exception as failure:
        save_new(output/"report.json",dict(status="failed",registration=lock,error=type(failure).__name__,
                 reason=str(failure),process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))
        raise
    return save_new(output/"report.json",dict(schema=SCHEMA,registration=lock,**result,held_outcomes_read=False,
                 locked_screen_outcomes_read=False,confirmation_outcomes_read=False,new_native_paths=0,
                 behavioral_fit_accepted=False,process_seconds=process_time()-cpu,
                 wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","run"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.action == "register":
        plan = registration()
        args.output.mkdir(parents=True,exist_ok=False)
        print(save_new(args.output/"registration.json",plan))
    else:
        print(run(args.output,args.digest))

