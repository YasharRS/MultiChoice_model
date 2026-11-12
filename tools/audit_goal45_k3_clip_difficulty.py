"""Test direct image-only K3 difficulty with frozen CLIP as a diagnostic control."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k3_centroid_difficulty as earlier
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = earlier.OUT
ARCHIVE = earlier.owned.WORK / "pooled_human_fit_20261112_v39"
PLAN = OUT / "K3_CLIP_image_only_difficulty_registration_01.json"
PRETARGET = OUT / "K3_CLIP_image_only_difficulty_pretarget_01.json"
REPORT = OUT / "K3_CLIP_image_only_difficulty_01.json"
SCHEMA = "goal45_K3_CLIP_image_only_difficulty_v1"
MANIFEST_SHA = "7be6c21b5890ecfcbf5c763a52fc1f47ebe94d2ee998a26bf2ce2b2775b908c7"
FEATURES_SHA = "e6ce2f84f0c48d10f914b720e318e296a9e0dce6b2ed67f15026c011aadc93e1"
PIXELS_SHA = "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100"
PRIOR_SHA = "73eabc7cfd4f2c26f742acc333b110551b3e68f2ea63040219d13c2bbdd94d50"
RIDGE, TOLERANCE = 1., 1e-12


def specification():
    owned = earlier.owned
    prior = owned.fixed(ARCHIVE / "frozen_clip_choice_01.json", PRIOR_SHA)
    previous = read(checked(prior))
    feature_manifest = owned.fixed(ARCHIVE / "k3_frozen_clip_features_01" / "features_manifest.json", MANIFEST_SHA)
    manifest = read(checked(feature_manifest))
    require(manifest["status"] == "outcome_blind_features_verified" and manifest["task"] == owned.TASK
            and manifest["images"] == 420 and not manifest["human_outcomes_read"] and not previous["held_outcomes_read"]
            and manifest["data"]["sha256"] == FEATURES_SHA and manifest["pixel_manifest"]["sha256"] == PIXELS_SHA
            and previous["tasks"][owned.TASK]["feature_manifest"] == feature_manifest,
            "Exact frozen visual control archive required")
    return dict(
        schema=SCHEMA, status="locked_before_direct_image_only_difficulty_score",
        sources=[bind(p) for p in (__file__, earlier.__file__, owned.__file__, owned.probe.__file__)],
        inputs=dict(behavior=owned.inputs(), prior=prior, manifest=feature_manifest, pixels=manifest["pixel_manifest"],
                    embedding=manifest["data"], checkpoint=manifest["model"]),
        scope="Original K3 source_0 ownTRAIN, 420 images, 84 sources and 8400 original aggregate choices. "
              "Three unchanged inner source groups. Keep all five noise variants of each source together.",
        motivation="Prior frozen CLIP association predicted difficulty better in all three groups only under "
                   "class/noise-conditioned inference. Prior class-prototype and t11 leader-agreement diagnostics "
                   "had different targets. Test direct correct-frequency predictability without those variables.",
        predictor="One ridge-1 scalar forecast of human image-level correctness per complementary source split. "
                  "Frozen 512-dimensional unit CLIP embeddings, one global intercept, and complementary fitting "
                  "mean and RMS for each coordinate, with no class/noise/label at prediction. Divide kernel dot "
                  "products by active dimension as in Goal39. Clip the scalar to [0,1]. No encoder or feature tuning.",
        endpoint="Paired image-mean squared error versus complementary class/noise and noise-only means. "
                 "Report pooled, each original source group, high combined 86/92%, and separate 68% and 74%.",
        permutation="Use the 499 original seed-0 whole-source profile shuffles in true class and inner source "
                    "group. Refit the direct ridge for each shuffled correctness outcome. Primary gain compares "
                    "candidate to the lower pooled loss of the two unchanged complementary controls.",
        guard="Strict positive pooled and each-group improvement versus both controls, no worse than either "
              "control at each easy level, and one-sided primary shuffle tail at most .05.",
        interpretation="Visual information control only. Frozen public encoder pretraining overlap is unknown. "
                       "Neither a pass nor a failure changes the protected SNN/connector, authorizes CLIP inputs, "
                       "selects a candidate, triggers a new variant, or contributes a native result.",
        raw_human_rows_allowed=False, held_outcomes_allowed=False, gpu_allowed=False,
    )


def prepare(refs):
    owned = earlier.owned
    samples, ids, folds = owned.scope_metadata(refs["behavior"])
    labels, noise, cells, inner, shuffles = owned.group_rows(samples, ids)
    sources = np.array([samples[i]["source_id"] for i in ids])
    pixels = read(checked(refs["pixels"]))
    require(pixels["status"] == "original_JPEGs_verified" and pixels["version"] == 32
            and len(pixels["rows"]) == len(ids), "Exact original presented pixels required")
    visual_rows = sorted(pixels["rows"], key=lambda row: row["index"])
    for index, row in zip(ids, visual_rows, strict=True):
        expected = samples[index]
        require(index == row["index"] and all(row[k] == expected[k] for k in owned.FIELDS),
                "Original frozen JPEG metadata shifted")
    with np.load(checked(refs["embedding"]), allow_pickle=False) as stored:
        for name, expected in (("indices", ids), ("sources", sources), ("labels", labels), ("noise", noise)):
            np.testing.assert_array_equal(stored[name], expected)
        x = stored["features"].astype(np.float64)
    require(x.shape == (420, 512) and np.isfinite(x).all(), "Exact frozen visual embeddings required")
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=2e-6, rtol=0.)
    return x, labels, noise, cells, inner, shuffles, ids, folds


def ridge_predictions(features, y, noise, cells, inner):
    candidate, noise_only, class_noise = (np.empty_like(y) for _ in range(3))
    proofs = []
    for group in np.unique(inner):
        train, valid = inner != group, inner == group
        training = features[train]
        center = training.mean(0)
        rms = np.sqrt(np.mean((training - center) ** 2, axis=0))
        active = rms > TOLERANCE
        require(active.any(), "Degenerate frozen CLIP design")
        standardized = (features[:, active] - center[active]) / (rms[active] * np.sqrt(active.sum()))
        x, query = standardized[train], standardized[valid]
        intercept = y[:, train].mean(1, keepdims=True)
        residual = y[:, train] - intercept
        gram = x @ x.T + RIDGE * np.eye(len(x))
        dual = solve(gram, residual.T, assume_a="pos")
        beta = x.T @ dual
        candidate[:, valid] = np.clip(intercept + (query @ beta).T, 0., 1.)
        primal_normal_error = (x.T @ x + RIDGE * np.eye(x.shape[1])) @ beta[:, 0] - x.T @ residual[0]
        np.testing.assert_allclose(primal_normal_error, 0., atol=1e-10, rtol=0.)
        proofs.append(dict(group=int(group), fitting_images=len(x), assessed_images=len(query),
                           active_coordinates=int(active.sum()), intercept=float(intercept[0, 0]),
                           maximum_primal_normal_equation_residual=float(abs(primal_normal_error).max())))
        noise_only[:, valid] = earlier.stratum_means(y, noise, train)[:, valid]
        class_noise[:, valid] = earlier.stratum_means(y, cells, train)[:, valid]
    for control in (noise_only, class_noise):
        np.testing.assert_allclose(control, np.broadcast_to(control[0], control.shape), atol=TOLERANCE, rtol=0.)
    return candidate, noise_only, class_noise, proofs


def run(digest):
    require(not PRETARGET.exists() and not REPORT.exists(), "Use new diagnostic outputs")
    cpu, wall = process_time(), perf_counter()
    lock_ref = earlier.owned.fixed(PLAN, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == specification(),
            "Immutable visual diagnostic lock differs")
    refs = lock["inputs"]
    with reserve(earlier.owned.WORK / "cpu_fit_slots", timeout=60):
        x, labels, noise, cells, inner, shuffles, ids, folds = prepare(refs)
        seal = save_new(PRETARGET, dict(
            registration=lock_ref, arrays={name: earlier.owned.seal_array(values) for name, values in
                                          dict(features=x, ids=ids, labels=labels, noise=noise, cells=cells,
                                               inner=inner, shuffles=shuffles).items()},
            ownTRAIN_targets_opened=False, raw_human_rows_opened=False, outer_held_outcomes_opened=False,
            recorded_at=now(),
        ))
        human = earlier.owned.own_train_targets(refs["behavior"]["sealed_ownTRAIN_counts"], ids, inner, folds)
        y = human[np.arange(len(ids)), labels][shuffles]
        require(y.shape == (500, 420), "One original target profile and 499 shuffles required")
        *predictions, proofs = ridge_predictions(x, y, noise, cells, inner)
        require(all(np.isfinite(p).all() for p in predictions), "Missing finite cross-validated predictions")
        losses = np.stack([(p - y) ** 2 for p in predictions], axis=-1)
        pooled = losses.mean(axis=1)
        gain = pooled[:, 1:].min(axis=1) - pooled[:, 0]
        tail = float((1 + np.count_nonzero(gain[1:] >= gain[0])) / len(gain))
        masks = dict(pooled=np.ones(len(ids), dtype=bool), high=noise >= .86, easy_68=noise == .68,
                     easy_74=noise == .74, **{f"source_group_{g}": inner == g for g in range(3)})
        rows, guards = {}, {"permutation_tail_at_most_05": tail <= .05}
        for name, mask in masks.items():
            value = losses[0, mask].mean(0)
            replay = [sum(float(v) for v in losses[0, mask, column]) / int(mask.sum()) for column in range(3)]
            np.testing.assert_allclose(value, replay, rtol=0., atol=TOLERANCE)
            rows[name] = dict(zip(("image_only_CLIP", "noise_only", "class_noise"), value.tolist(), strict=True))
            if name.startswith("easy"):
                guards[name + "_nonworse"] = bool(value[0] <= value[1:].min() + TOLERANCE)
            elif name != "high":
                guards[name + "_strict_gain"] = bool(value[0] < value[1:].min() - TOLERANCE)
    return save_new(REPORT, dict(
        schema=SCHEMA, registration=lock_ref, pretarget=seal, scores=rows, guards=guards,
        pooled_gain_over_better_control=float(gain[0]), permutation_tail=tail,
        shuffled_gain_95th=float(np.quantile(gain[1:], .95)), fit_proofs=proofs,
        supports_image_only_difficulty_control=all(guards.values()), images=420, sources=84, human_choices=8400,
        raw_human_rows_opened=False, outer_held_outcomes_opened=False, native_paths=0,
        model_promoted=False, CLIP_used_as_sensory_input=False, process_seconds=process_time() - cpu,
        wall_seconds=perf_counter() - wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "register":
            require(not PLAN.exists() and not PRETARGET.exists() and not REPORT.exists(), "Use fresh diagnostic paths")
            print(save_new(PLAN, dict(**specification(), recorded_at=now())))
        else:
            print(run(args.sha256))

