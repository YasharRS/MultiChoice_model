"""Screen one training-only visual-teacher direction on exact K3 t11 rates."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_class_blind_prototypes as prototypes
from tools import goal39_k3_archive as archive
from tools import screen_goal37_k3_residual_information as protected
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax


probe = prototypes.probe
SCHEMA = "goal40_k3_visual_direction_transfer_v1"
PREFIX_SECONDS = .300
RIDGE = 1.
DOSE = .10
CONTRAST = .25
Q95 = 1.0730018794008156
HZ_FACTOR = 40 * 16 / Q95
ATOL = 1e-12


def register(output):
    require(output.parent == probe.WORK / "pooled_human_fit_20261112_v40",
            "Use the distinct Goal40 work folder")
    prototype_ref = bind(probe.OUT / "class_blind_prototypes_02.json")
    prototype_report = read(checked(prototype_ref))
    prototype_lock = read(checked(prototype_report["registration"]))
    require(prototype_report["schema"] == prototypes.SCHEMA
            and prototype_report["status"] == "ownTRAIN_class_blind_prototype_complete"
            and prototype_report["held_outcomes_read"] is False
            and prototype_lock["source"] == bind(prototypes.__file__), "Exact visual anchor required")
    semantic = read(checked(prototype_lock["prior"]))
    feature_ref = semantic["tasks"]["3class"]["feature_manifest"]
    feature = read(checked(feature_ref))
    require(feature["human_outcomes_read"] is False, "The visual teacher must be outcome blind")
    checked(feature["data"])
    first = output.parent / "k3_visual_direction_transfer_registration_01.json"
    first_source = output.parent / "k3_visual_direction_transfer_source_01.py"
    require(first != output and bind(first_source)["sha256"] == read(first)["source"]["sha256"],
            "The initial locked source must remain reproducible")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_teacher_transfer_scoring", source=bind(__file__),
        prototype_source=bind(prototypes.__file__), probe_source=bind(probe.__file__),
        archive_source=bind(archive.__file__), protected_source=bind(protected.__file__),
        prior_prototype=prototype_ref, prior_prototype_lock=prototype_report["registration"],
        semantic_report=prototype_lock["prior"], feature_manifest=feature_ref, feature_data=feature["data"],
        technical_history=dict(first_registration=bind(first), first_source=bind(first_source),
            first_exit_code=1, first_wall_seconds=5.7398541, scored_images_before_error=0,
            diagnostic="Float32 cosine scores centered in float32 left up to 3.73e-8 row-sum drift. "
                       "Independent replay found 1.45e-15 maximum unconstrained normal-equation residual "
                       "but up to 1.25e-8 after enforcing the registered zero-sum coefficient subspace.",
            repair="Convert the exact archived cosine scores to float64 before centering; "
                   "model, tolerance, splits, dose and guards are unchanged."),
        exact_head_sha256=protected.HEAD, ownTRAIN_signature=protected.SIGNATURE,
        prefix_s=PREFIX_SECONDS, ridge=RIDGE, dose=DOSE, static_visual_TRAIN_q95=Q95,
        training="Learn outcome-blind CLIP class centroids only in two complementary source folds. "
                 "Scale their row-centered cosine directions to the t11 evidence RMS on those sources. "
                 "Estimate one no-intercept ridge residual from the 300 ms mean causal RFF to that "
                 "teacher direction minus the matching t11 evidence direction. Feature coordinates "
                 "use TRAIN RMS and inverse square root of active width. The teacher and correction "
                 "weights use no human outcomes or CLIP features from the evaluation source fold.",
        correction="At each bin, project reference nonnegative evidence plus the signed residual "
                   "onto the nonnegative simplex of the original evidence total. Blend one tenth "
                   "of the resulting redistribution into reference evidence. Apply the exact t11 "
                   "contrast .25 and gain16/visual TRAIN q95 to both. No temporal mixing, labels, "
                   "noise, CLIP scores, human outcomes or classifier probabilities at rate inference.",
        measurement="Score a common softmax readout of the first 300 ms physical evidence on source "
                    "groups disjoint from teacher/connector learning. Train one temperature on "
                    "reference evidence per complementary fold and freeze it for both arms. "
                    "Original native omissions and ties are masked identically in both arms. "
                    "Use the original class/noise conditional comparator only for rival diagnostics.",
        promotion_guard="Rival Brier improves over reference in all three source folds and overall "
                        "over the class/noise diagnostic. Pooled choice JSD improves. Class/noise "
                        "accuracy MAE, max pooled response bias, 68/74% noise accuracy MAE, "
                        "and 92%-noise cow-to-dog frequency error do not worsen.",
        limitation="This is a conditional ownTRAIN CPU screen. The protected head was previously "
                   "learned on the outer source_0 TRAIN. Neither softmax probabilities nor estimates "
                   "are native Wang decisions. Time and confidence are unmeasured.",
        held_outcomes_allowed=False, recorded_at=prototypes.now()))


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def rates(raw):
    return (CONTRAST * raw + (1. - CONTRAST) * raw.mean(axis=-1, keepdims=True)) * HZ_FACTOR


def fit_residual(early_phi, raw_direction, clip, labels):
    ids = np.arange(len(clip))
    teacher, _ = prototypes.scores(clip, labels, ids, ids)
    direction = center(teacher.astype(np.float64))
    teacher_rms = np.sqrt(np.mean(direction ** 2))
    anchor_rms = np.sqrt(np.mean(raw_direction ** 2))
    require(teacher_rms > ATOL and anchor_rms > ATOL, "Degenerate directional scale")
    target = direction * (anchor_rms / teacher_rms) - raw_direction
    rms = np.sqrt(np.mean(early_phi ** 2, axis=0))
    active = rms > ATOL
    scale = rms[active] * np.sqrt(active.sum())
    design = early_phi[:, active] / scale
    gram = design.T @ design + RIDGE * np.eye(active.sum())
    rhs = design.T @ target
    coeff = center(solve(gram, rhs, assume_a="pos"))
    residual = float(np.max(np.abs(gram @ coeff - rhs)))
    require(np.isfinite(coeff).all() and residual < 1e-10, "Residual ridge normal equations failed")
    head = np.zeros((early_phi.shape[1], len(np.unique(labels))))
    head[active] = coeff / scale[:, None]
    return head, dict(active_features=int(active.sum()), teacher_rms=float(teacher_rms),
                      t11_direction_rms=float(anchor_rms), normal_equation_inf=residual)


def project_same_total(z, total):
    """Euclidean projection onto the original per-bin evidence simplex."""
    ranked = np.sort(z, axis=-1)[..., ::-1]
    residuals = np.cumsum(ranked, axis=-1) - total
    support_size = np.sum(ranked > residuals / np.arange(1, ranked.shape[-1] + 1), axis=-1, keepdims=True)
    support_size = np.maximum(support_size, 1)
    threshold = np.take_along_axis(residuals, support_size - 1, axis=-1) / support_size
    projection = np.maximum(z - threshold, 0.)
    return np.where(total > 0., projection, 0.)


def apply(raw, phi, head):
    total = raw.sum(axis=-1, keepdims=True)
    replacement = project_same_total(raw + phi @ head, total)
    return (1. - DOSE) * raw + DOSE * replacement


def causal_hz(raw, phi, head):
    revised = apply(raw, phi, head)
    np.testing.assert_allclose(revised.sum(-1), raw.sum(-1), rtol=1e-13, atol=ATOL)
    require((revised >= 0.).all() and np.isfinite(revised).all(), "Invalid revised evidence")
    np.testing.assert_array_equal(revised[raw.sum(-1) == 0.], 0.)
    require(np.max(np.abs(revised - raw).sum(-1) - 2. * DOSE * raw.sum(-1)) <= ATOL,
            "Registered bounded redistribution exceeded")
    hz = rates(revised)
    require(np.isfinite(hz).all() and (hz >= 0.).all() and np.max(hz) * .0001 <= 1.,
            "Stimulus rates exceed native Bernoulli domain")
    np.testing.assert_allclose(hz.sum(-1), rates(raw).sum(-1), rtol=1e-13, atol=ATOL)
    altered = phi[:4].copy()
    altered[:, 9:, :] = 0.
    np.testing.assert_array_equal(hz[:4, :9], rates(apply(raw[:4], altered, head))[:, :9])
    np.testing.assert_array_equal(rates(apply(np.zeros_like(raw[:4]), phi[:4], head)), 0.)
    return hz


def evidence_logits(hz, prefix):
    return center(np.einsum("t,itk->ik", prefix, hz)) / (HZ_FACTOR * CONTRAST)


def metrics(p, candidate, oracle, y, labels, cells, inner, native):
    pad = lambda x: np.pad(x, ((0, 0), (0, 2)))
    observed = pad(y)
    base, revised = pad(p), pad(candidate)
    omissions = native[:, 3:].sum(1) == 1.
    base[omissions] = revised[omissions] = native[omissions]
    base_diff, base_rival, wrong = probe.losses(base[None, :, :3], y[None, :, :], labels)
    cand_diff, cand_rival, _ = probe.losses(revised[None, :, :3], y[None, :, :], labels)
    _, oracle_rival, _ = probe.losses(oracle[None, :, :], y[None, :, :], labels)
    total_wrong = float(wrong.sum())
    rival_gain = ((base_rival - cand_rival) / total_wrong).sum()
    fold_gain = [float((base_rival - cand_rival)[:, inner == f].sum() / wrong[:, inner == f].sum())
                 for f in range(3)]
    summary = prototypes.choice_summary(observed, cells, dict(reference=base, candidate=revised, native_anchor=native))
    easy = np.isin(cells % len(probe.LEVELS), [0, 1])
    easy_summary = prototypes.choice_summary(observed[easy], cells[easy],
                                              dict(reference=base[easy], candidate=revised[easy]))
    focal = cells == 4
    focal_mean = {key: float(x[focal, 1].mean()) for key, x in
                  (("human", y), ("reference", base), ("candidate", revised))}
    a, b = summary["reference"], summary["candidate"]
    guards = dict(rival_all_source_folds=all(gain > 0. for gain in fold_gain),
                  rival_vs_class_noise=float(cand_rival.sum()) < float(oracle_rival.sum()),
                  pooled_choice_jsd=b["choice_jsd"] < a["choice_jsd"],
                  pooled_accuracy_mae=b["accuracy_mae"] <= a["accuracy_mae"] + ATOL,
                  pooled_response_bias=b["max_response_bias"] <= a["max_response_bias"] + ATOL,
                  easy_accuracy_mae=easy_summary["candidate"]["accuracy_mae"]
                      <= easy_summary["reference"]["accuracy_mae"] + ATOL,
                  focal_cow92_dog_error=abs(focal_mean["candidate"] - focal_mean["human"])
                      <= abs(focal_mean["reference"] - focal_mean["human"]) + ATOL)
    return dict(rival=dict(reference_Brier=float(base_rival.sum() / total_wrong),
                           candidate_Brier=float(cand_rival.sum() / total_wrong),
                           class_noise_Brier=float(oracle_rival.sum() / total_wrong),
                           gain=float(rival_gain), source_fold_gains=fold_gain),
                difficulty=dict(reference_Brier=float(base_diff.mean()), candidate_Brier=float(cand_diff.mean())),
                choice=summary, easy_choice=easy_summary, focal_cow92_dog_fraction=focal_mean,
                matching_original_omissions=int(omissions.sum()), guards=guards,
                qualifies_for_bounded_native_proposal=all(guards.values()))


def evaluate(data, clip, head, y, labels, cells, inner):
    phi, frozen, lengths = (data[key] for key in ("phi", "rates", "lengths"))
    raw = np.maximum(phi @ head, 0.)
    np.testing.assert_array_equal(rates(raw), frozen)
    prefix = protected.prefix_widths(lengths, PREFIX_SECONDS) / PREFIX_SECONDS
    require(abs(prefix.sum() - 1.) < ATOL, "Wrong registered evidence prefix")
    early_phi = np.einsum("t,itd->id", prefix, phi)
    base_logits = evidence_logits(frozen, prefix)
    target = center(np.einsum("t,itk->ik", prefix, raw))
    np.testing.assert_allclose(base_logits, target, atol=ATOL, rtol=0.)
    p, candidate, oracle = (np.empty_like(y) for _ in range(3))
    native = data["native"][:, :5]
    folds = []
    for fold in range(3):
        train, valid = np.flatnonzero(inner != fold), np.flatnonzero(inner == fold)
        residual, detail = fit_residual(early_phi[train], target[train], clip[train], labels[train])
        valid_hz = causal_hz(raw[valid], phi[valid], residual)
        candidate_logits = evidence_logits(valid_hz, prefix)
        unique_train = train[native[train, :3].sum(1) == 1.]
        beta, = prototypes.temperatures(base_logits[unique_train], y[None, unique_train])
        p[valid] = softmax(beta * base_logits[valid], axis=-1)
        candidate[valid] = softmax(beta * candidate_logits, axis=-1)
        oracle[valid] = prototypes.control(y[None], cells, train, valid)[0]
        folds.append(dict(fold=fold, train_images=len(train), validation_images=len(valid),
            readout_temperature=float(beta), peak_physical_hz=float(valid_hz.max()),
            prefix_rank_changes=int((candidate_logits.argmax(1) != base_logits[valid].argmax(1)).sum()),
            prefix_direction_rms_delta=float(np.sqrt(np.mean((candidate_logits - base_logits[valid]) ** 2))),
            **detail))
    report = metrics(p, candidate, oracle, y, labels, cells, inner, native)
    return dict(report, folds=folds)


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_teacher_transfer_scoring" and lock["source"] == bind(__file__)
            and lock["prototype_source"] == bind(prototypes.__file__) and lock["probe_source"] == bind(probe.__file__)
            and lock["archive_source"] == bind(archive.__file__) and lock["protected_source"] == bind(protected.__file__)
            and lock["held_outcomes_allowed"] is False, "Exact prospective transfer lock required")
    checked(lock["prior_prototype"])
    checked(lock["prior_prototype_lock"])
    checked(lock["semantic_report"])
    require(read(checked(lock["feature_manifest"]))["data"] == lock["feature_data"], "CLIP feature seal differs")
    start = process_time()
    with reserve(probe.WORK / "cpu_fit_slots", timeout=30):
        data = archive.load()
        _, target, labels, cells, inner, _ = probe.prepare(data, 3, 420)
        feature_data = checked(lock["feature_data"])
        with np.load(feature_data, allow_pickle=False) as payload:
            for key, src in (("indices", "ids"), ("sources", "sources"), ("labels", "labels"), ("noise", "noise")):
                np.testing.assert_array_equal(payload[key], data[src])
            clip = payload["features"]
        require(data["provenance"]["head"]["sha256"] == lock["exact_head_sha256"], "Exact t11 head differs")
        head = np.load(checked(data["provenance"]["head"]), allow_pickle=False)
        report = evaluate(data, clip, head, target, labels, cells, inner)
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_teacher_transfer_screen_complete",
        registration=bind(registration), metrics=report, images=420, original_human_observations=8400,
        held_outcomes_read=False, new_native_paths=0, model_promoted=False,
        unmeasured_endpoints=["decisionTimes", "reactionTimes", "confidence"],
        interpretation=lock["limitation"], process_seconds=process_time()-start, recorded_at=prototypes.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    lock = commands.add_parser("register")
    score = commands.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for cmd in (lock, score):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output.resolve()) if args.action == "register" else run(args.registration, args.sha256, args.output))
