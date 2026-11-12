"""Enumerate optimistic ownTRAIN K4 routing capacity with three actually paired arms."""

from argparse import ArgumentParser
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit
from tools import audit_goal37_k4_omission_bound as archived
from tools import audit_goal44_k4_deadline as policy
from tools import audit_goal44_k4_t5_fixed_gate as t5
from tools import audit_goal44_k4_t6_first_bin_capacity as capacity
from tools import score_goal44_k4_t6_paired_repeat as paired
from tools.audit_goal44_k4_deadline import bound, read, reference, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = t5.OUT.with_name("K4_three_arm_paired_capacity_registration_01.json")
OUT = t5.OUT.with_name("K4_three_arm_paired_capacity_01.json")
T6_ROOT = policy.WORK / "kaggle_parallel_vision/goal44-k4-t6-paired-20261112t095320z"
T5_SHA = "bfa1fe1c6ff55d6856c21dd3469c28fe361fb9a8c744042b07af7c02acae0b3b"
T6_SHA = "f62749e8ade87f0934c663c90385d05dd2de3018f6970f350a5f764bc8949061"
ARMS = ("W0", "t5", "t6")
REPEATS = (1, 2)
METRICS = ("choice_jsd", "accuracy_mae")
MAX_STATES = 20_000
SCHEMA = "goal44_K4_three_arm_paired_capacity_v1"


def design():
    t5_ref, t6_ref = reference(t5.OUT), reference(T6_ROOT / paired.RESULT)
    old_t5, old_t6 = read(bound(t5_ref, T5_SHA)), read(bound(t6_ref, T6_SHA))
    require(old_t5["status"] == "verified_archived_same_gate_weaker_transfer"
            and old_t6["status"] == "verified_paired_ownTRAIN_native"
            and old_t5["same_gate_images"] == 78 and old_t6["new_actual_paths"] == 156
            and old_t6["original_human_observations"] == 11200
            and not any(row["held_outcomes_read"] for row in (old_t5, old_t6)),
            "Exact verified paired ownTRAIN arms are required")
    a, b = [read(bound(row["registration"])) for row in (old_t5, old_t6)]
    require(a["protocol"] == b["protocol"] and a["protected"] == b["protected"]
            and a["gate_report"] == b["gate"] and a["repeats"] == b["repeats"] == list(REPEATS)
            and a["primary"] == b["primary"] == policy.PRIMARY
            and a["fallback"] == b["fallback"] == policy.FALLBACK,
            "Prior native comparisons use different gate, pairing, or policy")
    return dict(schema=SCHEMA, status="locked_before_combinatorial_scoring",
                source=reference(Path(__file__)),
                helpers=[reference(Path(m.__file__)) for m in (archived, policy, t5, capacity, capacity.old, paired)],
                arms=list(ARMS), repeats=list(REPEATS), images=560, gate_images=78,
                prior_t5=t5_ref, prior_t6=t6_ref, protocol=a["protocol"], cutoff=a["gate_cutoff"],
                rule="All 560 source_0 ownTRAIN images per repeat. Outside the same fixed 78 images keep W0. "
                     "Inside choose an arm per image and retain that exact arm across both native repeats. "
                     "After raw replay deduplicate identical ordered choice pairs per image. Never mix repeats, "
                     "create paths, invent responses or choose across source groups using an outer-held target.",
                protection="Apply the original guard on pooled, each repeat and each pooled source group. "
                           "JSD and accuracy MAE must both improve strictly pooled. "
                           "Also test the strengthened simultaneous guard across every source group by repeat. "
                           "No loss of any W0-correct easy repeat, worse bias, ties or omissions in guarded scopes.",
                proof="Exclude locally any pair that loses an originally correct easy path or introduces a tie or "
                      "timeout only after verifying W0 has zero ties and timeouts. Count all remaining patterns "
                      "exactly within the registered ceiling. If above the ceiling, return only an unresolved bound "
                      "and an exact W0 witness. Rank each witness on equal error scaled by the original ownTRAIN "
                      "human–human margins, breaking exact ties by fewer changed images then arm order. "
                      "Independently replay representative witnesses with original scorer.",
                scope="This oracle sees ownTRAIN targets and outcomes for all available arms. "
                      "Diagnostic capacity only, no deployable rule or held evaluation. "
                      "Time, confidence, no-image baseline and human-fit acceptance are unscored.",
                enumeration_ceiling=MAX_STATES, held_outcomes_read=False, new_native_paths=0)


def measured_t6(lock, result, original, chosen_keys):
    prep = read(bound(lock["preparation"]))
    terminal = read(bound(result["terminal_deployment"]))
    official = read(bound(result["official"]))
    jobs = read(bound(lock["jobs"]))["jobs"]
    require(terminal["run_id"] == prep["run_id"] and official["status"] == "verified"
            and official["jobs_manifest_sha256"] == lock["jobs"]["sha256"]
            and {job["native_plan"]["repeat"] for job in jobs} == set(REPEATS) and len(jobs) == 2,
            "Exact terminal paired deployment required")
    by_ref = {job["ref"]: job for job in official["jobs"]}
    generated, proofs = {}, []
    for job in jobs:
        paths, proof = paired.new_paths(T6_ROOT, job, terminal["jobs"][job["job"]],
                                        by_ref[job["kernel_slug"]], prep)
        require(not paths.keys() & generated.keys(), "Duplicate t6 native paths")
        generated.update(paths)
        proofs.append(proof)
    pairs = read(bound(lock["local_pairs"]))["pairs"]
    expected = {(v["index"], v["repeat"]): v for v in pairs}
    require(len(pairs) == len(expected) == 156 and expected.keys() == generated.keys() == chosen_keys,
            "The two transfer arms must cover the same original images and repeats")
    for key, spec in expected.items():
        old, new = original[key]["physical_native_path"], generated[key]["physical"]
        require(old == spec["baseline"] and new["version"] == old["version"] == 1
                and all(new[k] == spec["candidate"][k] for k in ("seed", "slot", "batch"))
                and spec["candidate"]["repeat"] == key[1] and new["slot"] == old["slot"],
                "t6 seed, slot, repeat or archive identity changed")
    return generated, proofs


def extract(a, b, t6_report):
    cues, data = capacity.load_aligned(read(bound(a["capacity_lock"])))
    cue = cues["normalized_gap"]
    chosen = np.isfinite(cue) & (cue <= a["gate_cutoff"])
    require(chosen.sum() == 78, "Locked gate support changed")
    fold = read(bound(a["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    own = set(fold["train_ids"])
    require(fold["train_signature"] == policy.TRAIN_SIGNATURE and fold["train_rows"] == 11200
            and not own & set(fold["validation_ids"]), "Wrong ownTRAIN partition")
    original = paired.protected_rows(a, own)
    old_t5 = {key: row for key, row in archived.endpoint_rows(a["t5_a1_endpoints"], own).items()
              if key[1] in REPEATS}
    require(original.keys() == old_t5.keys() and len(original) == 1120, "Incomplete original/t5 repeat census")
    ids = sorted(i for i, repeat in original if repeat == REPEATS[0])
    chosen_keys = {(ids[j], r) for j in np.flatnonzero(chosen) for r in REPEATS}
    native_t6, proofs = measured_t6(b, t6_report, original, chosen_keys)
    for key, old in original.items():
        new = old_t5[key]
        require(all(new[k] == old[k] for k in policy.PHYSICAL_FIELDS)
                and new["setting"]["mapping_sha256"] == t5.MAPPING
                and new["setting"]["circuit"] == SynapticCircuit().to_dict()
                and old["setting"]["circuit"] == ExtendedCircuit().to_dict(),
                "t5 native mapping, circuit or physical stream changed")
    for field, k in (("labels", "label"), ("noise", "noise_level"), ("sources", "source_id")):
        for r in REPEATS:
            np.testing.assert_array_equal(data[field], [original[i, r][k] for i in ids])
    invs = t5.inventories(a["w0_inventories"] + a["t5_inventories"])
    cache = {}
    responses = np.empty((len(ARMS), len(REPEATS), len(ids)), dtype=int)
    for q, r in enumerate(REPEATS):
        for j, i in enumerate(ids):
            key = i, r
            base = archived.outcome(original[key])
            if base == policy.TIMEOUT:
                base, _ = t5.replay(original[key], invs, cache)
            if chosen[j]:
                weaker, _ = t5.replay(old_t5[key], invs, cache)
                stronger = native_t6[key]["choice"]
            else:
                weaker = stronger = base
            responses[:, q, j] = base, weaker, stronger
    require(np.all((responses >= 0) & (responses <= policy.TIMEOUT)), "Invalid native outcome state")
    require(np.all(responses[0] < policy.TIE), "Zero reference ties and omissions required for local pruning")
    return ids, chosen, data, responses, dict(t5_replayed_batches=len(cache), t6_verified_runs=proofs)


def review(data, reference_response, response):
    def check(m, q):
        baseline, candidate = reference_response[q], response[q]
        repeats = len(baseline)
        return capacity.old.check(np.tile(m, repeats), np.tile(data["labels"], repeats),
                                  np.tile(data["noise"], repeats), np.tile(data["target"], (repeats, 1)),
                                  baseline.ravel(), candidate.ravel())

    full = np.ones(len(data["labels"]), dtype=bool)
    masks = {str(g): data["groups"] == g for g in sorted(set(data["groups"]))}
    return dict(pooled=check(full, slice(None)),
                per_repeat={str(r): check(full, slice(q, q + 1)) for q, r in enumerate(REPEATS)},
                pooled_group={g: check(m, slice(None)) for g, m in masks.items()},
                group_by_repeat={str(r): {g: check(m, slice(q, q + 1)) for g, m in masks.items()}
                                 for q, r in enumerate(REPEATS)})


def validate_prior(actual, prior):
    def replay(left, right):
        require(left.keys() == right.keys(), "Prior metric scope differs")
        for k, v in left.items():
            if isinstance(v, dict):
                replay(v, right[k])
            elif isinstance(v, float):
                require(abs(v - right[k]) <= policy.TOLERANCE, "Archived choice metric failed independent replay")
            else:
                require(v == right[k], "Archived choice protection failed independent replay")
    for k, value in actual.items():
        replay(value, prior[k])


def options_by_image(chosen, data, responses):
    options, eligible, exclusions = [], [], []
    for j in np.flatnonzero(chosen):
        by_pair = {}
        for a in range(len(ARMS)):
            pair = tuple(int(v) for v in responses[a, :, j])
            by_pair.setdefault(pair, []).append(a)
        options.append(len(by_pair))
        keep = []
        for pair, aliases in by_pair.items():
            arr = np.asarray(pair)
            reasons = []
            if data["noise"][j] <= .74 and np.any((responses[0, :, j] == data["labels"][j])
                                                  & (arr != data["labels"][j])):
                reasons.append("loses_W0_correct_easy")
            if np.any(arr == policy.TIE):
                reasons.append("introduces_tie")
            if np.any(arr == policy.TIMEOUT):
                reasons.append("introduces_timeout")
            if reasons:
                exclusions.append((int(j), tuple(aliases), reasons))
            else:
                keep.append((aliases[0], pair))
        if len(keep) > 1:
            eligible.append((int(j), keep))
    return options, eligible, exclusions


def original_pass(view):
    return all(x["all_choice_guards"] for x in
               (view["pooled"], *view["per_repeat"].values(), *view["pooled_group"].values()))


def stronger_pass(view):
    return original_pass(view) and all(x["all_choice_guards"] for group in view["group_by_repeat"].values()
                                       for x in group.values())


def enumerate_capacity(ids, chosen, data, responses):
    options, eligible, exclusions = options_by_image(chosen, data, responses)
    ceiling = prod(len(allowed) for _, allowed in eligible)
    baseline = responses[0]
    reference_view = review(data, baseline, baseline)
    margin = {k: float(data["margins"][key]) for k, key in zip(METRICS, ("choice_jsd", "accuracy"), strict=True)}
    require(all(v > 0 for v in margin.values()), "Original positive ownTRAIN margins required")
    counts = {"original_nonworse": 0, "original_strict": 0, "original_strict_within_both_margins": 0,
              "stronger_nonworse": 0, "stronger_strict": 0, "stronger_strict_within_both_margins": 0}
    best = {}
    scored = 0
    all_patterns = product(*(opt for _, opt in eligible)) if ceiling <= MAX_STATES else [()]
    for pattern in all_patterns:
        candidate = baseline.copy()
        changed = {}
        arm_order = []
        for (j, _), (arm, pair) in zip(eligible, pattern):
            candidate[:, j] = pair
            arm_order.append(arm)
            if arm:
                changed[str(ids[j])] = ARMS[arm]
        view = review(data, baseline, candidate)
        scored += 1
        pooled = view["pooled"]
        candidate_metrics = pooled["candidate"]
        strict = capacity.both_improve(pooled)
        both_margins = all(candidate_metrics[k] <= margin[k] + policy.TOLERANCE for k in METRICS)
        key = (sum(candidate_metrics[k] / margin[k] for k in METRICS), len(changed), tuple(arm_order))
        for name, accepted in (("original", original_pass(view)), ("stronger", stronger_pass(view))):
            if not accepted:
                continue
            counts[name + "_nonworse"] += 1
            counts[name + "_strict"] += int(strict)
            counts[name + "_strict_within_both_margins"] += int(strict and both_margins)
            if name not in best or key < best[name][0]:
                best[name] = key, changed, view, strict, both_margins

    witnesses = {}
    image_index = {i: j for j, i in enumerate(ids)}
    for name, (key, changed, view, strict, both_margins) in best.items():
        rebuilt = baseline.copy()
        for i, arm in changed.items():
            j = image_index[int(i)]
            require(chosen[j], "Witness changes an image outside gate")
            rebuilt[:, j] = responses[ARMS.index(arm), :, j]
        validate_prior(review(data, baseline, rebuilt), view)
        witnesses[name] = dict(local_oracle_image_arms=changed, unchanged_images=len(ids) - len(changed),
                               normalized_two_endpoint_sum=key[0], strict_both=strict,
                               within_both_margins=both_margins, scores=view)
    return dict(exact=ceiling <= MAX_STATES, distinct_unpruned_patterns=prod(options),
                distinct_after_exact_local_pruning=ceiling, patterns_scored=scored, pass_counts=counts,
                response_changing_images_before_protection=sum(n > 1 for n in options),
                response_changing_images_after_protection=len(eligible),
                exclusions=[dict(image_index=ids[j], aliased_arms=[ARMS[a] for a in aliases], reasons=reasons)
                            for j, aliases, reasons in exclusions],
                human_human_margins=margin, reference=reference_view, best_verified_witnesses=witnesses)


def run(digest):
    wall, cpu = perf_counter(), process_time()
    reg = reference(PLAN)
    lock = read(bound(reg, digest))
    require(not OUT.exists() and {k: v for k, v in lock.items() if k != "recorded_at"} == design(),
            "Exact locked design and fresh output required")
    old_t5, old_t6 = [read(bound(lock[name])) for name in ("prior_t5", "prior_t6")]
    a, b = [read(bound(row["registration"])) for row in (old_t5, old_t6)]
    ids, chosen, data, responses, proof = extract(a, b, old_t6)
    for q, previous in enumerate((old_t5, old_t6), start=1):
        validate_prior(review(data, responses[0], responses[q]), previous)
        require({str(r): int(np.count_nonzero(responses[q, j] != responses[0, j]))
                 for j, r in enumerate(REPEATS)} == previous["changed_per_repeat"],
                "Archived response change counts differ")
    capacity_result = enumerate_capacity(ids, chosen, data, responses)
    report = save_new(OUT, dict(schema=SCHEMA + "_result",
        status="verified_exact_optimistic_capacity" if capacity_result["exact"] else "bounded_unresolved_capacity",
        registration=reg, replay=proof, ownTRAIN_images=len(ids), gate_images=int(chosen.sum()),
        ownTRAIN_observations=11200, verified_native_path_counts={"W0": 1120, "t5": 156, "t6": 156},
        original_source_groups=3, capacity=capacity_result,
        outer_held_outcomes_read=False, raw_human_rows_read=False, deployable_rule_fit=False,
        time_confidence_no_image_scored=False, new_native_paths=0, goal_complete=False,
        actual_process_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall, recorded_at=now()))
    return dict(report=report, exact=capacity_result["exact"], count=capacity_result["patterns_scored"],
                pass_counts=capacity_result["pass_counts"],
                best={k: {f: v[f] for f in ("strict_both", "within_both_margins", "normalized_two_endpoint_sum")}
                      for k, v in capacity_result["best_verified_witnesses"].items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256", required=True)
    args = cli.parse_args()
    print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))

