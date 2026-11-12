"""Bound K4 choice fit using exact full-support paired archive responses."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from decision.synaptic_precision import SynapticCircuit
from tools import audit_goal44_k4_three_arm_gate_capacity as gate
from tools.audit_goal44_k4_deadline import bound, read, reference, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = gate.PLAN.with_name("K4_full_a1_a1p5_paired_capacity_registration_01.json")
OUT = gate.OUT.with_name("K4_full_a1_a1p5_paired_capacity_01.json")
GATE_SHA = "90f950e0544b617f7cb754817c9ef0cf545d9f73d102d74a982186df00eea689"
A1P5_SHA = "a38f4de6475042c3e11604a7a1a52cef0a8908d76a41b14d5a78110bba2c5c71"
ARMS = ("W0", "a1", "a1p5", "t6_locked_78")
SCOPES = ("full_a1", "full_a1_and_a1p5", "full_a1_and_a1p5_plus_locked_t6")
REPEATS = (1, 2)
N_GROUP = 28
N_PARTICIPANTS = 20
BASE = 64
WEIGHTS = tuple(BASE ** i for i in range(4))
SCHEMA = "goal45_K4_full_paired_archive_capacity_v1"


def design():
    gate_report = reference(gate.OUT)
    old = read(bound(gate_report, GATE_SHA))
    locked = read(bound(old["registration"]))
    a = read(bound(read(bound(locked["prior_t5"]))["registration"]))
    review = read(bound(a["t5_review"]))
    a1p5 = review["union_endpoints"]["a1p5"]
    bound(a1p5, A1P5_SHA)
    condition = review["union"]["conditions"]["a1p5"]
    require(old["status"] == "verified_exact_optimistic_capacity" and old["ownTRAIN_images"] == 560
            and old["gate_images"] == 78 and not old["outer_held_outcomes_read"]
            and review["union"]["paired_case_streams"] and condition["native_repeats_per_image"] == 3
            and condition["noisy_images"] == 720 and condition["actual_native_paths"] == 2160
            and a["t5_a1_endpoints"] == review["union_endpoints"]["a1"],
            "Exact full paired a1/a1p5 and previously locked t6 support required")
    return dict(schema=SCHEMA, status="locked_before_new_combinatorial_scores",
                source=reference(Path(__file__)), prior_gate=gate_report,
                helper_sources=[reference(Path(m.__file__)) for m in
                                (gate, gate.archived, gate.capacity, gate.t5, gate.policy, gate.paired)],
                protocol=a["protocol"], a1=a["t5_a1_endpoints"], a1p5=a1p5, repeats=list(REPEATS),
                image_count=560, arm_support={"W0": 560, "a1": 560, "a1p5": 560, "t6_locked_78": 78},
                scopes=list(SCOPES), primary=gate.policy.PRIMARY, fallback=gate.policy.FALLBACK,
                method="Use one archived arm per image, shared across both measured repeats. Replay the exact "
                       "10 Hz late-only fallback for every protected 20 Hz primary timeout. Preserve each "
                       "W0-correct easy decision and W0's zero ties/timeouts path by path. Deduplicate ordered "
                       "response pairs, then retain each exactly reachable pooled class/noise histogram via "
                       "integer dynamic programming. No substitute responses or new native paths.",
                frontier="Combine cells by integer absolute accuracy discrepancy with minimum attainable JSD "
                         "at each discrepancy. Report both separate minima and whether one common witness "
                         "reaches both original ownTRAIN human-human margins. Pooled bias and aggregate "
                         "nonworsening per repeat/source are relaxed for this optimistic certificate. "
                         "Re-evaluate representative witnesses using all original and source-by-repeat guards. "
                         "A negative relaxed result excludes every more protected subset.",
                scope="Capacity of observed archived trajectories, not a fitted or deployable routing rule. "
                      "Only previously aggregated original source_0 ownTRAIN targets. No raw human or held "
                      "outcomes, no time, confidence or no-image scoring, no recurrence-OFF trajectories.")


def recover(locked):
    old = read(bound(locked["prior_gate"]))
    previous = read(bound(old["registration"]))
    t5_report = read(bound(previous["prior_t5"]))
    t6_report = read(bound(previous["prior_t6"]))
    a, b = [read(bound(report["registration"])) for report in (t5_report, t6_report)]
    cues, data = gate.capacity.load_aligned(read(bound(a["capacity_lock"])))
    cue = cues["normalized_gap"]
    chosen = np.isfinite(cue) & (cue <= a["gate_cutoff"])
    fold = read(bound(locked["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    own = set(fold["train_ids"])
    require(fold["train_signature"] == gate.policy.TRAIN_SIGNATURE and fold["train_rows"] == 11200
            and not own & set(fold["validation_ids"]) and chosen.sum() == 78,
            "Wrong original partition or fixed t6 support")
    original = gate.paired.protected_rows(a, own)
    measured = [{key: row for key, row in gate.archived.endpoint_rows(locked[name], own).items()
                 if key[1] in REPEATS} for name in ("a1", "a1p5")]
    require(all(arm.keys() == original.keys() for arm in measured) and len(original) == 1120,
            "Matched repeat census differs")
    ids = sorted(i for i, r in original if r == REPEATS[0])
    keys = {(ids[j], r) for j in np.flatnonzero(chosen) for r in REPEATS}
    native_t6, proof = gate.measured_t6(b, t6_report, original, keys)
    inventories = gate.t5.inventories(a["w0_inventories"] + a["t5_inventories"])
    cache, fallbacks = {}, []
    responses = np.empty((len(ARMS), 2, len(ids)), dtype=int)
    for q, r in enumerate(REPEATS):
        for field, raw in (("labels", "label"), ("noise", "noise_level"), ("sources", "source_id")):
            np.testing.assert_array_equal(data[field], [original[i, r][raw] for i in ids])
        for j, i in enumerate(ids):
            key = i, r
            old = original[key]
            options = [old, *(arm[key] for arm in measured)]
            for arm, scale in zip(options[1:], (1., 1.5), strict=True):
                require(all(old[k] == arm[k] for k in gate.policy.PHYSICAL_FIELDS)
                        and arm["setting"]["mapping_sha256"] == gate.t5.MAPPING
                        and arm["setting"]["circuit"] == SynapticCircuit(sensory_event_scale=scale).to_dict(),
                        "Measured full archive does not share stimulus, stream, mapping or registered circuit")
            for k, row in enumerate(options):
                choice = gate.archived.outcome(row)
                if choice == gate.policy.TIMEOUT:
                    choice, raw_proof = gate.t5.replay(row, inventories, cache)
                    fallbacks.append(dict(image_index=i, repeat=r, arm=ARMS[k], result=choice, raw=raw_proof))
                responses[k, q, j] = choice
            responses[3, q, j] = native_t6[key]["choice"] if chosen[j] else responses[0, q, j]
    require(np.all((responses >= 0) & (responses <= gate.policy.TIMEOUT))
            and np.all(responses[0] < gate.policy.TIE), "W0 must have zero ties/omissions for exact local pruning")
    gated_a1 = np.where(chosen, responses[1], responses[0])
    gate.validate_prior(gate.review(data, responses[0], gated_a1), t5_report)
    gate.validate_prior(gate.review(data, responses[0], responses[3]), t6_report)
    return ids, data, responses, dict(archived_primary_timeouts_replayed=fallbacks,
                                     fallback_raw_batches_replayed=len(cache), verified_t6_runs=proof)


def allowed_options(data, responses, n_arms):
    all_options, exclusions = [], Counter()
    for j, (label, noise) in enumerate(zip(data["labels"], data["noise"], strict=True)):
        pairs = {}
        for arm in range(n_arms):
            pair = tuple(int(x) for x in responses[arm, :, j])
            pairs.setdefault(pair, arm)
        keep = []
        for pair, arm in pairs.items():
            if any(x >= gate.policy.TIE for x in pair):
                exclusions["ties_or_timeouts"] += 1
            elif noise <= .74 and any(w0 == label and choice != label
                                       for w0, choice in zip(responses[0, :, j], pair, strict=True)):
                exclusions["loses_W0_correct_easy"] += 1
            else:
                keep.append((arm, pair))
        require(keep and keep[0][0] == 0, "W0 must remain reachable")
        all_options.append(keep)
    return all_options, dict(exclusions)


def reachable_histograms(options):
    """Encode four pooled response counts and retain one exact route per reachable count vector."""
    states = {0: 0}
    for image, choices in enumerate(options):
        additions = [(WEIGHTS[a] + WEIGHTS[b], arm << (2 * image)) for arm, (a, b) in choices]
        states = {key + add: route | branch for add, branch in reversed(additions) for key, route in states.items()}
    return states


def cell_frontier(options, human_counts, true_class):
    states = reachable_histograms(options)
    total = 2 * len(options)
    trials = N_PARTICIPANTS * len(options)
    require(total < BASE and sum(human_counts) == trials, "Exact cell count encoding or human denominator differs")
    human = human_counts / trials
    frontier = {}
    for code, route in states.items():
        counts = [code // weight % BASE for weight in WEIGHTS]
        require(sum(counts) == total, "Encoded histogram count changed")
        model = [x / total for x in counts] + [0., 0.]
        error = abs(counts[true_class] * (N_PARTICIPANTS // 2) - int(human_counts[true_class]))
        jsd = gate.archived.jsd(human, model)
        if error not in frontier or jsd < frontier[error][0]:
            frontier[error] = jsd, route
    return frontier, len(states)


def combine_cells(cells):
    """Min-plus convolution preserves exact feasibility of a common accuracy and JSD target."""
    totals = np.array([0.])
    history = []
    for frontier in cells:
        values = np.full(len(totals) + max(frontier), np.inf)
        back = np.full(len(values), -1, dtype=int)
        for acc, (jsd, _) in sorted(frontier.items()):
            candidate = totals + jsd
            view = slice(acc, acc + len(totals))
            improves = candidate < values[view]
            values[view][improves] = candidate[improves]
            back[view][improves] = acc
        history.append(back)
        totals = values
    return totals, history


def reconstruct(acc, history, frontiers, indexes, ids, data, options, responses, expected):
    baseline = responses[0]
    candidate = baseline.copy()
    changes = {}
    remaining = acc
    for back, frontier, rows in reversed(list(zip(history, frontiers, indexes, strict=True))):
        cost = int(back[remaining])
        require(cost in frontier, "Invalid global witness traceback")
        _, route = frontier[cost]
        for i, j in enumerate(rows):
            arm = route >> (2 * i) & 3
            pair = tuple(int(x) for x in responses[arm, :, j])
            require((arm, pair) in options[j], "Witness uses an inadmissible observed pair")
            candidate[:, j] = pair
            if arm:
                changes[str(ids[j])] = ARMS[arm]
        remaining -= cost
    require(remaining == 0, "Global witness did not account for its full accuracy cost")
    result = gate.review(data, baseline, candidate)
    pooled = result["pooled"]["candidate"]
    np.testing.assert_allclose([pooled["choice_jsd"], pooled["accuracy_mae"]], expected, rtol=0., atol=1.e-12)
    return dict(oracle_routes=changes, scores=result, original_aggregate_guards_pass=gate.original_pass(result),
                strengthened_source_by_repeat_guards_pass=gate.stronger_pass(result))


def audit_scope(ids, data, responses, n_arms, previous_options=None):
    options, exclusions = allowed_options(data, responses, n_arms)
    frontiers, indexes, cell_stats = [], [], []
    for noise, label in gate.policy.GROUPS:
        rows = np.flatnonzero((data["labels"] == label) & (data["noise"] == noise))
        require(len(rows) == N_GROUP, "Original equal class/noise cell size changed")
        human = N_PARTICIPANTS * data["target"][rows].sum(0)
        human_counts = np.rint(human).astype(int)
        np.testing.assert_allclose(human, human_counts, rtol=0., atol=1.e-10)
        frontier, states = cell_frontier([options[j] for j in rows], human_counts, label)
        frontiers.append(frontier)
        indexes.append(rows)
        cell_stats.append(dict(label=label, noise=noise, exact_pooled_histograms=states,
                               accuracy_frontier_size=len(frontier)))
    jsd_sum, back = combine_cells(frontiers)
    reachable = np.flatnonzero(np.isfinite(jsd_sum))
    jsd = jsd_sum / len(indexes)
    acc = np.arange(len(jsd)) / (len(indexes) * N_GROUP * N_PARTICIPANTS)
    margins = {k: float(data["margins"][h]) for k, h in zip(gate.METRICS, ("choice_jsd", "accuracy"), strict=True)}
    below_acc = reachable[acc[reachable] <= margins["accuracy_mae"] + gate.policy.TOLERANCE]
    best_jsd = int(reachable[np.argmin(jsd[reachable])])
    best_acc = int(reachable[0])
    best_constrained = int(below_acc[np.argmin(jsd[below_acc])]) if len(below_acc) else None
    best_joint = int(reachable[np.argmin(jsd[reachable] / margins["choice_jsd"]
                                        + acc[reachable] / margins["accuracy_mae"])])
    witnesses = {}
    for name, i in (("minimum_jsd", best_jsd), ("minimum_accuracy_mae", best_acc),
                    ("minimum_jsd_at_accuracy_margin", best_constrained), ("minimum_normalized_sum", best_joint)):
        if i is not None:
            witnesses[name] = reconstruct(i, back, frontiers, indexes, ids, data, options, responses, [jsd[i], acc[i]])
    changed = sum(len(x) > 1 for x in options)
    extra = (sum({pair for _, pair in x} > {pair for _, pair in y}
                 for x, y in zip(options, previous_options, strict=True)) if previous_options is not None else None)
    return dict(arm_count=n_arms, exact_pooled_histogram_dp=True, response_changing_images=changed,
                images_gaining_distinct_protected_pairs_vs_preceding_scope=extra, local_pair_exclusions=exclusions,
                cells=cell_stats, reachable_integer_accuracy_discrepancies=len(reachable),
                independently_minimal={"choice_jsd": float(jsd[best_jsd]), "accuracy_mae": float(acc[best_acc])},
                minimum_jsd_at_accuracy_margin=None if best_constrained is None else float(jsd[best_constrained]),
                reaches_both_margins_in_one_relaxed_witness=(best_constrained is not None
                    and jsd[best_constrained] <= margins["choice_jsd"] + gate.policy.TOLERANCE),
                margins=margins, witnesses=witnesses), options


def verify_dp():
    choices = [[(0, (0, 1)), (1, (1, 1))], [(0, (0, 3)), (2, (2, 2))], [(0, (1, 2)), (3, (0, 0))]]
    exhaustive = set()
    for candidate in product(*choices):
        exhaustive.add(sum(WEIGHTS[a] + WEIGHTS[b] for _, (a, b) in candidate))
    actual = reachable_histograms(choices)
    require(set(actual) == exhaustive, "Small exact paired histogram enumeration differs")
    for key, route in actual.items():
        selected = [dict(opt)[route >> (2 * i) & 3] for i, opt in enumerate(choices)]
        require(key == sum(WEIGHTS[a] + WEIGHTS[b] for a, b in selected), "Small route replay differs")
    local = [{0: (.5, 0), 3: (.1, 0)}, {1: (.4, 0), 4: (.2, 0)}, {0: (.3, 0), 5: (.2, 0)}]
    totals, _ = combine_cells(local)
    for i in np.flatnonzero(np.isfinite(totals)):
        want = min(sum(v[0] for _, v in path) for path in product(*(tuple(d.items()) for d in local))
                   if sum(k for k, _ in path) == i)
        require(abs(totals[i] - want) <= 1e-12, "Small min-plus enumeration differs")


def run(digest):
    wall, cpu = perf_counter(), process_time()
    reg = reference(PLAN)
    locked = read(bound(reg, digest))
    require(not OUT.exists() and {k: v for k, v in locked.items() if k != "recorded_at"} == design(),
            "Exact preregistration and fresh output required")
    verify_dp()
    ids, data, responses, proof = recover(locked)
    scopes, options = {}, None
    for n, name in enumerate(SCOPES, start=2):
        scopes[name], options = audit_scope(ids, data, responses, n, options)
    report = save_new(OUT, dict(schema=SCHEMA + "_result", status="verified_exact_optimistic_pooled_capacity",
        registration=reg, scopes=scopes, raw_provenance=proof, native_path_counts=[1120, 1120, 1120, 156],
        W0=gate.review(data, responses[0], responses[0]), ownTRAIN_images=560, ownTRAIN_observations=11200,
        outer_held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0,
        independent_small_enumeration_passed=True, aggregate_guards_relaxed_for_bound=True,
        deployable_fit=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall, recorded_at=now()))
    return dict(report=report, scopes={k: {f: v[f] for f in ("response_changing_images",
                "images_gaining_distinct_protected_pairs_vs_preceding_scope", "independently_minimal",
                "minimum_jsd_at_accuracy_margin", "reaches_both_margins_in_one_relaxed_witness")}
                for k, v in scopes.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256", required=True)
    args = cli.parse_args()
    print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))

