"""Measure the sensory feasibility of a shared, causal Cup/Pear routing rule."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from tools import prepare_goal47_regional_rates as locked
from tools import probe_goal47_paired_noise_rivals as discovery
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now


TASK = "4class"
CUE_TICKS = 1000
SWAP_TICKS = 5000
CLOCKS = (5000, 6000)
TOL = 1e-9
PLAN = discovery.OUT / "k4_causal_rival_routing_registration_01.json"
REPORT = discovery.OUT / "k4_causal_rival_routing_01.json"
SCHEMA = "goal47_k4_causal_rival_routing_v1"


def registration():
    record = locked.read(discovery.CLOSURE)["k4_rival_swap_duration"]
    review = locked.read(locked.checked(record["independent_integer_readout"]))
    locked.require(review["status"] == "independent_count_replay_passed", "Verified native duration required")
    return dict(
        schema=SCHEMA, status="locked_before_loading_discovery_rates", source=locked.bind(__file__),
        panel=discovery.PANEL, discovery_grouping=locked.bind(discovery.DISCOVERY_PATHS[TASK]),
        native_duration_review=record["independent_integer_readout"], task=TASK,
        design=dict(
            scope="Original source_0: 320 discovery images, all five masks per source, excludes locked screen, "
                  "confirmation and outer-held sources. Do not open human response rows.",
            cue="Use only the first three original physical bins (100 ms after sensory onset). Require "
                "a strict global dose leader in the Cup/Pear pair. Score is absolute difference of their "
                "early doses divided by the sum across all four options. Swap if score <= a common threshold.",
            routing="If triggered, exchange the two original rate programs for the following 500 ms. The two "
                    "other options and total commanded Hz stay fixed. True class, noise, source and later evidence "
                    "do not enter the cue. Neither silent input nor a tied cue triggers an exchange.",
            objective="Enumerate each distinct threshold and a never-swap control. At 500 and 600 ms, require "
                      "no aggregate loss of strictly true sensory leaders at either original easy level .68 and .74. "
                      "Report reciprocal gains at .92, including a relaxation to any random mixture of common "
                      "thresholds. The LP maximizes the smaller expected gain across both directions and clocks.",
            interpretation="An optimistic within-discovery sensory-rank calculation, not a parameter selection or "
                           "estimate of Wang decisions. Delay is prospective and distinct from the label-informed "
                           "onset exchange. A negative result only limits this ambiguity score and exchange family.",
        ),
    )


def widths(edges, start, stop):
    return np.maximum(0, np.minimum(stop, edges[1:]) - np.maximum(start, edges[:-1]))


def strict_leader(dose):
    sorted_dose = np.sort(dose, axis=-1)
    return np.where(sorted_dose[..., -1] - sorted_dose[..., -2] > TOL, dose.argmax(axis=-1), -1)


def cue(hz, ticks):
    start = ticks[0]
    weights = widths(ticks, start, start + CUE_TICKS)
    locked.require(weights.sum() == CUE_TICKS and np.count_nonzero(weights) == 3 and ticks[3] == start+CUE_TICKS,
                   "Early cue must finish before the first altered bin")
    early = weights @ hz
    eligible = np.isin(strict_leader(early), (2, 3))
    score = np.divide(np.abs(early[:, 2] - early[:, 3]), early.sum(axis=1),
                      out=np.zeros(len(hz)), where=eligible)
    return eligible, score


def analyze(hz, ticks, labels, noise, groups):
    start = ticks[0]
    begin, stop = start + CUE_TICKS, start + CUE_TICKS + SWAP_TICKS
    locked.require(ticks[-1] >= stop, "Proposed routing extends outside the sensory window")
    eligible, score = cue(hz, ticks)
    np.testing.assert_array_equal(cue(hz * (ticks[:-1] < begin)[None, :, None], ticks)[0], eligible)
    np.testing.assert_array_equal(cue(hz * (ticks[:-1] < begin)[None, :, None], ticks)[1], score)
    locked.require(not cue(np.zeros_like(hz[:1]), ticks)[0].any(), "Blank input falsely triggers routing")
    thresholds = np.concatenate(([-1.], np.unique(score[eligible])))
    treated = eligible & (score <= thresholds[:, None])
    swapped = hz[..., [0, 1, 3, 2]]
    np.testing.assert_array_equal(hz[..., :2], swapped[..., :2])
    np.testing.assert_array_equal(hz[..., 2] + hz[..., 3], swapped[..., 2] + swapped[..., 3])
    easy, focal, details = [], [], {}
    for clock in CLOCKS:
        end = start + clock
        dose = widths(ticks, start, end) @ hz
        changed = widths(ticks, begin, min(end, stop)) @ (swapped - hz)
        reference = strict_leader(dose)
        all_swapped = strict_leader(dose + changed)
        predicted = np.where(treated, all_swapped, reference)
        # Rebuild the accumulated input with the unchanged and swapped intervals separately.
        original_ticks = widths(ticks, start, begin) + widths(ticks, stop, end)
        direct = original_ticks @ hz + widths(ticks, begin, min(end, stop)) @ swapped
        np.testing.assert_allclose(direct, dose + changed, atol=1e-9, rtol=2e-15)
        for level in (.68, .74):
            cell = noise == level
            delta = (predicted[:, cell] == labels[cell]).sum(axis=1) - (reference[cell] == labels[cell]).sum()
            easy.append(delta)
            details[f"{clock//10}ms_easy_{level}"] = dict(count=int(cell.sum()), baseline=int((reference[cell] == labels[cell]).sum()),
                susceptible_true_leaders=int((cell & eligible & (reference == labels) & (all_swapped != labels)).sum()))
        for actual, rival in ((2, 3), (3, 2)):
            cell = (noise == .92) & (labels == actual)
            delta = (predicted[:, cell] == rival).sum(axis=1) - (reference[cell] == rival).sum()
            focal.append(delta / cell.sum())
            details[f"{clock//10}ms_{actual}_to_{rival}"] = dict(count=int(cell.sum()),
                baseline=int((reference[cell] == rival).sum()), early_eligible=int((eligible & cell).sum()),
                possible_extra_leaders_if_image_oracle=int((cell & eligible & (reference != rival) & (all_swapped == rival)).sum()),
                early_eligible_by_group=[int((eligible & cell & (groups == fold)).sum()) for fold in range(3)])
    easy, focal = np.asarray(easy), np.asarray(focal)
    valid = (easy >= 0).all(axis=0)
    locked.require(valid[0] and not focal[:, 0].any(), "Never-trigger control must be unchanged")
    # A monotone stochastic gate averages thresholds. This optimistic bound grants the best mixture on discovery.
    coefficients = np.concatenate((np.vstack((-easy, -focal)), np.r_[np.zeros(len(easy)), np.ones(len(focal))][:, None]), axis=1)
    solution = linprog(np.r_[np.zeros(len(thresholds)), -1.], A_ub=coefficients, b_ub=np.zeros(len(coefficients)),
                       A_eq=np.r_[np.ones(len(thresholds)), 0.][None], b_eq=[1.],
                       bounds=[(0., 1.)]*len(thresholds) + [(-1., 1.)], method="highs")
    locked.require(solution.success, "Stochastic threshold capacity LP failed")
    weights, lower_gain = solution.x[:-1], float(solution.x[-1])
    np.testing.assert_allclose(weights.sum(), 1., atol=TOL, rtol=0.)
    locked.require((easy @ weights >= -TOL).all() and (focal @ weights >= lower_gain-TOL).all(),
                   "Stochastic threshold solution violates the constraints")
    np.testing.assert_allclose((focal @ weights).min(), lower_gain, atol=TOL, rtol=0.)
    return dict(images=len(hz), eligible_cues=int(eligible.sum()), thresholds=len(thresholds),
                deterministic_with_easy_guard=int(valid.sum()),
                deterministic_with_both_focal_gains_and_easy_guard=int((valid & (focal > 0.).all(axis=0)).sum()),
                best_minimum_reciprocal_gain_with_easy_guard=float(focal[:, valid].min(axis=0).max()),
                best_minimum_reciprocal_gain_without_easy_guard=float(focal.min(axis=0).max()),
                stochastic_maximum_minimum_reciprocal_gain=lower_gain,
                stochastic_easy_leader_count_changes=(easy @ weights).tolist(),
                stochastic_focal_leader_fraction_changes=(focal @ weights).tolist(),
                cell_details=details)


def run(digest):
    ref = locked.bind(PLAN)
    plan = locked.read(locked.checked(ref))
    locked.require(ref["sha256"] == digest and plan == registration() | {"recorded_at": plan["recorded_at"]}
                   and not REPORT.exists(), "Require the original prospective cue definition")
    start, wall = process_time(), perf_counter()
    with reserve(locked.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        panel_path = locked.checked(discovery.PANEL)
        panel = locked.read(panel_path)
        protocol = locked.read(locked.checked(panel["protocol"]))
        rows, groups_by_source = discovery.discovery_scope(TASK, panel, protocol)
        inputs = locked.task_inputs(TASK, panel_path)
        identity = inputs["identity"]
        capsule = locked.load_capsule(locked.checked(identity["capsule"]).parent, identity["capsule"]["sha256"],
                                      TASK, identity["checkpoint_sha256"])
        locked.require(identity["protected"] == "case-baseline" and [x.lower() for x in identity["classes"]] ==
                       ["car", "cow", "cup", "pear"], "W0 or fixed choice order changed")
        fields = ("label", "noise_level", "source_id")
        ids = np.array([row["index"] for row in rows])
        for row in rows:
            original = inputs["rows"][row["index"]]
            locked.require(all(row[key] == original[key] for key in fields), "Cue sample alignment changed")
        hz = locked.rates(capsule.arrays[inputs["case"]]["test_noisy"][ids], inputs["gain"], inputs["contrast"])
        result = analyze(hz, locked.TICKS, np.array([r["label"] for r in rows]),
                         np.array([r["noise_level"] for r in rows]), np.array([groups_by_source[r["source_id"]] for r in rows]))
    return save_new(REPORT, dict(schema=SCHEMA, registration=ref, status="verified_physical_cue_capacity",
                                 identity=identity, **result, raw_human_rows_opened=False, held_outcomes_read=False,
                                 new_native_paths=0, new_remote_submissions=0, fit_accepted=False,
                                 recorded_at=now(), process_seconds=process_time()-start, wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(save_new(PLAN, registration() | {"recorded_at": now()}) if args.action == "register" else run(args.sha256))
