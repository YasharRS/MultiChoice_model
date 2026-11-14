"""Trace input strength and omissions after the fixed-W0 connector screen."""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal47_k4_connector_competition as activity
from tools import review_goal47_k4_connector_pilot as scoring
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


pre, review = activity.pre, scoring.review
OUT = scoring.OUT
DESTINATION = OUT / "k4_connector_input_budget_review_01.json"
ELAPSED_TICKS = 2500


def summarize_strength(means, mask):
    a, b = means[mask].T
    change = b - a
    return dict(
        images=len(a), reference_median_hz=float(np.median(a)), candidate_median_hz=float(np.median(b)),
        paired_delta_hz=[float(x) for x in (change.min(), np.median(change), change.max())],
        increased=int(np.count_nonzero(change > 0.)), decreased=int(np.count_nonzero(change < 0.)),
        unchanged=int(np.count_nonzero(change == 0.)))


def main():
    wall, cpu = perf_counter(), process_time()
    score_ref = pre.bind(OUT / "k4_choice_distribution_score_01.json")
    choice_score = pre.read(pre.checked(score_ref))
    execution_ref = choice_score["execution"]
    pre.checked(execution_ref)
    row, proof = scoring.verify_deployment(Path(execution_ref["path"]).resolve(strict=True))
    screen = choice_score["review"]
    bank = pre.read(pre.checked(screen["bank"]))
    prepared = pre.read(pre.checked(row["preparation"]))
    focal_ref = pre.bind(OUT / "k4_connector_competition_candidate_01.json")
    focal = pre.read(pre.checked(focal_ref))
    pre.require(bank["status"] == "verified" and bank["readout_eligible"]
                and bank["native_data_paths"] == 120 and bank["native_repetitions_per_image"] == 1
                and bank["preparation"] == choice_score["preparation"] == row["preparation"]
                and focal["bank"] == screen["bank"] and focal["physical_rates"] == prepared["portable_rates"]
                and not screen["qualifies_for_disjoint_R3"], "Require the verified fixed-W0 screen")
    panel = pre.read(pre.checked(proof["panel"]))
    task = panel["tasks"]["4class"]
    indices = set(task["screen_indices"])
    arms = {name: activity.read_rows(bank[f"{name}_endpoint"], indices) for name in ("reference", "candidate")}
    fixture = {item["index"]: item for item in pre.read(pre.checked(task["fixture"]))["rows"]
               if item["index"] in indices}
    with np.load(pre.checked(prepared["portable_rates"]), allow_pickle=False) as z:
        pre.require(set(z.files) == {"index", "tick_edges", "reference_hz", "direct_hz"},
                    "Unexpected fields in the registered sensory program")
        ids = z["index"]
        np.testing.assert_array_equal(z["tick_edges"], pre.TICKS)
        np.testing.assert_array_equal(ids, sorted(indices))
        stop = int(pre.TICKS[0]) + ELAPSED_TICKS
        cursor = np.clip(stop - pre.TICKS[:-1], 0, np.diff(pre.TICKS))
        early = np.stack([np.einsum("itk,t->ik", z[name], cursor) / ELAPSED_TICKS
                          for name in ("reference_hz", "direct_hz")], axis=1)
    pre.require(np.isfinite(early).all() and np.all(early >= 0.), "Invalid physical input")
    means = early.sum(axis=2)
    transitions, data = [], []
    for i, index in enumerate(map(int, ids)):
        u, v = (arm[index] for arm in arms.values())
        expected = fixture[index]
        physical = ("source_id", "noise_level", "label", "native_seed", "slot")
        pre.require(all(u[k] == v[k] for k in physical)
                    and all(u[k] == expected[k] for k in physical[:3])
                    and v["paired_baseline_native_path"] == u["physical_native_path"],
                    "Stimulus or exact paired stream differs")
        category = [(x["choice"], x["tie"], x["timeout"]) for x in (u, v)]
        categories = ["tie" if x["tie"] else "timeout" if x["timeout"] else "unique" for x in (u, v)]
        transition = "_to_".join(categories)
        if transition == "unique_to_unique":
            transition = "same_unique_choice" if u["choice"] == v["choice"] else "changed_unique_choice"
        transitions.append(transition)
        data.append(dict(index=index, source_id=u["source_id"], label=u["label"], noise=u["noise_level"],
                         response=category, transition=transition, early_mean_by_class_hz=early[i].tolist(),
                         early_total_hz=means[i].tolist()))
    pre.require(sum(x["response"][0] != x["response"][1] for x in data) == screen["changed_native_choices"],
                "Paired outcomes differ from the independent score")
    by_noise = {}
    for noise in sorted({r["noise"] for r in data}):
        rows = [r for r in data if r["noise"] == noise]
        mask = np.array([r["noise"] == noise for r in data])
        by_noise[str(noise)] = summarize_strength(means, mask) | dict(
            unique_correct=[sum(r["response"][arm][0] == r["label"] for r in rows) for arm in (0, 1)],
            timeouts=[sum(r["response"][arm][2] for r in rows) for arm in (0, 1)])
    focal_summaries = {}
    for label, name in ((2, "cup_to_pear"), (3, "pear_to_cup")):
        matched = [r for r in focal["results"] if r["target"] == label]
        peak = [[r["arms"][arm]["through_reference_choice"]["rival_peak_hz"] for r in matched] for arm in arms]
        threshold = [[r["arms"][arm]["through_reference_choice"]["first_threshold_tick"] is not None
                      for r in matched] for arm in arms]
        rival_hz = [[r["arms"][arm]["first_250_ms"]["rival_input_dose"] / (ELAPSED_TICKS * pre.TICK_SECONDS)
                     for r in matched] for arm in arms]
        matched_indices = {r["index"] for r in matched}
        selected = [r["index"] in matched_indices for r in data]
        focal_summaries[name] = dict(
            images=len(matched), reference_then_candidate_median_rival_input_hz=np.median(rival_hz, axis=1).tolist(),
            reference_then_candidate_median_peak_by_reference_decision_hz=np.median(peak, axis=1).tolist(),
            reference_then_candidate_threshold_crossings=[sum(x) for x in threshold],
            reference_then_candidate_rival_choices=[
                sum(r["arms"][arm]["choice"] == r["rival"] for r in matched) for arm in arms],
            rival_input_increased=int(np.count_nonzero(np.subtract(rival_hz[1], rival_hz[0]) > 0.)),
            per_image_total=summarize_strength(means, selected))
    print(save_new(DESTINATION, dict(
        schema="goal47_K4_connector_input_budget_review_v1", status="verified_paired_screen_attribution",
        source=pre.bind(__file__), native_score=score_ref, portable_rates=prepared["portable_rates"],
        rate_and_activity_focal_audit=focal_ref, lanes=list(arms), images=len(indices),
        sensory_time_from_onset_ms=[0., ELAPSED_TICKS*pre.TICK_SECONDS*1000.],
        paired_total=summarize_strength(means, np.ones(len(means), dtype=bool)),
        by_transition={group: summarize_strength(means, np.array(transitions) == group)
                       for group in sorted(set(transitions))},
        by_noise=by_noise, focal=focal_summaries, per_image=data,
        interpretation="Total input and its allocation among options both change. Lower early drive is "
                       "common on newly omitted paths. It is neither universal nor a causal attribution. "
                       "Pure drive and competition hypotheses require matched circuit replay.",
        human_outcomes_read=False, held_outcomes_read=False, refits=0, new_native_paths=0,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())))


if __name__ == "__main__":
    main()
