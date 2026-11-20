"""Direct current/behavior diagnostics for the previous shared weighted model.

All weights and neuron memberships remain frozen. No time readout is fitted and
no SNN/Wang or Gaussian/Poisson sample simulation is run. A common gain of one
maps weighted first-event counts into equivalent rates; isolated expected AMPA
is computed analytically. Time-shape overlays are separate z-score displays.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import csv
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/weighted_input_behavior_20261120_01"
SOURCE = ROOT/"output/noise_group_competition_20261120_01"
LEVELS = np.array([.68, .74, .80, .86, .92])
DT_MS, TAU_MS, JUMP = .1, 2., .084
TICK_EDGES = np.rint(np.linspace(50., 550., 31)/DT_MS).astype(int)
WIDTHS = np.diff(TICK_EDGES)
BOUNDARIES = (TICK_EDGES-TICK_EDGES[0])*DT_MS
MIDPOINTS = (BOUNDARIES[:-1]+BOUNDARIES[1:])/2
TAIL_TICKS = 500


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    use = np.isfinite(a) & np.isfinite(b)
    if use.sum() < 3 or a[use].std() < 1e-15 or b[use].std() < 1e-15:
        return None
    return float(np.corrcoef(a[use], b[use])[0, 1])


def within_corr(x, y, groups):
    x, y = np.asarray(x, float), np.asarray(y, float)
    use = np.isfinite(x) & np.isfinite(y)
    a, b = x[use].copy(), y[use].copy()
    ids = np.asarray(groups)[use]
    for group in np.unique(ids):
        keep = ids == group
        a[keep] -= a[keep].mean()
        b[keep] -= b[keep].mean()
    return corr(a, b)


def ampa_integrals(rates):
    assert rates.shape[1] == 30 and rates.min() >= 0 and rates.max()*DT_MS/1000 < 1
    a = 1-DT_MS/TAU_MS
    carry = np.zeros((len(rates), rates.shape[2]))
    endpoints, areas = [], []
    for b, width in enumerate(WIDTHS):
        steady = JUMP*rates[:, b]*(DT_MS/1000)/(1-a)
        factor = a**int(width)
        geometric = a*(1-factor)/(1-a)
        area = (steady*width+(carry-steady)*geometric)*DT_MS/1000
        carry = steady+(carry-steady)*factor
        endpoints.append(carry.copy())
        areas.append(area)
    tail = carry*a*(1-a**TAIL_TICKS)/(1-a)*DT_MS/1000
    return np.stack(endpoints, axis=1), np.stack(areas, axis=1), tail


def traces(rates):
    """Expected state at every 0.1-ms step; mean rates commute with AMPA."""
    carry = np.zeros((len(rates), rates.shape[2]))
    result = np.zeros((len(rates), int(WIDTHS.sum())+TAIL_TICKS+1, rates.shape[2]))
    tick = 0
    for b, width in enumerate(WIDTHS):
        for _ in range(int(width)):
            carry = carry*(1-DT_MS/TAU_MS)+JUMP*rates[:, b]*DT_MS/1000
            tick += 1
            result[:, tick] = carry
    for _ in range(TAIL_TICKS):
        carry *= 1-DT_MS/TAU_MS
        tick += 1
        result[:, tick] = carry
    return result


def check_ampa():
    rng = np.random.default_rng(202611207)
    rates = rng.uniform(0, 180, (3, 30, 2))
    ends, areas, tail = ampa_integrals(rates)
    trace = traces(rates)
    offset = 0
    for b, width in enumerate(WIDTHS):
        np.testing.assert_allclose(trace[:, offset+int(width)], ends[:, b], atol=2e-15, rtol=0)
        np.testing.assert_allclose(trace[:, offset+1:offset+int(width)+1].sum(1)*DT_MS/1000,
                                   areas[:, b], atol=2e-15, rtol=0)
        offset += int(width)
    np.testing.assert_allclose(trace[:, offset+1:].sum(1)*DT_MS/1000, tail, atol=2e-15, rtol=0)
    theoretical = JUMP*(TAU_MS/1000)*np.sum(rates*(WIDTHS*DT_MS/1000)[None, :, None], axis=1)
    np.testing.assert_allclose(areas.sum(1)+tail, theoretical, atol=2e-13, rtol=0)


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def run(task, manifest):
    started = time.monotonic()
    folder = OUT/task
    folder.mkdir(parents=True, exist_ok=True)
    old = read(SOURCE/task/"report.json")
    paths = [SOURCE/task/"report.json", SOURCE/task/"pooled_zero_bias_pools.json",
             SOURCE/task/"pooled_zero_bias_weights.npz", SOURCE/task/"pooled_zero_bias_input.npz",
             SOURCE/task/"all_image_comparison.npz", Path(old["source_activity"]),
             Path(manifest["datasets"][task]["path"])]
    hashes = {str(path): digest(path) for path in paths}
    assert hashes[str(paths[5])] == old["source_activity_sha256"]
    assert hashes[str(paths[6])] == manifest["datasets"][task]["sha256"]
    with np.load(paths[5], allow_pickle=False) as z:
        first = z["first_bin"]
    with np.load(paths[3], allow_pickle=False) as z:
        events = z["weighted_first_event_by_bin"]
        score = z["nonnegative_final_input"]
        probability = z["human_choice_probability"]
    with np.load(paths[4], allow_pickle=False) as z:
        target = z["human_choice_fraction"]
        labels, noise, source_ids = z["labels"], z["noise"], z["source_id"]
        classes = z["classes"].tolist()
    n, k = target.shape
    assert n == {"3class": 540, "4class": 720}[task]
    pools = read(paths[1])
    replay = np.zeros_like(events)
    for c, pool in enumerate(pools):
        assert pool["option"] == classes[c]
        ids, weights = np.asarray(pool["neuron_ids_0"]), np.asarray(pool["weights"])
        assert len(ids) == len(np.unique(ids)) and (weights > 0).all()
        for b in range(1, 31):
            replay[:, b-1, c] = (first[:, ids] == b)@weights
    np.testing.assert_allclose(replay, events, atol=1e-12, rtol=0)
    np.testing.assert_allclose(events.sum(1), score, atol=1e-12, rtol=0)
    np.testing.assert_allclose(softmax(score, axis=1), probability, atol=1e-13, rtol=0)
    records = []
    with paths[6].open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    people = sorted({row["subject_id"] for row in records})
    assert len(people) == 20 and len(records) == manifest["tasks"][task]["retained_rows"]
    person_id = {person: i for i, person in enumerate(people)}
    panel = np.full((n, 20, k+2), np.nan)
    seen = set()
    for row in records:
        i, person = int(row["vision_sample_index"]), person_id[row["subject_id"]]
        assert (i, person) not in seen
        seen.add((i, person))
        assert row["task"] == task and row["source_id"] == source_ids[i]
        assert int(row["true_label_vision"]) == labels[i]
        assert abs(float(row["noise_level"])-noise[i]) < 1e-12
        assert all(row[field].lower() == "true" for field in ("valid_choice", "valid_DT", "valid_RT"))
        choice = int(row["choice_vision"])
        dt, rt = float(row["decision_time_s"]), float(row["reaction_time_s"])
        assert 0 <= choice < k and 0 < dt < rt and np.isfinite([dt, rt]).all()
        panel[i, person, :k] = np.eye(k)[choice]
        panel[i, person, -2:] = dt, rt
    image_human = np.nanmean(panel, axis=1)
    np.testing.assert_allclose(image_human[:, :k], target, atol=1e-14, rtol=0)
    rates = events/(WIDTHS*DT_MS/1000)[None, :, None]
    endpoints, area, tail = ampa_integrals(rates)
    dose = JUMP*(TAU_MS/1000)*score
    np.testing.assert_allclose(area.sum(1)+tail, dose, atol=2e-14, rtol=0)
    total = dose.sum(1)
    order = np.sort(dose, axis=1)
    margin = np.divide(order[:, -1]-order[:, -2], total, out=np.zeros(n), where=total > 0)
    entropy = -np.sum(probability*np.log(np.maximum(probability, 1e-300)), axis=1)/np.log(k)
    all_events = events.sum(2)
    event_total = all_events.sum(1)
    centroid = np.divide(all_events@MIDPOINTS, event_total, out=np.full(n, np.nan), where=event_total > 0)
    cumulative = all_events.cumsum(1)
    at = (cumulative >= .5*event_total[:, None]).argmax(1)
    previous = np.where(at > 0, cumulative[np.arange(n), np.maximum(at-1, 0)], 0.)
    phase = np.divide(.5*event_total-previous, all_events[np.arange(n), at], out=np.zeros(n), where=all_events[np.arange(n), at] > 0)
    t50 = BOUNDARIES[at]+np.clip(phase, 0, 1)*(WIDTHS[at]*DT_MS)
    t50[event_total == 0] = np.nan
    other = score.copy()
    other[np.arange(n), labels] = -np.inf
    rival_id = other.argmax(1)
    target_dose, rival_dose = dose[np.arange(n), labels], dose[np.arange(n), rival_id]
    true_margin = np.divide(target_dose-rival_dose, total, out=np.zeros(n), where=total > 0)
    maxmask = np.isclose(score, score.max(1, keepdims=True), atol=1e-12, rtol=1e-12)
    correct_leader = maxmask[np.arange(n), labels]/maxmask.sum(1)
    choice_agreement = (target*maxmask).sum(1)/maxmask.sum(1)
    features = dict(input_entropy=entropy, low_current_separation=-margin,
                    relative_current_margin=margin,
                    low_absolute_AMPA_gap_s=-(order[:, -1]-order[:, -2]),
                    absolute_AMPA_gap_s=order[:, -1]-order[:, -2], total_AMPA_area_s=total,
                    input_centroid_ms=centroid, input_t50_ms=t50,
                    true_class_relative_margin=true_margin)
    person_cells = np.empty((5, k, 20, 3))
    condition_rates, condition_ids, cells, confusion = [], [], [], []
    mean_own_rates, mean_rival_rates, level_rows = [], [], []
    for li, level in enumerate(LEVELS):
        for c, name in enumerate(classes):
            use = (noise == level) & (labels == c)
            assert use.sum() == 36
            per_person = np.column_stack([np.nanmean(panel[use, :, c], axis=0),
                                          np.nanmean(panel[use, :, -2], axis=0),
                                          np.nanmean(panel[use, :, -1], axis=0)])
            person_cells[li, c] = per_person
            mean, sem = per_person.mean(0), per_person.std(0, ddof=1)/np.sqrt(20)
            cells.append(dict(task=task, class_name=name, class_id=c, noise_percent=round(level*100), images=int(use.sum()),
                human_accuracy=float(mean[0]), human_accuracy_SEM=float(sem[0]),
                softmax_p_correct=float(probability[use, c].mean()),
                input_leader_accuracy=float(correct_leader[use].mean()),
                human_DT_s=float(mean[1]), human_DT_SEM_s=float(sem[1]),
                human_RT_s=float(mean[2]), human_RT_SEM_s=float(sem[2]),
                target_AMPA_area_s=float(target_dose[use].mean()), rival_AMPA_area_s=float(rival_dose[use].mean()),
                **{feature: finite_or_none(np.nanmean(value[use])) for feature, value in features.items()}))
            for response, option in enumerate(classes):
                confusion.append(dict(task=task, true_class=name, response_option=option,
                    noise_percent=round(level*100), human_choice_fraction=float(image_human[use, response].mean()),
                    model_choice_probability=float(probability[use, response].mean())))
            condition_rates.append(rates[use].mean(0))
            condition_ids.append((li, c))
        use = noise == level
        per_person = person_cells[li].mean(0)
        mean, sem = per_person.mean(0), per_person.std(0, ddof=1)/np.sqrt(20)
        level_rows.append(dict(task=task, noise_percent=round(level*100), images=int(use.sum()),
            human_accuracy=float(mean[0]), human_accuracy_SEM=float(sem[0]),
            softmax_p_correct=float(probability[use][np.arange(use.sum()), labels[use]].mean()),
            input_leader_accuracy=float(correct_leader[use].mean()),
            human_DT_s=float(mean[1]), human_DT_SEM_s=float(sem[1]),
            human_RT_s=float(mean[2]), human_RT_SEM_s=float(sem[2]),
            target_AMPA_area_s=float(target_dose[use].mean()), rival_AMPA_area_s=float(rival_dose[use].mean()),
            **{feature: finite_or_none(np.nanmean(value[use])) for feature, value in features.items()}))
        mean_own_rates.append(rates[use][np.arange(use.sum()), :, labels[use]].mean(0))
        mean_rival_rates.append(rates[use][np.arange(use.sum()), :, rival_id[use]].mean(0))
    mean_rates = np.stack([mean_own_rates, mean_rival_rates], axis=2)
    mean_traces = traces(mean_rates)
    condition_rates = np.asarray(condition_rates)
    condition_traces = traces(condition_rates)
    time_ms = np.arange(mean_traces.shape[1])*DT_MS
    np.savez_compressed(folder/"weighted_inputs.npz", classes=np.array(classes), source_id=source_ids,
        labels=labels, noise=noise, weighted_first_event_by_bin=events, equivalent_input_rates_per_s=rates,
        neural_final_score=score, choice_probability=probability, human_choice_fraction=target,
        human_DT_s=image_human[:, -2], human_RT_s=image_human[:, -1],
        expected_AMPA_bin_endpoints=endpoints, expected_AMPA_bin_areas_s=area,
        expected_AMPA_tail_area_s=tail, complete_AMPA_area_s=dose, rival_option_id=rival_id,
        stimulus_bin_edges_ms=BOUNDARIES, time_ms=time_ms,
        mean_target_rival_rates=mean_rates, mean_target_rival_AMPA=mean_traces,
        condition_ids=np.array(condition_ids), condition_mean_rates=condition_rates,
        condition_mean_AMPA=condition_traces, **features)
    csv_write(folder/"psychometric_and_chronometric_by_noise.csv", level_rows)
    csv_write(folder/"by_class_and_noise.csv", cells)
    csv_write(folder/"choice_confusion.csv", confusion)
    group = labels+k*np.searchsorted(LEVELS, noise)
    associations = []
    for name, values in features.items():
        for endpoint, human in (("DT", image_human[:, -2]), ("RT", image_human[:, -1])):
            keep = np.isfinite(values) & np.isfinite(human)
            associations.append(dict(task=task, feature=name, endpoint=endpoint, images=int(keep.sum()),
                Pearson_r=corr(values, human), Spearman_r=corr(rankdata(values[keep]), rankdata(human[keep])),
                within_noise_Pearson_r=within_corr(values, human, np.searchsorted(LEVELS, noise)),
                within_class_noise_Pearson_r=within_corr(values, human, group),
                noise_mean_shape_Pearson_r=corr([row[name] for row in level_rows], [row[f"human_{endpoint}_s"] for row in level_rows])))
    csv_write(folder/"current_time_associations.csv", associations)
    image_rows = []
    for i in range(n):
        image_rows.append(dict(task=task, image_index=i, source_id=str(source_ids[i]),
            true_class=classes[labels[i]], noise_percent=round(noise[i]*100),
            human_correct_fraction=float(target[i, labels[i]]), softmax_p_correct=float(probability[i, labels[i]]),
            human_DT_s=float(image_human[i, -2]), human_RT_s=float(image_human[i, -1]),
            **{name: finite_or_none(value[i]) for name, value in features.items()}))
    csv_write(folder/"image_aggregate_comparison.csv", image_rows)
    human_curve = np.array([row["human_accuracy"] for row in level_rows])
    predicted_curve = np.array([row["softmax_p_correct"] for row in level_rows])
    report = dict(status="complete_verified", task=task, images=n, people=20, observations=len(records), classes=classes,
        selected_neurons=dict(zip(classes, [len(pool["neuron_ids_0"]) for pool in pools])),
        full_choice_probability_Pearson_r=corr(probability, target),
        agreement_with_human_choices=float(choice_agreement.mean()),
        psychometric_noise_mean_Pearson_r=corr(human_curve, predicted_curve),
        psychometric_noise_mean_MAE_pp=float(100*np.abs(human_curve-predicted_curve).mean()),
        psychometric_class_noise_Pearson_r=corr([row["human_accuracy"] for row in cells], [row["softmax_p_correct"] for row in cells]),
        psychometric_class_noise_MAE_pp=float(100*np.mean([abs(row["human_accuracy"]-row["softmax_p_correct"]) for row in cells])),
        baseline_choice_probability_r_reproduced=True, current_time_associations=associations,
        current_statistics=dict(max_equivalent_rate_per_s=float(rates.max()), maximum_tick_event_probability=float(rates.max()*DT_MS/1000),
            zero_input_images=int((total == 0).sum()), missing_temporal_centroid_images=int(np.isnan(centroid).sum())),
        protocol=dict(model="Previous shared positive-weight zero-bias Softmax, not the newly reselected pure/biased models.",
            weights_frozen=True, no_pool_size_normalization=True, common_gain=1,
            rate_mapping="rate=sum(selected first-event weights in bin)/physical bin duration in seconds.",
            clock="30 ordinal bins mapped to project absolute 50..550 ms with rounded 0.1-ms ticks; plots show time from input onset.",
            synapse=dict(tau_AMPA_ms=TAU_MS, jump=JUMP, dt_ms=DT_MS, tail_ms=TAIL_TICKS*DT_MS,
                         method="Analytic expectation of Euler AMPA recurrence, verified against tick-by-tick calculation.",
                         units="Dimensionless isolated expected AMPA state and its time integral; not membrane current in pA."),
            input_rival="For each image, a fixed rival pool with largest integrated input among non-true-class options; not a time-varying pool switch.",
            psychometric="Human participant-then-class balanced mean correctness (SEM across 20 people); mean readout p(true class) over images. Largest-input accuracy is a separate deterministic diagnostic.",
            chronometric="Human observed DT and RT; direct current-derived entropy/margin/timing associations only. No predicted DT/RT.",
            shape_overlay="Z-score each of five-noise mean curves separately for display only; not a time calibration or a predicted chronometric curve.",
            human_source="User-approved DT3+C1, all valid choice/DT/RT rows, no new exclusions and no confidence screen applied to these endpoints.",
            no_new_choice_or_timing_fit=True, new_SNN_Wang_Gaussian_Poisson_sample_runs=0),
        source_sha256=hashes, all_original_sources_unchanged=True, runtime_s=time.monotonic()-started,
        analysis_code_sha256=digest(Path(__file__)))
    for path in paths:
        assert digest(path) == hashes[str(path)]
    write(folder/"report.json", report)
    print(json.dumps(dict(task=task, probability_r=report["full_choice_probability_Pearson_r"],
        psychometric_noise_r=report["psychometric_noise_mean_Pearson_r"], psychometric_MAE_pp=report["psychometric_noise_mean_MAE_pp"],
        timing=[row for row in associations if row["feature"] in ("input_entropy", "low_current_separation")], runtime_s=report["runtime_s"])), flush=True)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_ampa()
    manifest_path = ROOT/"output/behavioral_DT3_C1_20261118_01/dataset_manifest.json"
    manifest = read(manifest_path)
    reports = {task: run(task, manifest) for task in ("3class", "4class")}
    write(OUT/"report.json", dict(status="complete_verified", tasks=reports,
        dataset_manifest=str(manifest_path), dataset_manifest_sha256=digest(manifest_path),
        new_model_fits=0, new_Wang_runs=0, no_new_exclusions=True,
        numeric_checks=["Full selected-neuron first-event replay", "Original Softmax probabilities", "Human image/subject/class/noise matching", "AMPA analytic integral vs tick recurrence", "AMPA complete integral proportional to unchanged weighted score", "Original source hashes unchanged"]))
    csv_write(OUT/"current_time_associations.csv", [row for report in reports.values() for row in report["current_time_associations"]])


if __name__ == "__main__":
    main()
