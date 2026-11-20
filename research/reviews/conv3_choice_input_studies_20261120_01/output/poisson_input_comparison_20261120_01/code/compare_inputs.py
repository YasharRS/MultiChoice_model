"""All-image Poisson-only vs Gaussian-Poisson input diagnostics, no Wang run.

Counts follow the native 0.1-ms PoissonGroup Bernoulli clock exactly: summing
W ticks and M independent afferents gives Binomial(M*W, rate*dt). Gaussian
rates are common inside the option pool; the spikes remain conditionally
independent. A deterministic rectified-mean Poisson control separates rate
clipping's mean shift from added rate variance.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from argparse import ArgumentParser
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr, softmax

from input_generator import (DT_MS, WIDTHS, SECONDS, SEED, ON_MS, OFF_MS,
    DURATION_MS, image_keys, normal_draws, bin_rates)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/poisson_input_comparison_20261120_01"
SOURCE = ROOT/"output/weighted_input_behavior_20261120_01"
MODES = ("poisson_only", "gaussian_poisson", "mean_matched_poisson")
PRIMARY_REPEATS, SENSITIVITY_REPEATS = 4096, 512
GAINS = (1., .25, .5, 2., 4.)
SIGMA_HZ = 4.
JUMP, TAU_MS = .084, 2.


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
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    use = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[use], b[use])[0, 1]) if use.sum() >= 3 and a[use].std() > 1e-15 and b[use].std() > 1e-15 else None


def seed(task, image, stream):
    return int.from_bytes(sha256(f"{SEED}|{task}|{image}|{stream}".encode()).digest()[:8], "little")


def rectified_moments(mean, active):
    a = mean/SIGMA_HZ
    cdf, density = ndtr(a), np.exp(-.5*a*a)/np.sqrt(2*np.pi)
    expectation = mean*cdf+SIGMA_HZ*density
    second = (mean*mean+SIGMA_HZ**2)*cdf+mean*SIGMA_HZ*density
    variance = np.maximum(second-expectation**2, 0.)
    expectation = np.where(active[:, None], expectation, 0.)
    variance = np.where(active[:, None], variance, 0.)
    return expectation, variance


def native_moments(mean_rate, rate_variance, population):
    dt = DT_MS/1000
    conditional_variance = WIDTHS[:, None]*(dt*mean_rate-dt*dt*(rate_variance+mean_rate**2))/population
    rate_variance_term = SECONDS[:, None]**2*rate_variance
    return (SECONDS[:, None]*mean_rate).sum(0), (conditional_variance+rate_variance_term).sum(0)


def coupled_binomial(base, base_probability, new_probability, trials, rng):
    new_probability = np.asarray(new_probability)
    previous = np.broadcast_to(base_probability, new_probability.shape)
    n = np.broadcast_to(trials, new_probability.shape)
    higher = new_probability >= previous
    result = np.empty_like(base)
    if higher.any():
        extra_p = (new_probability[higher]-previous[higher])/(1-previous[higher])
        result[higher] = base[higher]+rng.binomial(n[higher]-base[higher], np.clip(extra_p, 0, 1))
    lower = ~higher
    if lower.any():
        result[lower] = rng.binomial(base[lower], new_probability[lower]/previous[lower])
    return result


def output_statistics(counts, population, gain, reference_leader):
    total = counts.sum(1)
    per_cell = total/population
    largest = total.max(1, keepdims=True)
    winners = total == largest
    vote = winners/winners.sum(1, keepdims=True)
    probabilities = softmax(per_cell/gain, axis=1)
    blocks = 8
    assert len(counts) % blocks == 0
    return dict(mean=per_cell.mean(0), variance=per_cell.var(0, ddof=1),
                leader_probability=vote.mean(0), mean_softmax_probability=probabilities.mean(0),
                block_leader=vote.reshape(blocks, -1, vote.shape[1]).mean(1),
                block_softmax=probabilities.reshape(blocks, -1, vote.shape[1]).mean(1),
                tied=float((winners.sum(1) > 1).mean()), all_zero=float((total.sum(1) == 0).mean()),
                reference_leader_probability=float(vote[:, reference_leader].mean()))


def study(task, capsule, target, labels, noise, dt_human, rt_human, gain, repeats, populations):
    events = capsule["weighted_first_event_by_bin"]
    n, _, k = events.shape
    storage = {}
    for population in populations:
        for mode in MODES:
            storage[population, mode] = {name: np.zeros(shape) for name, shape in {
                "mean": (n, k), "variance": (n, k), "expected_mean": (n, k), "expected_variance": (n, k),
                "leader_probability": (n, k), "mean_softmax_probability": (n, k),
                "block_leader": (8, n, k), "block_softmax": (8, n, k),
                "tied": (n,), "all_zero": (n,), "reference_leader_probability": (n,)}.items()}
    drift_numerator, drift_denominator, clipped_count, active_count = 0., 0., 0, 0
    max_probability, max_rate = 0., 0.
    start = time.monotonic()
    for i in range(n):
        mean = events[i]/SECONDS[:, None]*gain
        active = events[i].sum(1) > 0
        rectified_mean, rate_variance = rectified_moments(mean, active)
        draws = normal_draws(np.full(repeats, capsule["image_keys"][i], dtype=np.uint64), np.arange(repeats), k)
        raw = mean[None, :, :]+SIGMA_HZ*draws*active[None, :, None]
        fluctuating = np.maximum(raw, 0.)
        fluctuating[:, ~active] = 0.
        p0, pb, pc = mean*(DT_MS/1000), fluctuating*(DT_MS/1000), rectified_mean*(DT_MS/1000)
        if max(p0.max(), pb.max(), pc.max()) >= 1:
            raise ValueError("Native probability bound exceeded; no silent clipping.")
        max_probability = max(max_probability, float(pb.max()), float(p0.max()), float(pc.max()))
        max_rate = max(max_rate, float(fluctuating.max()), float(mean.max()))
        drift_numerator += float(((rectified_mean-mean)*SECONDS[:, None]).sum())
        drift_denominator += float((mean*SECONDS[:, None]).sum())
        clipped_count += int(((raw < 0) & active[None, :, None]).sum())
        active_count += int(active.sum())*k*repeats
        leader = int(events[i].sum(0).argmax())
        for population in populations:
            rng_a = np.random.default_rng(seed(task, i, f"gain={gain}|M={population}|base"))
            rng_b = np.random.default_rng(seed(task, i, f"gain={gain}|M={population}|gaussian_coupling"))
            rng_c = np.random.default_rng(seed(task, i, f"gain={gain}|M={population}|mean_coupling"))
            trials = WIDTHS[:, None]*population
            baseline = rng_a.binomial(trials[None], np.broadcast_to(p0, (repeats, 30, k)))
            gaussian = coupled_binomial(baseline, p0, pb, trials[None], rng_b)
            matched = coupled_binomial(baseline, p0, np.broadcast_to(pc, pb.shape), trials[None], rng_c)
            moment_parameters = {"poisson_only": (mean, np.zeros_like(mean)),
                                 "gaussian_poisson": (rectified_mean, rate_variance),
                                 "mean_matched_poisson": (rectified_mean, np.zeros_like(mean))}
            for mode, counts in zip(MODES, (baseline, gaussian, matched)):
                result = output_statistics(counts, population, gain, leader)
                destination = storage[population, mode]
                for name, value in result.items():
                    if name.startswith("block_"):
                        destination[name][:, i] = value
                    else:
                        destination[name][i] = value
                expected, variance = native_moments(*moment_parameters[mode], population)
                destination["expected_mean"][i] = expected
                destination["expected_variance"][i] = variance
        if (i+1) % 60 == 0 or i+1 == n:
            print(json.dumps(dict(task=task, gain=gain, repeats=repeats, images=i+1, total=n,
                                  elapsed_s=round(time.monotonic()-start, 2))), flush=True)
    summaries, by_noise = [], []
    for (population, mode), values in storage.items():
        lead, probability = values["leader_probability"], values["mean_softmax_probability"]
        leader_r = corr(lead, target)
        block_r = np.array([corr(block, target) for block in values["block_leader"]])
        variance_ratio = float(values["variance"].sum()/values["expected_variance"].sum())
        mean_z = float((values["mean"].sum()-values["expected_mean"].sum())/
                       np.sqrt(values["expected_variance"].sum()/repeats))
        if abs(mean_z) > 7 or not .95 < variance_ratio < 1.05:
            raise RuntimeError(f"Count moments inconsistent with theory: {task} {population} {mode} {mean_z} {variance_ratio}")
        entropy = -(probability*np.log(np.maximum(probability, 1e-300))).sum(1)/np.log(k)
        cell = labels+k*np.searchsorted(np.unique(noise), noise)
        residual_entropy, residual_dt, residual_rt = entropy.copy(), dt_human.copy(), rt_human.copy()
        for group in np.unique(cell):
            keep = cell == group
            residual_entropy[keep] -= residual_entropy[keep].mean()
            residual_dt[keep] -= residual_dt[keep].mean()
            residual_rt[keep] -= residual_rt[keep].mean()
        row = dict(task=task, mu0=gain, population_size=population, mode=mode, repeats_per_image=repeats, images=n,
            input_leading_frequency_r=leader_r,
            input_leading_frequency_Brier=float(np.square(lead-target).sum(1).mean()),
            mean_stochastic_softmax_r=corr(probability, target),
            mean_stochastic_softmax_Brier=float(np.square(probability-target).sum(1).mean()),
            softmax_of_mean_input_r=corr(softmax(values["mean"]/gain, axis=1), target),
            expected_input_mean_softmax_r=corr(softmax(values["expected_mean"]/gain, axis=1), target),
            average_individual_input_winner_agreement=float((lead*target).sum(1).mean()),
            deterministic_input_winner_retention=float(values["reference_leader_probability"].mean()),
            tied_repeat_fraction=float(values["tied"].mean()), all_zero_repeat_fraction=float(values["all_zero"].mean()),
            integrated_input_count_variance=float(values["variance"].mean()),
            expected_integrated_count_variance=float(values["expected_variance"].mean()),
            mean_count_theory_z=mean_z, pooled_variance_observed_over_theory=variance_ratio,
            MC_block_r_SE=float(block_r.std(ddof=1)/np.sqrt(len(block_r))),
            MC_half_r_difference=float(corr(values["block_leader"][:4].mean(0), target)-corr(values["block_leader"][4:].mean(0), target)),
            entropy_DT_image_r=corr(entropy, dt_human), entropy_RT_image_r=corr(entropy, rt_human),
            entropy_DT_within_class_noise_r=corr(residual_entropy, residual_dt),
            entropy_RT_within_class_noise_r=corr(residual_entropy, residual_rt))
        summaries.append(row)
        for level in np.unique(noise):
            use = noise == level
            by_noise.append(dict(task=task, mu0=gain, population_size=population, mode=mode,
                noise_percent=round(float(level)*100), images=int(use.sum()),
                human_correct_fraction=float(target[use][np.arange(use.sum()), labels[use]].mean()),
                input_leading_correct_probability=float(lead[use][np.arange(use.sum()), labels[use]].mean()),
                mean_stochastic_softmax_correct_probability=float(probability[use][np.arange(use.sum()), labels[use]].mean()),
                leading_frequency_r=corr(lead[use], target[use]),
                reference_winner_retention=float(values["reference_leader_probability"][use].mean()),
                theoretical_per_neuron_count_variance=float(values["expected_variance"][use].mean()),
                theoretical_per_neuron_count_mean=float(values["expected_mean"][use].mean())))
    audit = dict(rectification_expected_mean_increase_fraction=drift_numerator/drift_denominator,
                 Gaussian_negative_draw_fraction_on_active_bins=clipped_count/active_count,
                 maximum_sampled_rate_hz=max_rate, maximum_native_tick_probability=max_probability,
                 native_continuous_Poisson_variance_loss_bound=max_probability)
    return storage, summaries, by_noise, audit


def example_traces(task, capsule, image_index, population, repeats=64):
    k = len(capsule["classes"])
    raw = capsule["weighted_first_event_by_bin"][image_index]/SECONDS[:, None]
    z = normal_draws(np.full(repeats, capsule["image_keys"][image_index], dtype=np.uint64), np.arange(repeats), k)
    active = raw.sum(1) > 0
    gaussian = np.maximum(raw+SIGMA_HZ*z*active[None, :, None], 0.)
    gaussian[:, ~active] = 0.
    all_traces, raster_times, raster_cells = {}, {}, {}
    tick_edges = np.rint(np.linspace(ON_MS, OFF_MS, 31)/DT_MS).astype(int)
    n_ticks = round(600/DT_MS)
    time_ms = np.arange(n_ticks+1)*DT_MS
    for mode, rates in (("poisson_only", np.broadcast_to(raw, gaussian.shape)), ("gaussian_poisson", gaussian)):
        rng = np.random.default_rng(seed(task, image_index, f"AMPA-{mode}-M={population}"))
        carry = np.zeros((repeats, k))
        trajectory = np.zeros((repeats, n_ticks+1, k))
        bin_id = -1
        for tick in range(n_ticks):
            if tick in tick_edges[:-1]:
                bin_id += 1
            if tick_edges[0] <= tick < tick_edges[-1]:
                counts = rng.binomial(population, rates[:, bin_id]*(DT_MS/1000))/population
            else:
                counts = 0.
            carry = carry*(1-DT_MS/TAU_MS)+JUMP*counts
            trajectory[:, tick+1] = carry
        all_traces[mode+"_mean"] = trajectory.mean(0)
        all_traces[mode+"_q05"] = np.quantile(trajectory, .05, axis=0)
        all_traces[mode+"_q95"] = np.quantile(trajectory, .95, axis=0)
        all_traces[mode+"_first_8_trials"] = trajectory[:8]
        # The same uniform events couple the two illustrative afferent rasters.
        u = np.random.default_rng(seed(task, image_index, "raster_common_uniform")).random((n_ticks, k, 8))
        probability = np.zeros((n_ticks, k))
        for b, (start, stop) in enumerate(zip(tick_edges[:-1], tick_edges[1:])):
            probability[start:stop] = rates[0, b]*(DT_MS/1000)
        tt, cc, aa = np.nonzero(u < probability[:, :, None])
        raster_times[mode+"_raster_time_ms"] = tt*DT_MS
        raster_cells[mode+"_raster_afferent"] = cc*8+aa
    return dict(time_ms=time_ms, image_index=np.array(image_index), population_size=np.array(population),
                **all_traces, **raster_times, **raster_cells)


def run(task):
    start = time.monotonic()
    folder = OUT/task
    folder.mkdir(parents=True, exist_ok=True)
    previous = read(SOURCE/task/"report.json")
    source_path = SOURCE/task/"weighted_inputs.npz"
    source_hash = digest(source_path)
    with np.load(source_path, allow_pickle=False) as z:
        events = z["weighted_first_event_by_bin"]
        score = z["neural_final_score"]
        target, labels, noise = z["human_choice_fraction"], z["labels"], z["noise"]
        classes, source_ids = z["classes"], z["source_id"]
        dt_human, rt_human = z["human_DT_s"], z["human_RT_s"]
    model_path = ROOT/"output/noise_group_competition_20261120_01"/task/"pooled_zero_bias_weights.npz"
    model_hash = digest(model_path)
    with np.load(model_path, allow_pickle=False) as z:
        checkpoint, activation = z["checkpoint_sha256"], z["activation_sha256"]
    n, k = target.shape
    population = 360 if task == "3class" else 480
    capsule = dict(weighted_first_event_by_bin=events, classes=classes, source_id=source_ids,
        image_keys=image_keys(task, source_ids, noise, model_hash), bias_is_zero=np.array(True),
        nominal_noise_required=np.array(False), geometry=np.array([30, 400, 15, 15]),
        checkpoint_sha256=checkpoint, activation_sha256=activation,
        weighted_model_sha256=np.array(model_hash), source_input_sha256=np.array(source_hash),
        task=np.array(task), native_total_neurons=np.array(k*1000), native_pool_size=np.array(population),
        default_mu0=np.array(1.), default_sigma_hz=np.array(SIGMA_HZ), seed=np.array(SEED),
        dt_ms=np.array(DT_MS), stimulus_on_ms=np.array(ON_MS), stimulus_off_ms=np.array(OFF_MS),
        duration_ms=np.array(DURATION_MS), units=np.array("Hz per selective Wang neuron after dividing weighted events by bin duration; gain is applied exactly once."))
    handoff = OUT/"handoff"/task
    handoff.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(handoff/"input_capsule.npz", **capsule)
    all_summaries, all_noise, audits = [], [], {}
    primary_data = None
    for gain in GAINS:
        repeats = PRIMARY_REPEATS if gain == 1 else SENSITIVITY_REPEATS
        populations = (1, population) if gain == 1 else (population,)
        storage, summaries, noise_summary, audit = study(task, capsule, target, labels, noise,
            dt_human, rt_human, gain, repeats, populations)
        all_summaries.extend(summaries)
        all_noise.extend(noise_summary)
        audits[str(gain)] = audit
        arrays = {f"M{size}_{mode}_{name}": value for (size, mode), values in storage.items() for name, value in values.items()}
        np.savez_compressed(folder/f"mu0_{gain:g}_statistics.npz", classes=classes, source_id=source_ids,
            labels=labels, noise=noise, human_choice_fraction=target, **arrays)
        if gain == 1:
            primary_data = storage
        print(json.dumps(dict(task=task, stage="gain_complete", mu0=gain,
            metrics=[{key: row[key] for key in ("population_size", "mode", "input_leading_frequency_r", "mean_stochastic_softmax_r", "deterministic_input_winner_retention")} for row in summaries],
            audit=audit)), flush=True)
    # One high-noise, median-margin image from the first class, selected using
    # inputs only, is used for external-current traces and afferent rasters.
    ordered = np.sort(score, axis=1)
    margin = ordered[:, -1]-ordered[:, -2]
    candidates = np.flatnonzero((labels == 0) & (noise == .92))
    candidates = candidates[np.argsort(margin[candidates], kind="stable")]
    example = int(candidates[len(candidates)//2])
    np.savez_compressed(folder/"example_external_inputs.npz", classes=classes,
        source_id=np.array(source_ids[example]), true_class_id=np.array(0), noise_level=np.array(.92),
        **example_traces(task, capsule, example, population))
    bank = {"classes": classes, "image_indices_0": np.arange(n)}
    for repeat in range(8):
        bank[f"gaussian_rates_repeat_{repeat}"] = bin_rates(capsule, np.arange(n), repeat, mode="gaussian_poisson")
    bank["poisson_only_rates"] = bin_rates(capsule, np.arange(n), 0, mode="poisson_only")
    np.savez_compressed(handoff/"example_rate_bank.npz", **bank)
    csv_write(folder/"comparison.csv", all_summaries)
    csv_write(folder/"by_noise.csv", all_noise)
    report = dict(status="complete_verified", task=task, images=n, classes=classes.tolist(),
        native_population_size=population, mu0_values=list(GAINS), primary_mu0=1,
        primary_repeats=PRIMARY_REPEATS, sensitivity_repeats=SENSITIVITY_REPEATS,
        summaries=all_summaries, audits=audits,
        source_input=str(source_path), source_input_sha256=source_hash,
        source_model=str(model_path), source_model_sha256=model_hash,
        previous_analysis_source_sha256=previous["source_sha256"],
        example_image=dict(image_index=example, source_id=str(source_ids[example]), true_class=classes[0], noise=.92,
                           criterion="Median absolute input margin among first-class 92%-noise images; human responses not used."),
        protocol=dict(rate_units="Hz per selective input neuron", Gaussian_sigma_hz=SIGMA_HZ,
            Gaussian_refresh="One independent draw per image x repeat x option x visual bin (16.6/16.7 ms). Shared within an option population.",
            Poisson_streams="Independent per target neuron conditional on the option's rate; exactly the native 0.1-ms Bernoulli clock.",
            entirely_silent_visual_bins="Remain zero in all options; no added sensory input before visual activity or outside 50..550 ms.",
            negative_rates="Rectify at zero; quantify the resulting mean shift with analytic clipped-normal moments.",
            high_rates="Reject probability >1; no silent high-rate clipping.",
            mean_matched_control="Deterministic rate equal to expected rectified Gaussian rate, followed by PoissonGroup-compatible spikes.",
            gain="Shared scalar per task, all options/noises; primary 1 preserves previous scaling. Sensitivity is diagnostic, not Wang calibration.",
            leader_readout="Largest full-window input spike count/charge, uniform splitting of ties; an input-quality proxy, not a Wang decision.",
            stochastic_softmax="Mean Softmax of per-neuron counts / mu0; compares noisy evidence in the original trained score units. Not a circuit choice.",
            moment_validation="Empirical all-image means/variances versus exact binomial-with-rectified-Gaussian theory.",
            temporal_current="External AMPA only, jump .084, decay 2 ms; not membrane pA or recurrent activity."),
        Wang_network_builds=0, Wang_network_runs=0, old_weights_and_neurons_unchanged=True,
        no_new_choice_or_timing_fit=True, mu0_not_calibrated_for_Wang=True,
        comparison_code_sha256=digest(Path(__file__)), generator_code_sha256=digest(HERE/"input_generator.py"),
        runtime_s=time.monotonic()-start)
    assert digest(source_path) == source_hash and digest(model_path) == model_hash
    write(folder/"report.json", report)
    print(json.dumps(dict(task=task, stage="complete", runtime_s=report["runtime_s"])), flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("--task", choices=("3class", "4class"), required=True)
    args = parser.parse_args()
    run(args.task)


if __name__ == "__main__":
    main()
