"""Screen one causal sensory synapse depression model on exact W0 input rates."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal45_k4_fixed_total_pulse as pulse
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = pulse.OUT
PLAN = OUT / "K4_sensory_depression_physical_registration_01.json"
REPORT = OUT / "K4_sensory_depression_physical_01.json"
NATIVE_SHORT = OUT / "K4_short_sensory_pulse_CPU_01/report.json"
INTRINSIC = OUT / "K4_full_intrinsic_rival_archive_01.json"
DOI = "https://doi.org/10.1073/pnas.94.2.719"
RECOVERY_S, USE = .45, .55
NOMINAL_HZ = 40.
CONTIGUOUS_TICKS = 500
TOL = 1e-10


def design():
    prior = {"short_pulse": bind(NATIVE_SHORT), "intrinsic": bind(INTRINSIC)}
    require(prior["short_pulse"]["sha256"] == "26321e91caa18c2dd9e53e8602e029c6edbf2a218b17f3dfbac4e033e393e07a"
            and prior["intrinsic"]["sha256"] == "477a3c0761576445100862ce4210d050f8270d8a13fcceb7ffe7b07858fce90b",
            "Exact prior native and archive results required")
    refs, _, _, _, _ = pulse.focal.inputs()
    return dict(schema="goal45_K4_sensory_depression_physical_v1", source=bind(__file__),
                helpers=[bind(pulse.__file__), bind(pulse.focal.__file__)], prior=prior, physical_refs=refs,
                mechanism="One common external sensory resource per option. The mean-field resource equation is "
                          "dx/dt=(1-x)/tau-u*r*x and relative release is r*x, from x(0)=1. The same parameters "
                          "apply to every option; no target, image identifier, noise level or future rate enters release. "
                          "This is an analytic candidate for mean synaptic drive, not an implemented stochastic synapse.",
                anchor=dict(source=DOI, figure="1C", recovery_seconds=RECOVERY_S, use_fraction=USE,
                            scope="One published connection's kinetic values as an independent test point. The reduced "
                                  "resource equation omits the explicit inactive state and does not assert fitted W0 biology."),
                calibration="A single global gain equates the one-second expected release to the unmodified 40 Hz "
                            "equal control. It is determined analytically before any stimulus or outcomes. No sample gain.",
                endpoint="Exact cumulative release in the first 250 ms, full 1000 ms and final 250 ms. For each "
                         "reciprocal 92% direction also count images whose rival is uniquely leading for at least "
                         "50 consecutive ms on the native input clock. Same 560 original W0 ownTRAIN stimuli.",
                protection="A useful physical result requires a gain in reciprocal rival-leading support in both "
                           "directions, no loss of correct easy sensory leaders in any dose window, and a valid "
                           "nominal preferred rank after calibration. Native response protection would be measured "
                           "separately if warranted. Only one kinetic point, no expansion after scores.",
                scope="No fit, circuit simulation, new image paths, human outcomes or held scores. The sustained "
                      "test concerns physical expected drive, not spike rate, decision latency or Wang choices.")


def advance(rates, width, initial, use=USE):
    inverse_recovery = 1./RECOVERY_S
    decay = inverse_recovery+use*rates
    equilibrium = inverse_recovery/decay
    integrated_decay = -np.expm1(-decay*width)/decay
    integral = rates*(equilibrium*width+(initial-equilibrium)*integrated_decay)
    final = equilibrium+(initial-equilibrium)*np.exp(-decay*width)
    return integral, final


def integrate(program, lengths, use=USE):
    result = np.empty_like(program)
    state = np.ones(program.shape[:-2]+(program.shape[-1],), dtype=np.float64)
    for column, width in enumerate(lengths):
        result[..., column, :], state = advance(program[..., column, :], width, state, use=use)
    require(np.isfinite(result).all() and np.all(result >= -TOL) and np.all((state > 0.) & (state <= 1.+TOL)),
            "Nonphysical release or resource state")
    return result, state


def interval_doses(program, ticks):
    onset, end = int(ticks[0]), int(ticks[-1])
    extra = sorted({*ticks.tolist(), onset+2500, end-2500})
    edges = np.array(extra)
    bins = np.searchsorted(ticks, edges[:-1], side="right")-1
    length_s = np.diff(edges)/10000.
    raw = program[..., bins, :]
    depression, _ = integrate(raw, length_s)
    unmodified = raw*length_s[:, None]
    recovered = integrate(raw, length_s, use=0.)[0]
    np.testing.assert_allclose(recovered, unmodified, atol=1e-12, rtol=0.)
    for start, finish, name in ((onset, onset+2500, "first250"), (onset, end, "full1000"),
                                (end-2500, end, "final250")):
        inside = (edges[:-1] >= start) & (edges[1:] <= finish)
        yield name, unmodified[..., inside, :].sum(axis=-2), depression[..., inside, :].sum(axis=-2)


def native_clock(program, ticks):
    """Exact expected release in successive 0.1 ms intervals, evaluated by bin."""
    blocks = []
    state = np.ones(program.shape[:-2]+(program.shape[-1],), dtype=np.float64)
    for bin_index, n in enumerate(np.diff(ticks)):
        rate = program[..., bin_index, :]
        time = np.arange(n+1)[None, :, None]/10000.
        total, _ = advance(rate[:, None, :], time, state[:, None, :])
        blocks.append(np.diff(total, axis=1)*10000.)
        _, state = advance(rate, n/10000., state)
    return np.concatenate(blocks, axis=1)


def has_sustained_leader(program, option):
    target = program[..., option]
    competitors = np.delete(program, option, axis=-1).max(axis=-1)
    result = []
    for row in target > competitors+TOL:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        result.append(bool(np.any(edges[1::2]-edges[::2] >= CONTIGUOUS_TICKS)))
    return np.array(result)


def unique_choice(dose):
    ranked = np.sort(dose, axis=-1)
    return np.where(ranked[:, -1]-ranked[:, -2] > TOL, dose.argmax(axis=-1), -1)


def run(digest):
    cpu, wall = process_time(), perf_counter()
    receipt = bind(PLAN)
    lock = read(checked(receipt))
    require(receipt["sha256"] == digest and not REPORT.exists() and
            {k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Use the exact locked screen")
    refs, focal_stimuli, frozen, gain, ticks = pulse.focal.inputs()
    require(refs == lock["physical_refs"], "Protected W0 physical inputs changed")
    protocol = read(checked(refs["protocol"]))
    inspection = read(checked(refs["visual_inspection"]))
    _, _, samples, ids, _ = pulse.focal.sensory.frozen_inputs(inspection, protocol)
    program = frozen*gain
    frozen_equal = advance(np.array([NOMINAL_HZ]), 1., np.ones(1))[0][0]
    global_gain = float(NOMINAL_HZ/frozen_equal)
    nominal = np.full((4, len(ticks)-1, 4), NOMINAL_HZ*(1.-.256/3.))
    nominal[np.arange(4), :, np.arange(4)] = NOMINAL_HZ*(1.+.256)
    lengths = np.diff(ticks)/10000.
    nominal_after = integrate(nominal, lengths)[0].sum(1)*global_gain
    require(np.array_equal(unique_choice(nominal_after), np.arange(4)), "Nominal operating rank was lost")
    np.testing.assert_allclose(frozen_equal*global_gain, NOMINAL_HZ, rtol=0., atol=1e-12)
    reference = integrate(program[ids[:3]], lengths)[0]
    reordered = [3, 0, 2, 1]
    np.testing.assert_array_equal(integrate(program[ids[:3]][..., reordered], lengths)[0], reference[..., reordered])
    changed = program[ids[:3]].copy()
    changed[:, 7:] *= 2.
    np.testing.assert_array_equal(integrate(changed, lengths)[0][:, :7], reference[:, :7])
    np.testing.assert_array_equal(integrate(np.zeros_like(changed), lengths)[0], np.zeros_like(changed))
    choices = np.array([samples[i]["label"] for i in ids])
    easy = np.array([samples[i]["noise_level"] <= .74 for i in ids])
    require(int(easy.sum()) == 224 and len(ids) == 560, "Original easy and complete ownTRAIN scope required")
    focal_indices = {label: [i for i, s in focal_stimuli.items() if s["label"] == label] for label in pulse.focal.FOCAL}
    clock_results = {}
    for label, rival in pulse.focal.FOCAL.items():
        group = focal_indices[label]
        raw = program[group]
        expanded = np.repeat(raw, np.diff(ticks), axis=1)
        measured = native_clock(raw, ticks)*global_gain
        exact, _ = integrate(raw, np.diff(ticks)/10000.)
        np.testing.assert_allclose(measured.sum(1)/10000., exact.sum(1)*global_gain, rtol=0., atol=1e-9)
        target_dominates = np.all(raw[..., label] >= raw[..., rival]-TOL, axis=1)
        require(np.all(exact.sum(1)[target_dominates, label] >= exact.sum(1)[target_dominates, rival]-TOL),
                "Analytic pointwise-order certificate failed its numerical check")
        before, after = (has_sustained_leader(values, rival) for values in (expanded, measured))
        direction = f"{pulse.focal.archive.CLASSES[label]}_to_{pulse.focal.archive.CLASSES[rival]}"
        clock_results[direction] = dict(images=len(group),
            sustained_rival_leader_before=int(before.sum()), sustained_rival_leader_after=int(after.sum()),
            pointwise_true_dominance_images=int(target_dominates.sum()), newly_supporting=int((after & ~before).sum()),
            lost_support=int((before & ~after).sum()))

    index_by_id = {image: row for row, image in enumerate(ids)}
    windows = {}
    for name, base, altered in interval_doses(program[ids], ticks):
        altered = altered*global_gain
        old, new = unique_choice(base), unique_choice(altered)
        correct_easy = easy & (old == choices)
        ratio = np.divide(altered.sum(1), base.sum(1), out=np.zeros(len(ids)), where=base.sum(1) > TOL)
        focal = {}
        for label, rival in pulse.focal.FOCAL.items():
            positions = np.array([index_by_id[i] for i in focal_indices[label]])
            direction = f"{pulse.focal.archive.CLASSES[label]}_to_{pulse.focal.archive.CLASSES[rival]}"
            focal[direction] = dict(rival_leader_before=int((old[positions] == rival).sum()),
                                    rival_leader_after=int((new[positions] == rival).sum()),
                                    median_rival_minus_true_dose_before=float(np.median(base[positions,rival]-base[positions,label])),
                                    median_rival_minus_true_dose_after=float(np.median(altered[positions,rival]-altered[positions,label])))
        windows[name] = dict(easy_correct_sensory_leaders_before=int(correct_easy.sum()),
                             lost_correct_easy_leaders=int((correct_easy & (new != choices)).sum()),
                             total_release_ratio_active_quantiles=np.quantile(ratio[ratio > 0.], [.1,.5,.9]).tolist(),
                             reciprocal=focal)
    checks = dict(nominal_preferred_rank=True,
                  each_reciprocal_sustained_gain=all(row["sustained_rival_leader_after"] > row["sustained_rival_leader_before"]
                                                    for row in clock_results.values()),
                  no_easy_sensory_leader_losses=all(row["lost_correct_easy_leaders"] == 0 for row in windows.values()))
    result = dict(schema="goal45_K4_sensory_depression_physical_result_v1", registration=receipt, images=len(ids),
                  recovery_seconds=RECOVERY_S, use=USE, global_gain=global_gain, physical_refs=refs,
                  operating_dose=nominal_after.tolist(), sustained=clock_results, windows=windows,
                  protections=checks, supports_separate_native_control=all(checks.values()),
                  held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0, fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())
    return dict(report=save_new(REPORT, result), sustained=clock_results, protections=checks,
                easy_losses={name: row["lost_correct_easy_leaders"] for name, row in windows.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
