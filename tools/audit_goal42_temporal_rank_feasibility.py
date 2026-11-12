"""Certify exact sensory temporal-pooling reach for protected K3 t11 and K4 W0."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal42_k3_conv2_increment as k3
from tools import audit_goal40_k4_reservoir_input_scope as k4
from tools import audit_goal38_k4_temporal_rival_reach as prior_k4

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal42_exact_temporal_rank_feasibility_v1"
CLOCKS = (250, 1000)
START_TICK, TICKS_PER_MS, TICK_SECONDS = 500, 10, .0001
RANK_TOL = 1e-9
CERT_TOL_SCALED = 1e-8
TOL_SIMPLEX = 1e-9
CHOICES = {"3class": ("cow", "dog", "horse"), "4class": k4.CLASSES}
EXPECTED = {"3class": (420, 84), "4class": (560, 112)}
FOCAL = {"3class": ((0, 1),), "4class": ((2, 3), (3, 2))}
ARCHIVED = {
    "K3_fixed_dose": (k3.OUT / "k3_input_accumulation_01.json",
                      "e2df4970d167b2c5bcc60314c84584b4ab4f29ceb5ce5738ff1b60918394ccd6"),
    "K4_two_epoch": (k3.WORK / "pooled_human_fit_20261111_v38/K4_temporal_rival_reach_01.json",
                      "ed0ca76259c55379bdf598ef7b8f088b48d69ecd8a8c71428d05f7668eb06381"),
    "K4_focal": (k3.WORK / "pooled_human_fit_20261112_v41/k4_focal_native_rivals_01.json",
                  "dcecdd20c6563c67ef29857c1512b633a801c7dd38435ec22722bdab6af40341"),
}
DESIGN = dict(
    input="Exact archived additional sensory Hz: protected K3 t11 and K4 W0, original source_0 ownTRAIN only.",
    clocks="Half-open 50–300 ms and 50–1050 ms physical simulation time. Every bin overlapping the fixed window has positive support, including any partially covered boundary bin.",
    primary="For every stimulus and option, maximize its minimum rate margin over all rival options using one nonnegative unit-sum weight vector over supported bins. The same temporal weights apply to every option within an image.",
    verification="Reconstruct a feasible primal temporal simplex and feasible dual rival simplex for every result. Bound optimum independently by minimum weighted primal margin and maximum dual-weighted bin margin, adding a conservative floating-point allowance.",
    classification="Uniquely reachable only if certified lower > 1e-9 Hz; unreachable at this tolerance if certified upper <= 1e-9 Hz. Otherwise indeterminate. Zero programs, equality and rank transitions are distinct.",
    fixed_reference="Reconcile the original K3 duration-weighted fixed-dose choices at both clocks, and K4 full-dose and the archived two-epoch reach against the exact same stimuli.",
    reporting="All true-class/noise cells, all options, and the fixed Cow92→Dog and Cup92↔Pear92 directions. Original already-published pooled focal choice rates are loaded only after sensory certificate freeze.",
    limitations="The per-image optimizer is an optimistic bound on deterministic unique leader rank for shared nonnegative linear sensory pooling. Positive reach does not demonstrate a single causal shared policy, behavioral fit, or a bound on full Wang, stochastic choices, temporal dynamics or noise.",
)


def plan():
    refs = k3.inputs()
    return dict(schema=SCHEMA, status="locked_before_rates_or_human_aggregates", design=DESIGN,
                source_files=[bind(path) for path in (__file__, k3.__file__, k4.__file__, prior_k4.__file__)],
                original_protocol=refs["protocol"], k3_source_scope=refs["t11_scope"], k3_sample_plan=refs["worker_plan"],
                k3_frozen_rates=refs["frozen_t11_rates"], k4_visual_inspection=k3.fixed(*k4.FILES["visual_inspection"]),
                deferred_aggregate_and_parity_sources=sorted(ARCHIVED),
                clocks_from_onset_ms=list(CLOCKS), source_0_only=True, held_outcomes_allowed=False)


def register(output):
    return save_new(k3.fresh(output), dict(**plan(), recorded_at=now()))


def window_overlap(ticks, window):
    require(len(ticks) == 31 and ticks[0] == START_TICK and ticks[-1] == START_TICK + 1000*TICKS_PER_MS
            and np.all(np.diff(ticks) > 0) and window in CLOCKS, "Original 30-bin physical window required")
    overlap = np.clip(START_TICK + window*TICKS_PER_MS - ticks[:-1], 0, np.diff(ticks))
    require(overlap.sum() == window*TICKS_PER_MS, "Window does not close on the exact physical clock")
    return overlap


def roundoff(gaps):
    return 16. * np.finfo(np.float64).eps * max(gaps.shape) * max(1., float(np.max(np.abs(gaps))))


def certificate(gaps, weights, rivals):
    require(gaps.ndim == 2 and np.isfinite(gaps).all() and len(gaps) and gaps.shape[1] >= 2,
            "A finite per-bin gap against each rival is required")
    require(weights.shape == (len(gaps),) and rivals.shape == (gaps.shape[1],)
            and np.isfinite(weights).all() and np.isfinite(rivals).all()
            and np.all(weights >= 0.) and np.all(rivals >= 0.)
            and abs(weights.sum()-1.) <= TOL_SIMPLEX and abs(rivals.sum()-1.) <= TOL_SIMPLEX,
            "Infeasible primal or dual simplex")
    slack = roundoff(gaps)
    lower = float(np.min((weights / weights.sum()) @ gaps) - slack)
    upper = float(np.max(gaps @ (rivals / rivals.sum())) + slack)
    require(lower <= upper and upper-lower <= CERT_TOL_SCALED*max(1., float(np.max(np.abs(gaps)))),
            "Primal and dual fail the independent gap certificate")
    return np.array([lower, upper])


def optimize(gaps):
    """Use a direct saddle-point certificate where possible, else solve one LP."""
    lows = gaps.min(axis=1)
    highs = gaps.max(axis=0)
    row, col = int(lows.argmax()), int(highs.argmin())
    rows, cols = gaps.shape
    if highs[col]-lows[row] <= roundoff(gaps):
        w = np.eye(rows)[row]
        q = np.eye(cols)[col]
        return w, q, certificate(gaps, w, q), False
    scale = max(1., float(np.max(np.abs(gaps))))
    c = np.r_[np.zeros(rows), -1.]
    result = linprog(c, A_ub=np.c_[-gaps.T/scale, np.ones(cols)], b_ub=np.zeros(cols),
                     A_eq=np.r_[np.ones(rows), 0.][None], b_eq=[1.],
                     bounds=[(0., None)] * rows + [(None, None)], method="highs-ds",
                     options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    require(result.success, f"Temporal rank LP failed: {result.message}")
    w, q = result.x[:-1], -result.ineqlin.marginals
    require(np.min(w) >= -TOL_SIMPLEX and np.min(q) >= -TOL_SIMPLEX
            and abs(w.sum()-1.) <= TOL_SIMPLEX and abs(q.sum()-1.) <= TOL_SIMPLEX, "LP witness violates simplex")
    w, q = np.maximum(w, 0.), np.maximum(q, 0.)
    w, q = w/w.sum(), q/q.sum()
    bounds = certificate(gaps, w, q)
    optimum = -float(result.fun)*scale
    require(bounds[0] - CERT_TOL_SCALED*scale <= optimum <= bounds[1] + CERT_TOL_SCALED*scale,
            "Optimizer value falls outside independently verified bounds")
    return w, q, bounds, True


def physical_inputs(lock):
    refs = k3.inputs()
    samples, ids, _ = k3.scope_metadata(refs)
    ticks = np.rint(np.linspace(START_TICK, START_TICK + 10000, 31)).astype(np.int64)
    with np.load(checked(lock["k3_frozen_rates"]), allow_pickle=False) as z:
        rates = z["physical_additional_rates_Hz"]
        np.testing.assert_array_equal(z["index"], ids)
        np.testing.assert_allclose(z["bin_lengths_seconds"], np.diff(ticks) * TICK_SECONDS, atol=1e-15, rtol=0.)
        for field, name in (("labels", "label"), ("noise", "noise_level"), ("source_ids", "source_id")):
            np.testing.assert_array_equal(z[field], [samples[i][name] for i in ids])
    protocol = read(checked(lock["original_protocol"]))
    inspection = read(checked(lock["k4_visual_inspection"]))
    ev4, gain4, samples4, ids4, ticks4 = k4.frozen_inputs(inspection, protocol)
    np.testing.assert_array_equal(ticks4, ticks)
    tasks = {"3class": (rates, samples, ids), "4class": (ev4[ids4]*gain4, samples4, np.asarray(ids4))}
    result = {}
    for task, (values, rows, subset) in tasks.items():
        selected = [rows[i] for i in subset]
        labels, noise, sources = (np.array([row[field] for row in selected]) for field in ("label", "noise_level", "source_id"))
        fold = protocol["tasks"][task]["folds"]["source"][0]
        n, n_sources = EXPECTED[task]
        require(values.shape == (n, 30, len(CHOICES[task])) and np.isfinite(values).all() and np.all(values >= 0.)
                and len(set(subset)) == n and len(set(sources)) == n_sources
                and set(sources) == set(fold["train_ids"]) and not set(sources) & set(fold["validation_ids"])
                and len(set(zip(sources, noise, strict=True))) == n, "Original ownTRAIN rate and source coverage differs")
        result[task] = dict(rates=values, ids=subset, labels=labels, noise=noise, sources=sources)
    return ticks, result


def gaps_for(rates, label):
    rivals = np.arange(rates.shape[1]) != label
    return rates[:, label, None] - rates[:, rivals]


def calculate(tasks, ticks):
    result = {"ticks": ticks, "windows_from_onset_ms": np.array(CLOCKS)}
    lp = 0
    for task, data in tasks.items():
        rates = data["rates"]
        n, bins, classes = rates.shape
        primal = np.zeros((n, len(CLOCKS), classes, bins))
        dual = np.empty((n, len(CLOCKS), classes, classes-1))
        bounds = np.empty((n, len(CLOCKS), classes, 2))
        for horizon, window in enumerate(CLOCKS):
            support = window_overlap(ticks, window) > 0
            for sample in range(n):
                for label in range(classes):
                    gaps = gaps_for(rates[sample, support], label)
                    w, q, limits, used_lp = optimize(gaps)
                    primal[sample, horizon, label, support] = w
                    dual[sample, horizon, label] = q
                    bounds[sample, horizon, label] = limits
                    lp += int(used_lp)
        for key, array in (("ids", data["ids"]), ("primal", primal), ("dual", dual), ("bounds", bounds)):
            result[f"{task}_{key}"] = array
    return result, lp


def verify_saved(path, tasks, ticks):
    """Replay the numerical certificate without optimizing or reading outcomes."""
    result, count, largest_gap = {}, 0, 0.
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ticks"], ticks)
        np.testing.assert_array_equal(z["windows_from_onset_ms"], CLOCKS)
        for task, data in tasks.items():
            rates = data["rates"]
            n, bins, classes = rates.shape
            np.testing.assert_array_equal(z[f"{task}_ids"], data["ids"])
            primal, dual, bounds = (z[f"{task}_{key}"] for key in ("primal", "dual", "bounds"))
            require(primal.shape == (n, len(CLOCKS), classes, bins)
                    and dual.shape == (n, len(CLOCKS), classes, classes-1)
                    and bounds.shape == (n, len(CLOCKS), classes, 2), "Serialized witness shapes differ")
            for horizon, window in enumerate(CLOCKS):
                support = window_overlap(ticks, window) > 0
                require(np.all(primal[:, horizon, :, ~support] == 0.), "Weight leaked outside the registered window")
                for sample in range(n):
                    for label in range(classes):
                        w = primal[sample, horizon, label, support]
                        q = dual[sample, horizon, label]
                        computed = certificate(gaps_for(rates[sample, support], label), w, q)
                        np.testing.assert_array_equal(computed, bounds[sample, horizon, label])
                        largest_gap = max(largest_gap, float(computed[1]-computed[0]))
                        count += 1
            result[task] = bounds
    require(count == 7000, "Exact 7,000 per-option temporal certificates required")
    return result, count, largest_gap


def compare_archives(tasks, ticks, bounds):
    refs = {key: k3.fixed(*spec) for key, spec in ARCHIVED.items()}
    old3, old4, focal4 = (read(checked(refs[key])) for key in ARCHIVED)
    require(not old3["held_outcomes_opened"] and not old3["human_rows_opened"]
            and not old4["held_outcomes_read"] and not old4["raw_human_rows_read"]
            and not focal4["held_outcomes_read"] and not focal4["raw_human_rows_opened"],
            "Only published ownTRAIN pooled descriptions may be used")
    d3, d4 = tasks["3class"], tasks["4class"]
    d3_rows = {row["index"]: row for row in old3["paths"]}
    require(set(d3_rows) == set(d3["ids"]), "Original K3 fixed dose covers different stimuli")
    direct = {task: [] for task in tasks}
    for horizon, window in enumerate(CLOCKS):
        width = window_overlap(ticks, window)
        for task, data in tasks.items():
            rates = data["rates"]
            dose = np.einsum("ntk,t->nk", rates, width*TICK_SECONDS)
            lead = dose.max(axis=1, keepdims=True) - dose <= 1e-12
            zero = dose.max(axis=1) <= 1e-12
            winners = np.where(zero, rates.shape[2]+1, np.where(lead.sum(axis=1) == 1, lead.argmax(axis=1), rates.shape[2]))
            direct[task].append(winners)
            require(np.all(bounds[task][:, horizon][lead & (lead.sum(1) == 1)[:, None] & ~zero[:, None], 1]
                           >= -RANK_TOL), "Fixed uniform temporal choice incompatible with its feasibility bound")
        key = ("gate_300_ms", "input_off_1050_ms")[horizon]
        archived = []
        for i in d3["ids"]:
            saved = d3_rows[int(i)]
            archived.append(saved[key]["choice"])
        np.testing.assert_array_equal(direct["3class"][horizon], archived)
    early_width = np.clip(5000-np.r_[0, np.cumsum(np.diff(ticks))[:-1]], 0, np.diff(ticks))
    late_width = np.diff(ticks)-early_width
    two_epoch = np.empty((len(d4["ids"]), len(CHOICES["4class"])), dtype=bool)
    old_direct = np.empty_like(two_epoch)
    for i, rates in enumerate(d4["rates"]):
        early = early_width @ rates / 5000.
        late = late_width @ rates / 5000.
        two_epoch[i], margins = prior_k4.affine_reach(early, late)
        old_direct[i], _, _ = prior_k4.temporal_input(rates)
        require(np.all(bounds["4class"][i, 1, margins > 2*RANK_TOL, 1] >= margins[margins > 2*RANK_TOL] - RANK_TOL),
                "Archived two-epoch feasible schedule exceeds full supported temporal optimum")
    for cell in old4["cells"]:
        label = CHOICES["4class"].index(cell["true_class"])
        select = (d4["labels"] == label) & (d4["noise"] == cell["noise"])
        require(int(select.sum()) == 28, "Original K4 archived cell support differs")
        for option, old in cell["alternatives"].items():
            column = CHOICES["4class"].index(option)
            require(int(two_epoch[select, column].sum()) == old["optimistic_two_epoch"]["rival_eligible_images"]
                    and int(old_direct[select, column].sum()) == old["fixed_dose"]["rival_eligible_images"],
                    "Archived K4 two-epoch or fixed-dose count failed parity")
    human = {}
    for task, pairs in FOCAL.items():
        for label, option in pairs:
            name = CHOICES[task][label]+"_to_"+CHOICES[task][option]
            if task == "3class":
                counts = old3["owned_Cow92"]
                human[task, label, option] = (counts["human_counts"][option], counts["human_observations"])
            else:
                cell = focal4["focal"][name]
                human[task, label, option] = (cell["published_human_reciprocal_choices"], cell["published_human_observations"])
    return refs, direct, two_epoch, human


def summarize(tasks, bounds, direct, two_epoch, human):
    reports, focal = {}, {}
    for task, data in tasks.items():
        labels, noise, rates = (data[key] for key in ("labels", "noise", "rates"))
        choices = CHOICES[task]
        rows = []
        for label, stimulus in enumerate(choices):
            for level in k3.probe.LEVELS:
                select = (labels == label) & (noise == level)
                require(int(select.sum()) == 28, "Every original class/noise cell has 28 owned stimuli")
                stages = {}
                for horizon, window in enumerate(CLOCKS):
                    limits = bounds[task][select, horizon]
                    upper, lower = limits[..., 1], limits[..., 0]
                    yes, no = lower > RANK_TOL, upper <= RANK_TOL
                    stage = dict(reachable_images=dict(zip(choices, yes.sum(axis=0).tolist(), strict=True)),
                                 indeterminate_images=dict(zip(choices, (~(yes | no)).sum(axis=0).tolist(), strict=True)),
                                 fixed_dose_choices={name: int((direct[task][horizon][select] == option).sum())
                                                     for option, name in enumerate((*choices, "tie", "zero_input"))})
                    if task == "4class" and window == 1000:
                        stage["archived_two_epoch_reachable_images"] = dict(zip(choices, two_epoch[select].sum(axis=0).tolist(), strict=True))
                    stages[str(window)] = stage
                rows.append(dict(true_class=stimulus, noise=level, images=int(select.sum()), windows_ms=stages))
                if level == .92:
                    for focal_label, option in FOCAL[task]:
                        if label != focal_label:
                            continue
                        name = choices[option]
                        observed, n = human[task, label, option]
                        require(n == 560, "Original published human focal denominator differs")
                        focal[task+"_"+stimulus+"_to_"+name] = dict(
                            stimuli=int(select.sum()), human_choices=observed, human_observations=n,
                            human_choice_share=observed/n,
                            sensory_reachable_images={ms: row["reachable_images"][name] for ms, row in stages.items()},
                            sensory_indeterminate_images={ms: row["indeterminate_images"][name] for ms, row in stages.items()},
                            fixed_dose_choices={ms: row["fixed_dose_choices"][name] for ms, row in stages.items()},
                            archived_two_epoch_reachable_images=stages["1000"].get("archived_two_epoch_reachable_images", {}).get(name),
                        )
        reports[task] = dict(images=len(rates), zero_whole_programs=int((rates.max(axis=(1, 2)) == 0).sum()), cells=rows)
    return reports, focal


def run(registration, digest, output):
    start, wall = process_time(), perf_counter()
    output = k3.fresh(output)
    receipt = k3.fixed(registration, digest)
    lock = read(checked(receipt))
    require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(), "Prospective lock differs")
    certificates = k3.fresh(output.with_name(output.stem+"_certificates.npz"))
    pretarget = k3.fresh(output.with_name(output.stem+"_pretarget.json"))
    with reserve(k3.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        ticks, tasks = physical_inputs(lock)
        witnesses, used_lp = calculate(tasks, ticks)
        with certificates.open("xb") as stream:
            np.savez_compressed(stream, **witnesses)
        del witnesses
        bounds, certificate_count, max_gap = verify_saved(certificates, tasks, ticks)
        frozen = save_new(pretarget, dict(
            registration=receipt, certificate_archive=bind(certificates), count=certificate_count,
            largest_certified_gap_hz=max_gap, explicit_LP_calls=used_lp, human_aggregates_opened=False,
            task_rate_hashes={task:k3.seal_array(data["rates"]) for task,data in tasks.items()}, recorded_at=now(),
        ))
        refs, direct, old_two, human = compare_archives(tasks, ticks, bounds)
        reports, focal = summarize(tasks, bounds, direct, old_two, human)
    return save_new(output, dict(
        schema=SCHEMA, status="verified_ownTRAIN_sensory_rank_bounds", registration=receipt, before_aggregate_freeze=frozen,
        published_aggregate_and_parity_sources=refs, tasks=reports, focal=focal,
        fixed_K3_dose_reconciled_both_windows=True, archived_K4_two_epoch_and_full_dose_reconciled=True,
        all_certificates_independently_replayed=certificate_count, raw_human_rows_opened=False, held_outcomes_opened=False,
        new_fits=0, new_native_paths=0, model_promoted=False, human_fit_accepted=False,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("register").add_argument("--output", type=Path, required=True)
    scoring = modes.add_parser("run")
    scoring.add_argument("--registration", type=Path, required=True)
    scoring.add_argument("--sha256", required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.mode == "register" else run(args.registration, args.sha256, args.output))
