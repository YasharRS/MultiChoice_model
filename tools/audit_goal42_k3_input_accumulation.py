"""Compare exact K3 t11 sensory accumulation with preserved neural and counter choices."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time
import json

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal42_k3_dual_contender_trigger as trigger
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = trigger.WORK
FOCAL = trigger.FOCAL
PRIOR = trigger.prior
COLLECTOR = PRIOR.collector
SCHEMA = "goal42_K3_t11_fixed_input_accumulation_v1"
CACHE = WORK / "coupled_column_wang_20261106" / "goal36_attribution_cache_overlap_20261110_01.json"
CACHE_SHA = "fd9b602cf0ac2964d4b394b29ad5974c6980a7edc3bd2cdee8b694d7fd896b56"
FOCAL_SCORE = FOCAL.OUT / "k3_focal_repeat_diagnostic_01.json"
FOCAL_SHA = "04ed937c643603f001c7fc31b118447304bc3fcd9bcd67dc3746ea5ac0c8e4c7"
CHOICE_CELLS = WORK / "pooled_human_fit_20261112_v40" / "k3_jsd_components_01.json"
CELLS_SHA = "cf65389640867271d2f05d88e42be08eaf8b5bb06fe1d7a6bcaebe5755cf4542"
DUAL_REPORT = trigger.OUT / "k3_dual_contender_trigger_01.json"
DUAL_SHA = "41939e483615e68b2f382d7a3d5cd2b811a1d0f9ab07608d1366cfbd51967006"

DT_MS = .1
BOUNDARIES = np.rint(np.array(COLLECTOR.BIN_BOUNDARIES) / DT_MS).astype(np.int64)
TOLERANCE = 1.e-12
DOG = PRIOR.DOG
CLASSES = tuple(trigger.NEUTRAL.CLASSES)
FIXED = {"gate_300_ms": 3000, "input_off_1050_ms": 10500}
RULE = dict(
    clock_ms="Physical simulation time. Exact half-open overlap of each existing 0.1 ms bin with "
             "[50 ms, stop), clipped at input-off. No onset shift or temporal reweighting.",
    main_endpoints_ticks=FIXED, input_bin_boundaries_ticks=BOUNDARIES.tolist(),
    decision="Compare accumulated expected added sensory events per recipient neuron from saved Hz. "
             "Unique largest wins. A positive tied maximum yields a tie, and zero dose yields no evidence.",
    equality_tolerance_expected_events=TOLERANCE,
    native_commit="Secondary descriptive horizon at actual unmodified R0 native commit. No value "
                  "for ties or omissions and no fitted clock. This horizon is unavailable to a standalone predictor.",
    archived_counter="Read the four already-measured Bernoulli count bounds only on the 60 verified "
                     "same-head/gain/contrast R0 slot overlaps. Do not select a bound or resimulate. "
                     "Its random uniforms are independent of the native circuit spike process.",
    interpretation="Direct deterministic expected-dose arithmetic is distinct from a stochastic bound "
                   "race and from deleting recurrence in the same spiking circuit.",
)


def sources():
    return [bind(p) for p in (Path(__file__), Path(trigger.__file__), *PRIOR.SOURCES)]


def inputs():
    scope, _, _ = PRIOR.registration_inputs()
    return dict(frozen=scope["frozen_inputs"], native_detector=trigger.fixed_ref(DUAL_REPORT, DUAL_SHA),
                old_counter_overlap=trigger.fixed_ref(CACHE, CACHE_SHA),
                prior_focal_totals=trigger.fixed_ref(FOCAL_SCORE, FOCAL_SHA),
                prior_owned_cell_totals=trigger.fixed_ref(CHOICE_CELLS, CELLS_SHA))


def register(output):
    return save_new(trigger.output_path(output), dict(
        schema=SCHEMA, status="fixed_clock_rule_registered", recorded_at=now(),
        rule=RULE, inputs=inputs(), sources=sources(), no_fit=True,
        human_rows_opened=False, held_outcomes_opened=False,
    ))


def accumulate(rates, stop, boundaries=BOUNDARIES):
    widths = np.clip(stop-boundaries[:-1], 0, np.diff(boundaries))
    dose = (widths*(DT_MS/1000.)) @ rates
    lead = np.flatnonzero(np.max(dose)-dose <= TOLERANCE)
    status = 4 if np.max(dose) <= TOLERANCE else 3 if len(lead) > 1 else int(lead[0])
    ranks = 1 + (dose[None, :] - dose[:, None] > TOLERANCE).sum(axis=1)
    return dict(choice=status, ranks=ranks.tolist(), expected_events_per_neuron=dose.tolist())


def encode(row):
    choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
    require((choice in range(3) and not (tie or timeout))
            or (choice == -1 and (bool(tie) != bool(timeout))), "Invalid archived simple counter endpoint")
    return 3 if tie else 4 if timeout else choice


def old_race(ref, identity, r0):
    coverage = read(checked(ref))
    require(coverage["schema"] == "goal36_attribution_cache_overlap_v1"
            and coverage["k3_off"]["reusable_exact_paths"] == 0,
            "Existing exact overlap proof changed")
    counter = coverage["k3_neutral_counter"]
    archive = read(checked(counter["archive"]))
    checked(counter["uniform_template"])
    eligible = set(counter["paired_r0_indices"])
    head = coverage["k3_off"]["current_t11_head"]
    require(len(eligible) == 60 and eligible <= set(r0) and len(counter["settings"]) == 4
            and archive["stream_template"] == counter["uniform_template"], "Old paired counter scope changed")
    records = {}
    for candidate in counter["settings"]:
        point = candidate["point"]
        bound = point["setting"]["bound"]
        require(candidate in archive["entries"] and point["point_type"] == "exact_native_input"
                and point["setting"] == dict(gain=16., contrast=.25, bound=bound)
                and candidate["mapping_sha256"] == head and bound in (8,32,64,128),
                "Unexpected archived count model")
        values = {}
        with checked(candidate["endpoint"]).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                idx = row["index"]
                if row["repeat"] != 0 or idx not in eligible:
                    continue
                saved = identity[idx]
                require(idx not in values and row["evidence_case"] == "source_0"
                        and row["mapping_sha256"] == head and row["setting"] == point["setting"]
                        and row["full_native_Wang"] is False
                        and row["CPU_stream_template_sha256"] == counter["uniform_template"]["sha256"]
                        and (row["source_id"],row["label"],row["noise_level"],row["slot"])
                        == (saved["source"],saved["label"],saved["noise"],r0[idx]["physical"]["slot"]),
                        "Counter observation or matched native slot changed")
                values[idx] = encode(row)
        require(set(values) == eligible, "Counter overlap incomplete")
        records[str(bound)] = values
    return records


def response_counts(values):
    counts = Counter(values)
    return {name: counts[c] for c, name in enumerate(CLASSES)}


def paired_summary(records, options, native):
    paired = list(zip(records, options, native, strict=True))
    return dict(paths=len(paired), native=response_counts(c for _, _, c in paired),
                comparator=response_counts(c for _, c, _ in paired),
                agrees=sum(simple == actual for _, simple, actual in paired),
                native_correct=sum(r["label"] == actual for r, _, actual in paired),
                comparator_correct=sum(r["label"] == simple for r, simple, _ in paired),
                native_correct_to_comparator_error=sum(r["label"] == actual and simple != actual
                                                       for r, simple, actual in paired),
                native_error_to_comparator_correct=sum(r["label"] != actual and simple == r["label"]
                                                       for r, simple, actual in paired))


def view(rows, measures):
    result = {}
    for measure in measures:
        comparable = [row for row in rows if row[measure] is not None]
        result[measure] = dict(
            **paired_summary(comparable, (r[measure]["choice"] for r in comparable),
                             (r["native_choice"] for r in comparable)),
            dog_ranks=dict(Counter(str(r[measure]["ranks"][DOG]) for r in comparable)),
        )
    return result


def run(registration, sha256, output):
    start, wall = process_time(), perf_counter()
    output = trigger.output_path(output)
    lock_ref = trigger.fixed_ref(registration, sha256)
    lock = read(checked(lock_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "fixed_clock_rule_registered"
            and lock["rule"] == RULE and lock["inputs"] == inputs() and lock["sources"] == sources(),
            "Fixed input comparison registration changed")
    refs = lock["inputs"]
    dual = read(checked(refs["native_detector"]))
    require(dual["status"] == "fixed_detector_easy_exposure_rejected_native_dispatch"
            and not dual["human_rows_opened"] and not dual["held_outcomes_opened"],
            "Exact archived native alignment required")
    r0 = {r["index"]: r for r in dual["paths"]["owned_R0"]}
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        with np.load(checked(refs["frozen"]), allow_pickle=False) as z:
            np.testing.assert_array_equal(np.rint(z["bin_lengths_seconds"]/(DT_MS/1000.)).astype(int),
                                          np.diff(BOUNDARIES))
            rows = {}
            for index, source, label, noise, rates in zip(z["index"], z["source_ids"], z["labels"],
                    z["noise"], z["physical_additional_rates_Hz"], strict=True):
                idx = int(index)
                native = r0[idx]
                choice, tick = native["choice_index"], native["commit_tick"]
                require(idx not in rows and native["label"] == label and native["noise"] == noise
                        and rates.shape == (30,3) and np.isfinite(rates).all() and (rates >= 0).all(),
                        "Exact frozen image and sensory schedule mismatch")
                rows[idx] = dict(index=idx, source=str(source), label=int(label), noise=float(noise),
                                 native_choice=choice,
                                 **{k: accumulate(rates, stop) for k, stop in FIXED.items()},
                                 at_native_commit=accumulate(rates, tick) if choice < 3 else None)
        require(set(rows) == set(r0) and len(rows) == 420, "OwnTRAIN rate and R0 coverage mismatch")
        counters = old_race(refs["old_counter_overlap"], rows, r0)
    focal = read(checked(refs["prior_focal_totals"]))
    choice_cells = read(checked(refs["prior_owned_cell_totals"]))
    require(not focal["held_outcomes_read"] and not focal["raw_human_rows_read"]
            and not choice_cells["held_outcomes_read"], "Only previously sealed ownTRAIN aggregate counts")
    human_focal = focal["human_focal_response_counts"]
    human_cell, = (r for r in choice_cells["focal_cells"] if (r["label"],r["noise"]) == (0,.92))
    measures = (*FIXED, "at_native_commit")
    all_rows = list(rows.values())
    focal_rows = [r for r in all_rows if (r["label"],r["noise"]) == (0,.92)]
    fresh = [dict(rows[r["index"]], native_choice=r["choice_index"])
             for r in dual["paths"]["focal_R7"]]
    unique_fresh = {r["index"]:r for r in fresh}
    require(len(focal_rows) == 28 and len(unique_fresh) == 10 and len(fresh) == 70,
            "Exact fresh and owned Cow92 scope changed")
    fresh_results = view(fresh, FIXED)
    unique_fresh_results = view(list(unique_fresh.values()), FIXED)
    for value in unique_fresh_results.values():
        del value["native"], value["agrees"], value["native_correct"]
        del value["native_correct_to_comparator_error"], value["native_error_to_comparator_correct"]
    easy = {.68,.74}
    old = {}
    for bound, values in counters.items():
        eligible = [rows[idx] for idx in values]
        old[bound] = dict(total=paired_summary(eligible, values.values(),
                                               (r["native_choice"] for r in eligible)),
                          cow92=paired_summary([r for r in eligible if (r["label"],r["noise"]) == (0,.92)],
                                               [c for idx,c in values.items()
                                                if (rows[idx]["label"],rows[idx]["noise"]) == (0,.92)],
                                               [r["native_choice"] for r in eligible
                                                if (r["label"],r["noise"]) == (0,.92)]))
    return save_new(output, dict(
        schema=SCHEMA, status="verified_fixed_input_comparators_descriptive", recorded_at=now(),
        registration=lock_ref, owned_R0=view(all_rows, measures),
        owned_Cow92=dict(results=view(focal_rows, measures), human_counts=human_cell["human_counts"],
                        human_observations=human_cell["human_observations"]),
        fresh_Cow92=dict(results=fresh_results, input_only_unique_images=unique_fresh_results,
                         human_counts=human_focal, human_observations=focal["human_observations"]),
        easy_R0={f"{CLASSES[c]}/{n}":view([r for r in all_rows if (r["label"],r["noise"]) == (c,n)], measures)
                 for c in range(3) for n in sorted(easy)},
        archived_counter_60=old, paths=all_rows, human_rows_opened=False, held_outcomes_opened=False,
        fitted_parameters=0, newly_simulated_paths=0, winner_selected=False, model_promoted=False,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    stage.add_parser("register").add_argument("--output", type=Path, required=True)
    assay = stage.add_parser("run")
    assay.add_argument("--registration", type=Path, required=True)
    assay.add_argument("--sha256", required=True)
    assay.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    method = args.pop("stage")
    print((register if method == "register" else run)(**args))
