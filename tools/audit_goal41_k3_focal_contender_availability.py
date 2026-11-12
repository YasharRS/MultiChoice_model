"""Measure Dog dwell support on exact K3 t11 focal paths without changing decisions."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal38_k3_same_time_rivals as rivals
from tools import collect_goal41_k3_focal_repeat as collector
from tools import score_goal41_k3_focal_repeat as focal_scope
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal41_K3_t11_focal_contender_availability_v1"
NEUTRAL = focal_scope.NEUTRAL
DOG = focal_scope.DOG
RULE = {key: rivals.RULE[key] for key in (
    "dt_ms", "clock_samples", "onset_tick", "availability_gate_tick", "population_size",
    "trailing_rate_ticks", "dwell_elapsed_ticks", "dwell_samples", "strict_rolling_count_threshold",
)}
SCORE_REGISTRATION = focal_scope.OUT / "k3_focal_repeat_scoring_registration_01.json"
SCORE_SHA = "b3e674706d56b0787420a9656ccf6c8137774f2d7d1aa2e38f5fe496538e3a00"
PRIOR_RIVAL = rivals.OUTPUT / "K3_same_time_rival_bound_01.json"
PRIOR_RIVAL_SHA = "ea5ea85e38cd1ac3bd78626e6fc7c4cae1351c7caf5a6095f46463a3059d59bb"
EARLY_BINS = 7
MEASURES = (
    "unique_decision", "dog_selected", "dog_same_time_support_observed",
    "dog_same_time_support_other_winner_observed", "dog_precommit_support_observed",
    "dog_precommit_support_other_winner_observed",
)
POLICY = dict(
    scope="Only the 10 registered K3 Cow/.92 ownTRAIN sources. Retain 3 archived rotated slots at one seed "
          "and 7 complete fresh distinct-seed blocks. Padding and exact technical replay are excluded.",
    same_time="At an original unique decision tick use Goal38 same-time eligibility, which does not require "
              "a contender to be the unique leader. Require strictly above 240 trailing counts in every one "
              "of 501 ticks after the availability gate. The original winner, tick and response stay fixed.",
    precommit="A contender's first support completion uses the same dwell and gate and ends strictly "
              "before the observed unique decision tick. This is a trajectory diagnostic, not a new decision.",
    unresolved="Retain tie and timeout as separate original categories. Same-time and precommit measurements "
               "are undefined for either. Report their counts, support among unique decisions, and observed "
               "support events per all registered paths as lower fractions without imputing missing support.",
    sensory="Duration-weighted physical additional class input rates over the first 7 complete bins "
            "(50 to 283.3 ms simulation time) and all 30 bins (50 to 1050 ms). Rank is 1 plus the number "
            "of strictly stronger classes. Record equality multiplicity, all-zero programs and the Dog "
            "gap to the strongest alternative. Sensory rank is independent of realized choice.",
    uncertainty="10,000 paired source resamples and complete fresh-seed-block resamples, with a crossed "
                "sensitivity. Legacy R3 is kept fixed during seed resampling and has one physical seed. "
                "Report percentile sensitivities and the number of defined draws for conditional ratios.",
    interpretation="Dog sensory rank and sustained support are separate. Sustained support with another "
                   "native winner can motivate a competition hypothesis. Rare support leaves input versus "
                   "circuit suppression unresolved. This diagnostic selects no model or alternative readout.",
)
SOURCES = (
    Path(__file__), Path(rivals.__file__), Path(collector.__file__), Path(focal_scope.__file__),
    Path(NEUTRAL.__file__), Path(NEUTRAL.bound.archive.__file__),
    Path(focal_scope.inventory_repair.__file__), Path(focal_scope.schema_repair.__file__),
)


def archived_traces(refs, images):
    """Retain only focal raw paths while the original loader independently checks all 450."""
    focal = {image["index"]: image for image in images}
    traces = {}
    native_replay = NEUTRAL.raw_choice

    def capture(raw, selected, slot, row):
        choice, tick = native_replay(raw, selected, slot, row)
        index, repeat = row["index"], row["repeat"]
        if index in focal:
            require((index, repeat) not in traces, "A focal legacy trajectory was duplicated")
            traces[index, repeat] = (
                raw["pool_counts"][slot].copy(), raw["input_evidence"][slot].copy(),
                row["physical_native_path"], choice, tick,
            )
        return choice, tick

    with (
        patch.object(NEUTRAL.Inventory, "__init__", focal_scope.inventory_repair.inventory_init),
        patch.object(NEUTRAL, "read_proof", focal_scope.schema_repair.compatible_read),
        patch.object(NEUTRAL, "raw_choice", capture),
    ):
        sample, choices, proof = NEUTRAL.physical(refs)
    require(set(traces) == {(i, r) for i in focal for r in range(3)}
            and len(choices) == 450
            and all(all(row[key] == sample[i][key] for key in ("source_id", "label", "noise_level"))
                    for i, row in focal.items())
            and all(trace[3] == choices[r, i] for (i, r), trace in traces.items()),
            "The archived traces do not match original focal sources and responses")
    return traces, proof


def registration_inputs():
    score_ref = bind(SCORE_REGISTRATION)
    prior_rival_ref = bind(PRIOR_RIVAL)
    require(score_ref["sha256"] == SCORE_SHA and prior_rival_ref["sha256"] == PRIOR_RIVAL_SHA,
            "The original focal lock or prior rival audit changed")
    prior, _, paired, refs, images = focal_scope.original_scope()
    score_lock = read(checked(score_ref))
    require(score_lock["status"] == "sealed_before_fresh_native_scoring"
            and score_lock["focal_images"] == images and score_lock["capacity"] == prior
            and score_lock["paired_replay_registration"] == paired,
            "The independent focal bank and earlier scope do not agree")
    return dict(score_registration=score_ref, prior_rival_audit=prior_rival_ref,
                capacity=prior, paired_replay_registration=paired, frozen_inputs=refs["frozen_inputs"]), refs, images


def register(output):
    start, wall = process_time(), perf_counter()
    output = focal_scope.new_output(output)
    inputs, refs, images = registration_inputs()
    with reserve(focal_scope.capacity.probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        traces, archive_proof = archived_traces(refs, images)
    return save_new(output, dict(
        schema=SCHEMA, status="sealed_before_fresh_contender_analysis", recorded_at=now(),
        sources=[bind(path) for path in SOURCES], inputs=inputs, images=images, policy=POLICY,
        rule=RULE, measures=list(MEASURES), draws=focal_scope.DRAWS, seed=focal_scope.SEED,
        early_bins=EARLY_BINS, archival_path_preflight=len(traces), archival_replay_proof=archive_proof,
        human_targets_opened=False, fresh_outcomes_opened=False, held_outcomes_opened=False,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
    ))


def first_support(rolling, stop):
    """Return each population's first complete dwell up to and including stop."""
    start = RULE["availability_gate_tick"]
    above = rolling[:, start:stop+1] > RULE["strict_rolling_count_threshold"]
    edges = np.diff(np.pad(above.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    out = []
    for rise, fall in zip(edges == 1, edges == -1, strict=True):
        starts, ends = np.flatnonzero(rise), np.flatnonzero(fall)
        complete = starts[ends-starts >= RULE["dwell_samples"]]
        out.append(start+int(complete[0])+RULE["dwell_elapsed_ticks"] if len(complete) else None)
    return out


def inspect(counts, choice, tick):
    """Keep exact action and only describe contender support at or before that action."""
    require(counts.shape == (3, RULE["clock_samples"]) and counts.dtype.kind in "iu"
            and np.all((counts >= 0) & (counts <= RULE["population_size"])),
            "Expected integer spike counts for the three selective populations")
    if choice in (3, 4):
        return dict(choice=NEUTRAL.CLASSES[choice], decision_tick=None, same_time_eligible=None,
                    first_support_ticks=None, precommit_eligible=None, count_at_decision_tick=None)
    require(0 <= choice < 3 and RULE["availability_gate_tick"]+RULE["dwell_elapsed_ticks"] <= tick
            < RULE["clock_samples"], "A native unique decision requires a valid original completion tick")
    cumulative = counts[:, :tick+1].cumsum(axis=1, dtype=np.int64)
    rolling = cumulative.copy()
    window = RULE["trailing_rate_ticks"]
    rolling[:, window:] -= cumulative[:, :-window]
    ready = rivals.eligible_now(rolling, tick, choice)
    first = first_support(rolling, tick)
    early = [c for c, stop in enumerate(first) if stop is not None and stop < tick]
    crossing = NEUTRAL.bound.archive.first_crossings(
        rolling, RULE["availability_gate_tick"], RULE["dwell_elapsed_ticks"],
    )
    require(crossing == [tick if c == choice else -1 for c in range(3)],
            "Native unique winner or first completion changed under causal replay")
    return dict(choice=NEUTRAL.CLASSES[choice], decision_tick=tick, same_time_eligible=list(ready),
                first_support_ticks=first, precommit_eligible=early, count_at_decision_tick=rolling[:, tick].tolist())


def fresh_traces(bank, images, archive):
    fresh_choices, seeds = focal_scope.verified_grid(bank["rows"], images)
    builds = {item["batch"]: item["activity"] for item in bank["fresh_builds"]}
    require(len(bank["fresh_builds"]) == 7 and set(builds) == set(range(1, 8))
            and seeds == list(collector.EXPECTED_SEEDS.values()), "Distinct registered fresh builds required")
    by_batch = {b: [] for b in builds}
    for row in bank["rows"]:
        path = row["physical"]
        require(path["batch"] == row["repeat"]-2 and path["ref"] == bank["ref"]
                and all(path["slot"] != archive[row["index"], r][2]["slot"] for r in range(3)),
                "Fresh path departed from the exact owner, batch or independent slot")
        by_batch[path["batch"]].append(row)
    traces = {}
    for batch, activity in builds.items():
        with np.load(checked(activity), allow_pickle=False) as z:
            counts, clock, evidence = (z[key] for key in ("pool_counts", "time_ms", "input_evidence"))
            require(counts.shape == (20, 3, RULE["clock_samples"]) and evidence.shape == (20, 30, 3)
                    and np.allclose(clock, np.arange(RULE["clock_samples"])*RULE["dt_ms"], rtol=0, atol=1e-8)
                    and float(z["gain_hz"]) == collector.GAIN, "Fresh raw circuit timing or sensory transport changed")
        decoded = collector.classify(dict(pool_counts=counts, time_ms=clock), NEUTRAL.bound.archive.POLICY)
        for row in by_batch[batch]:
            index, repeat, path = row["index"], row["repeat"], row["physical"]
            slot = path["slot"]
            response = collector.endpoint(decoded, slot)
            require(response == row["response"] and np.array_equal(evidence[slot], archive[index, 0][1]),
                    "Fresh raw trajectory or sensory program does not match its verified focal bank")
            choice = focal_scope.encoded_choice(response)
            tick = -1
            if choice < 3:
                tick = round(response["L_s"]*1000/RULE["dt_ms"])+RULE["onset_tick"]
                require(0 <= tick < len(clock) and abs(clock[tick]-(response["L_s"]*1000+50.)) < 1e-8,
                        "The exact decision did not occur on its raw clock")
            traces[index, repeat] = dict(index=index, repeat=repeat, physical=path, **inspect(counts[slot], choice, tick))
    require(all(traces[row["index"], r]["choice"] == NEUTRAL.CLASSES[fresh_choices[i, r-3]]
                for i, row in enumerate(images) for r in focal_scope.FRESH_REPEATS),
            "Fresh outcome matrix changed")
    return traces, seeds


def rank(rates, widths):
    mean = np.average(rates, axis=0, weights=widths)
    return dict(mean_Hz=mean.tolist(), dog_rank=1+int(np.count_nonzero(mean > mean[DOG])),
                dog_tied_with=int(np.count_nonzero(mean == mean[DOG]))-1, all_zero=not bool(mean.any()),
                dog_minus_strongest_other_Hz=float(mean[DOG]-max(mean[0], mean[2])))


def sensory_program(refs, images, archive):
    with np.load(checked(refs["frozen_inputs"]), allow_pickle=False) as z:
        widths = z["bin_lengths_seconds"]
        rows = {int(i): (s, int(c), float(n), rate) for i, s, c, n, rate in zip(
            z["index"], z["source_ids"], z["labels"], z["noise"], z["physical_additional_rates_Hz"], strict=True,
        )}
    np.testing.assert_array_equal(
        np.rint(widths/.0001).astype(int), np.diff(np.rint(np.array(collector.BIN_BOUNDARIES)/.1).astype(int)),
    )
    output = {}
    for image in images:
        index = image["index"]
        source, label, noise, rates = rows[index]
        require((source, label, noise) == (image["source_id"], image["label"], image["noise_level"])
                and rates.shape == (30, 3) and np.isfinite(rates).all() and (rates >= 0).all()
                and all(np.allclose(archive[index, r][1]*collector.GAIN, rates, rtol=1e-15, atol=1e-13)
                        for r in range(3)), "Sensory program is not aligned to all legacy focal streams")
        output[index] = dict(early=rank(rates[:EARLY_BINS], widths[:EARLY_BINS]), full=rank(rates, widths))
    return output


def events(row):
    unique = row["decision_tick"] is not None
    chosen = row["choice"] == "dog"
    same = unique and DOG in row["same_time_eligible"]
    early = unique and DOG in row["precommit_eligible"]
    return unique, chosen, same, same and not chosen, early, early and not chosen


def fractions(values):
    counts = values.sum(axis=(-3, -2))
    shares = counts / (values.shape[-3]*values.shape[-2])
    denominator = counts[..., :1]
    conditioned = np.full(counts[..., 2:].shape, np.nan)
    np.divide(counts[..., 2:], denominator, out=conditioned, where=denominator != 0)
    return np.concatenate([shares, conditioned], axis=-1)


def summaries(archive, fresh):
    """Use whole source and fresh seed blocks; report undefined conditional draws explicitly."""
    keys = MEASURES + tuple(f"{key}_among_unique" for key in MEASURES[2:])
    rng = np.random.default_rng(focal_scope.SEED)
    n, r = fresh.shape[:2]
    source_draw = rng.integers(n, size=(focal_scope.DRAWS, n))
    seed_draw = rng.integers(r, size=(focal_scope.DRAWS, r))
    fixed_source, fixed_seed = np.arange(n)[None, :], np.arange(r)[None, :]
    points = [fractions(matrix) for matrix in (archive, fresh, np.concatenate([archive, fresh], axis=1))]
    results = {}
    for name, (sources, seeds) in dict(
        source=(source_draw, fixed_seed), fresh_seed=(fixed_source, seed_draw), crossed=(source_draw, seed_draw),
    ).items():
        old = archive[sources]
        new = fresh[sources[:, :, None], seeds[:, None, :]]
        old = np.broadcast_to(old, (new.shape[0],)+old.shape[1:])
        matrices = old, new, np.concatenate([old, new], axis=-2)
        block = {}
        for scope, matrix, point in zip(("archived_R3", "fresh_R7", "combined_R10"), matrices, points, strict=True):
            measures = {}
            for key, estimate, draws in zip(keys, point, fractions(matrix).T, strict=True):
                finite = draws[np.isfinite(draws)]
                limits = np.percentile(finite, (2.5, 97.5)).tolist() if len(finite) else None
                measures[key] = dict(estimate=float(estimate) if np.isfinite(estimate) else None,
                                     limits=limits, valid_draws=len(finite))
            block[scope] = measures
        results[name] = block
    return results


def run(registration, sha256, bank, bank_sha256, output):
    start, wall = process_time(), perf_counter()
    output = focal_scope.new_output(output)
    lock_ref, bank_ref = bind(registration), bind(bank)
    require(lock_ref["sha256"] == sha256 and bank_ref["sha256"] == bank_sha256,
            "Exact immutable assay registration and native verification are required")
    lock = read(checked(lock_ref))
    inputs, refs, images = registration_inputs()
    require(lock["schema"] == SCHEMA and lock["status"] == "sealed_before_fresh_contender_analysis"
            and lock["sources"] == [bind(path) for path in SOURCES] and lock["inputs"] == inputs
            and lock["images"] == images and lock["policy"] == POLICY and lock["rule"] == RULE
            and lock["measures"] == list(MEASURES) and lock["archival_path_preflight"] == 30
            and lock["draws"] == focal_scope.DRAWS and lock["seed"] == focal_scope.SEED
            and lock["early_bins"] == EARLY_BINS and not any(lock[key] for key in
                ("human_targets_opened", "fresh_outcomes_opened", "held_outcomes_opened")),
            "Assay policy, scope, source, or preregistration changed")
    receipt = read(checked(bank_ref))
    require(receipt["schema"] == focal_scope.BANK_SCHEMA
            and receipt["status"] == "verified_exact_t11_focal_repeat_native_bank"
            and receipt["collector_source"] == bind(collector.__file__)
            and receipt["registration"] == inputs["score_registration"] and receipt["version"] == 1
            and receipt["science_paths"] == 70 and receipt["technical_paths_counted"] == 0
            and receipt["human_outcomes_read"] is False and receipt["held_outcomes_read"] is False,
            "Require the independently verified exact-v1 full fresh bank")
    with reserve(focal_scope.capacity.probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        archive, proof = archived_traces(refs, images)
        require(proof == lock["archival_replay_proof"], "Exact legacy physical replay changed")
        sensory = sensory_program(refs, images, archive)
        fresh, seeds = fresh_traces(receipt, images, archive)
        old = {key: dict(index=key[0], repeat=key[1], physical=path, **inspect(counts, choice, tick))
               for key, (counts, _, path, choice, tick) in archive.items()}
        matrices = [np.array([[events(rows[image["index"], repeat]) for repeat in repeats] for image in images])
                    for rows, repeats in ((old, range(3)), (fresh, focal_scope.FRESH_REPEATS))]
        ranges = summaries(*matrices)
    paths = old | fresh
    sensory_rank = Counter("zero" if row["early"]["all_zero"] else str(row["early"]["dog_rank"])
                           for row in sensory.values())
    return save_new(output, dict(
        schema=SCHEMA, status="exact_focal_contender_diagnostic_complete", recorded_at=now(),
        registration=lock_ref, bank=bank_ref, archived_seed=NEUTRAL.SEED, fresh_seeds=seeds,
        choice_counts=dict(archived_R3=Counter(row["choice"] for row in old.values()),
                           fresh_R7=Counter(row["choice"] for row in fresh.values())),
        early_sensory_dog_rank_images=sensory_rank, observed_source_and_seed_sensitivity=ranges,
        images=[dict(image, sensory=sensory[image["index"]],
                     paths=[paths[image["index"], r] for r in range(10)]) for image in images],
        held_outcomes_opened=False, human_targets_opened=False, decisions_changed=False,
        new_native_runs=0, full_task_R10=False, model_promoted=False,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    lock = stages.add_parser("register")
    lock.add_argument("--output", type=Path, required=True)
    assay = stages.add_parser("run")
    for name in ("registration", "bank", "output"):
        assay.add_argument("--"+name, type=Path, required=True)
    for name in ("sha256", "bank-sha256"):
        assay.add_argument("--"+name, required=True)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    print((register if stage == "register" else run)(**args))
