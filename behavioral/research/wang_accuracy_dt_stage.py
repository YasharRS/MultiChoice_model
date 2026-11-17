"""Compact, nested physical batches and an exact threshold scan for Wang TRAIN."""

import hashlib
import json

from behavioral.research.roshan_native_protocol import (
    ONSET_MS, RATE_WINDOW_MS, at_threshold, validate_protocol,
)
from decision.readout import causal_rates, threshold_readout


PLAN_SCHEMA = "wang_accuracy_dt_compact_phase_plan_v1"
ACTIVITY_SCHEMA = "wang_accuracy_dt_physical_activity_v1"
IMAGES_PER_CLASS = {"train40": 40, "train100": 100, "train_full": 140, "all": 180}
BATCH_SIZE = 20
NOISES = (0.68, 0.74, 0.8, 0.86, 0.92)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def compact_plan(original_plan, task, split, registration_sha256):
    """Place complete source blocks in signed, nested prefixes without outcomes."""
    _require(task in ("3class", "4class"), "Only the original three- and four-choice tasks are registered")
    n_classes = int(task[0])
    train_sources, held_sources = set(split["train_sources"]), set(split["held_sources"])
    train_indices, held_indices = set(split["train_image_ids"]), set(split["held_image_ids"])
    _require(valid_sha256(registration_sha256) and len(original_plan["repeats"]) == 10
             and not train_sources & held_sources and not train_indices & held_indices,
             "A registered, disjoint visual source split and original paired plan are required")

    first = {item["index"]: item for batch in original_plan["repeats"][0]["batches"] for item in batch}
    _require(set(first) == train_indices | held_indices == set(range(180 * n_classes)),
             "The complete original evidence index is required")
    by_source = {}
    for index, item in first.items():
        label, source = item["label"], item["source_id"]
        _require(type(label) is int and label in range(n_classes)
                 and ((source in train_sources and index in train_indices)
                      or (source in held_sources and index in held_indices)),
                 "An image's registered source split or class is inconsistent")
        by_source.setdefault(source, []).append(item)
    _require(all(len(rows) == len(NOISES) and tuple(sorted(row["noise_level"] for row in rows)) == NOISES
                 and len({row["label"] for row in rows}) == 1 for rows in by_source.values()),
             "Each original source requires five distinct noise levels within one class")

    def ordered_sources(sources, expected):
        per_class = [[source for source in sources if by_source[source][0]["label"] == label]
                     for label in range(n_classes)]
        _require(all(len(items) == expected for items in per_class), "The source split must be class balanced")
        for items in per_class:
            items.sort(key=lambda source: digest([PLAN_SCHEMA, task, registration_sha256, source]))
        return [source for label_group in zip(*per_class, strict=True) for source in label_group]

    sources = ordered_sources(train_sources, 28) + ordered_sources(held_sources, 8)
    arranged = [row["index"] for source in sources
                for row in sorted(by_source[source], key=lambda item: item["noise_level"])]
    batches = [arranged[i:i+BATCH_SIZE] for i in range(0, len(arranged), BATCH_SIZE)]
    compact_repeats, seed_occurrences = [], {}
    for repeat_id, repeat in enumerate(original_plan["repeats"]):
        current = {item["index"]: item for batch in repeat["batches"] for item in batch}
        seed = repeat["seed"]
        _require(repeat["repeat"] == repeat_id and type(seed) is int and 0 < seed < 2**32
                 and set(current) == set(first)
                 and all((row["label"], row["source_id"], row["noise_level"]) ==
                         (first[index]["label"], first[index]["source_id"], first[index]["noise_level"])
                         for index, row in current.items()),
                 "An archived seed or original frozen sensory identity changed")
        # W0 repeats reuse one physical seed, so draw a distinct slot for each
        # image on each repeat. Rotating within batches leaves every stage nested.
        shift = seed_occurrences.get(seed, 0)
        seed_occurrences[seed] = shift + 1
        slots = [indices[shift:] + indices[:shift] for indices in batches]
        compact_repeats.append(dict(repeat=repeat_id, seed=seed, batches=[
            [dict(current[index], expected_slot=slot) for slot, index in enumerate(indices)]
            for indices in slots
        ]))
    manifest = dict(schema=PLAN_SCHEMA, task=task, registration_sha256=registration_sha256,
                    batch_prefixes={phase: n * n_classes // BATCH_SIZE for phase, n in IMAGES_PER_CLASS.items()},
                    repeats_sha256=digest(compact_repeats), anchors_sha256=digest(original_plan["anchors"]))
    return dict(repeats=compact_repeats, anchors=original_plan["anchors"], phase_manifest=manifest,
                phase_manifest_sha256=digest(manifest))


def valid_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(v in "0123456789abcdef" for v in value)


def verify_compact_plan(plan, task):
    """Verify the compact contract and disjoint physical stream for each image."""
    _require(task in ("3class", "4class"), "Invalid narrowly scoped compact plan task")
    manifest = plan["phase_manifest"]
    n_classes = int(task[0])
    _require(manifest["schema"] == PLAN_SCHEMA and manifest["task"] == task
             and valid_sha256(manifest["registration_sha256"])
             and manifest["batch_prefixes"] == {
                 phase: n * n_classes // BATCH_SIZE for phase, n in IMAGES_PER_CLASS.items()}
             and digest(manifest) == plan["phase_manifest_sha256"]
             and digest(plan["repeats"]) == manifest["repeats_sha256"]
             and digest(plan["anchors"]) == manifest["anchors_sha256"],
             "The registered compact plan changed")
    memberships = {phase: set(image_ids_for_phase(plan, phase)) for phase in IMAGES_PER_CLASS}
    used_streams = {index: set() for index in memberships["all"]}
    _require(len(plan["repeats"]) == 10 and len(used_streams) == 180 * n_classes,
             "The disjoint original ten-repeat plan is required")
    for repeat_id, rep in enumerate(plan["repeats"]):
        seed = rep["seed"]
        _require(rep["repeat"] == repeat_id and type(seed) is int and 0 < seed < 2**32
                 and len(rep["batches"]) == phase_batches(plan, "all"),
                 "Incorrect compact repetition identifier")
        for phase, members in memberships.items():
            prefix = rep["batches"][:phase_batches(plan, phase)]
            rows = [row for batch in prefix for row in batch]
            _require(len(rows) == IMAGES_PER_CLASS[phase] * n_classes
                     and {row["index"] for row in rows} == members,
                     "The compact phase must keep each image in its registered nested stage")
        for batch in rep["batches"]:
            _require(len(batch) == BATCH_SIZE, "Compact worker still requires twenty isolated slots")
            for slot, row in enumerate(batch):
                streams = used_streams[row["index"]]
                _require(row["repeat"] == repeat_id and row["expected_slot"] == slot
                         and (seed, slot) not in streams,
                         "A compact repeat duplicated an image's seed and physical slot")
                streams.add((seed, slot))
    return manifest


def phase_batches(plan, phase):
    return plan["phase_manifest"]["batch_prefixes"][phase]


def image_ids_for_phase(plan, phase):
    return sorted(row["index"] for batch in plan["repeats"][0]["batches"][:phase_batches(plan, phase)]
                  for row in batch)


def physical_protocol_sha256(protocol):
    """Exclude only post-simulation threshold and decode fields from the trace key."""
    protocol = validate_protocol(protocol)
    physical = dict(schema=ACTIVITY_SCHEMA, stimulus_onset_ms=protocol["stimulus_onset_ms"],
                    stimulus_duration_ms=protocol["stimulus_duration_ms"], rate_dose=protocol["rate_dose"],
                    simulation_duration_ms=3000., dt_ms=.1)
    if "positive_control" in protocol:
        physical["positive_control"] = protocol["positive_control"]
    return digest(physical)


def activity_identity(parameters, geometry, protocol, phase_manifest_sha256):
    _require(valid_sha256(phase_manifest_sha256), "A compact phase plan digest is required")
    return digest(dict(parameters=parameters, geometry_sha256=geometry["geometry_sha256"],
                       physical_protocol_sha256=physical_protocol_sha256(protocol),
                       phase_manifest_sha256=phase_manifest_sha256))


def threshold_protocols(protocol, thresholds_hz):
    protocol = validate_protocol(protocol)
    choices = [at_threshold(protocol, threshold) for threshold in thresholds_hz]
    _require(choices and len(set(q["threshold_hz"] for q in choices)) == len(choices),
             "Require distinct registered thresholds for the exact trace")
    return {str(q["threshold_hz"]): q for q in choices}


def decode_thresholds(pool_counts, time_ms, cfg, protocol, thresholds_hz):
    """Read several strict first crossings without repeating the native simulation."""
    choices = threshold_protocols(protocol, thresholds_hz)
    rates = causal_rates(pool_counts, dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=RATE_WINDOW_MS)
    return {key: threshold_readout(rates, time_ms, threshold_hz=q["threshold_hz"], stimulus_on_ms=ONSET_MS)
            for key, q in choices.items()}
