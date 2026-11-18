"""Standalone sampling-design annotations for derived native R3/R10 metrics.

This sidecar does not alter endpoint coverage, scores, likelihood variances or
the bound router/GP. A seed/slot pair identifies the actual stream for an image.
Rotating slots under one master seed can yield distinct per-image circuits
without yielding ten independent-master-seed condition-average observations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


SCHEMA = "native_Wang_sampling_design_sidecar_v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(row, names, description):
    values = [row[name] for name in names if name in row]
    _require(values and all(type(value) is int and value >= 0 for value in values)
             and len(set(values)) == 1, "Consistent measured "+description+" required")
    return values[0]


def describe(rows, *, expected_image_ids=None, expected_repeat_ids=None):
    """Describe observed master seeds and per-image streams without an IID claim."""
    rows = list(rows)
    _require(rows, "Actual native endpoint metadata is required")
    indexed, by_image, by_repeat = {}, defaultdict(set), defaultdict(set)
    stream_bank = set()
    for row in rows:
        index = _integer(row, ("index",), "image index")
        repeat = _integer(row, ("repeat",), "repeat identifier")
        seed = _integer(row, ("native_seed", "seed"), "physical seed")
        slot = _integer(row, ("slot", "expected_slot"), "physical slot")
        _require((index, repeat) not in indexed, "One actual endpoint per image/repeat is required")
        indexed[index, repeat] = seed, slot
        by_image[index].add((seed, slot))
        by_repeat[repeat].add(seed)
        stream_bank.add((seed, slot))
    images = sorted(by_image) if expected_image_ids is None else list(expected_image_ids)
    repeats = sorted(by_repeat) if expected_repeat_ids is None else list(expected_repeat_ids)
    _require(images and repeats and all(type(value) is int and value >= 0 for value in [*images, *repeats])
             and len(set(images)) == len(images) and len(set(repeats)) == len(repeats),
             "Distinct nonnegative expected image/repeat identifiers required")
    complete = set(indexed) == {(index, repeat) for index in images for repeat in repeats}
    counts = [len(by_image[index]) for index in images]
    seeds = set().union(*by_repeat.values())
    disjoint = all(not by_repeat[left] & by_repeat[right]
                   for i, left in enumerate(repeats) for right in repeats[i+1:])
    distinct = complete and all(count == len(repeats) for count in counts)
    if len(repeats) == 1:
        sampling = "single_native_realization_no_repeat_variance"
        sem = "repeat_standard_error_unavailable"
        conditional = True
    elif len(seeds) == 1:
        sampling = "shared_seed_schedule_variance"
        sem = "descriptive_standard_error_across_schedule_rotations"
        conditional = True
    elif disjoint and all(len(by_repeat[repeat]) == 1 for repeat in repeats):
        sampling = "independent_seed_variance"
        sem = "standard_error_across_distinct_seed_runs_under_independence_assumption"
        conditional = False
    else:
        sampling = "mixed_or_overlapping_seed_schedule_variance"
        sem = "descriptive_standard_error_conditional_on_observed_seed_schedule"
        conditional = True
    return dict(schema=SCHEMA, actual_paths=len(indexed), expected_paths=len(images)*len(repeats),
        image_count=len(images), repeat_ids=repeats, complete_endpoint_coverage=complete,
        unique_physical_seed_count=len(seeds), physical_seeds=sorted(seeds),
        physical_seeds_by_repeat={str(repeat): sorted(by_repeat[repeat]) for repeat in repeats},
        unique_seedslot_stream_bank_size=len(stream_bank),
        unique_seedslot_perimage_min=min(counts), unique_seedslot_perimage_max=max(counts),
        unique_seedslot_perimage_histogram={str(count): number for count, number in sorted(Counter(counts).items())},
        all_images_have_distinct_actual_streams_across_repeats=distinct,
        per_image_stream_reuse_detected=any(count < len(repeats) for count in counts),
        sampling_variance_interpretation=sampling, repeat_standard_error_label=sem,
        repeat_variance_conditional_on_observed_stream_bank_or_schedule=conditional,
        iid_master_seed_assumption_empirically_established=False,
        R1_likelihood_variance_formula="sample_variance(actual_per_repeat_metric,ddof=1)",
        divide_R3_variance_by_three_for_R1_likelihood=False,
        note=("Distinct seed/slot streams for every image preserve actual repeated-path coverage. "
              "One shared master seed with slot rotations does not establish independent-seed condition-average repeats. "
              "Distinct master seeds describe the run design; they do not empirically prove IID samples."),
        scientific_scores_changed=False, human_uncertainty_described=False,
        neural_simulations_performed=0, remote_submissions=0)


def annotate_metrics(design, metrics):
    """Label native repeat summaries; preserve sample variance without /R scaling."""
    _require(design.get("schema") == SCHEMA, "Sampling-design sidecar required")
    repeats = design["repeat_ids"]
    result = {}
    for name, by_repeat in metrics.items():
        _require(set(by_repeat) == {str(repeat) for repeat in repeats}, "Every native repeat metric must match the exact observed repeat IDs")
        values = [by_repeat[str(repeat)] for repeat in repeats]
        _require(all(isinstance(value, (int, float)) and not isinstance(value, bool)
                     and math.isfinite(value) for value in values), "Finite actual native repeat metrics required")
        variance = statistics.variance(values) if len(values) > 1 else None
        result[name] = dict(actual_per_repeat_values=values, mean=statistics.fmean(values),
            sample_variance_single_repeat=variance,
            sample_standard_deviation=None if variance is None else math.sqrt(variance),
            descriptive_standard_error=None if variance is None else math.sqrt(variance/len(values)),
            standard_error_label=design["repeat_standard_error_label"],
            variance_interpretation=design["sampling_variance_interpretation"],
            conditional_on_observed_schedule=design["repeat_variance_conditional_on_observed_stream_bank_or_schedule"],
            single_repeat_likelihood_variance=variance,
            independent_master_seed_inference_not_established=not (
                design["sampling_variance_interpretation"] == "independent_seed_variance"))
    return dict(schema="native_Wang_repeat_metric_sampling_annotation_v1", sampling_design=design,
                metrics=result, scientific_scores_changed=False, remote_submissions=0)


def _pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--metrics", type=Path, help="Local JSON: metric name -> repeat ID string -> actual value")
    args = parser.parse_args()
    endpoints = _pin(args.endpoints)
    rows = json.loads(Path(endpoints["path"]).read_text(encoding="utf-8-sig"))
    expected = None if args.expected_images is None else list(range(args.expected_images))
    design = describe(rows, expected_image_ids=expected)
    report = design if args.metrics is None else annotate_metrics(design,
        json.loads(args.metrics.read_text(encoding="utf-8-sig")))
    payload = dict(report=report, endpoints=endpoints, annotation_source=_pin(__file__))
    if args.metrics is not None:
        payload["native_repeat_metrics"] = _pin(args.metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        _require(json.loads(args.output.read_text(encoding="utf-8-sig")) == payload,
                 "Existing sampling sidecar differs; choose a fresh output")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(_pin(args.output)))


if __name__ == "__main__":
    main()
