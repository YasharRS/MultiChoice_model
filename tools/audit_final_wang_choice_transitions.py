"""Attribute original native choice guard changes to paired v49 path transitions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from behavioral.research import final_wang_native
from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools import build_final_wang_candidates as builder
from tools import final_wang_notebook_diagnosis as diagnosis
from tools import score_final_wang_additive_dt as scorer
from tools.propose_final_wang_fit import bind, checked, measurement_circuit, require, save


SCHEMA = "final_wang_paired_choice_transition_audit_v1"
REPEATS = 3
FOCAL = {"3class": (("cow", "dog"),), "4class": (("cup", "pear"), ("pear", "cup"))}
TOL = 1e-12


def response(row, k):
    if row["tie"]:
        return k
    if row["timeout"]:
        return k + 1
    return row["choice"]


def transitions(reference, challenger, k):
    cells = defaultdict(lambda: np.zeros((k + 2, k + 2), dtype=int))
    for key, old in reference.items():
        new = challenger[key]
        group = old["noise_level"], old["label"]
        cells[group][response(old, k), response(new, k)] += 1
    return cells


def cell_result(matrix, true_label, human):
    n = int(matrix.sum())
    before, after = matrix.sum(axis=1), matrix.sum(axis=0)
    gains, losses = after - matrix.diagonal(), before - matrix.diagonal()
    signed = after - before
    require(n > 0 and np.array_equal(gains - losses, signed), "Invalid paired outcome accounting")
    return dict(paired_paths=n, counts=matrix.tolist(), reference_counts=before.tolist(),
                challenger_counts=after.tolist(), signed_outcome_inflow=gains.tolist(),
                signed_outcome_outflow=(-losses).tolist(), net_outcome_count_change=signed.tolist(),
                correct_count_change=int(signed[true_label]),
                accuracy_MAE_change=float(abs(after[true_label] / n - human[true_label])
                                          - abs(before[true_label] / n - human[true_label])),
                tie_count_change=int(signed[-2]), timeout_count_change=int(signed[-1]))


def summarize(cells, score, k, classes):
    conditions = score["arms"]["reference"]["conditions"]
    other = score["arms"]["candidate"]["conditions"]
    keys = [(row["noise_level"], row["label"]) for row in conditions]
    require(set(keys) == set(cells) and len(keys) == 5 * k
            and keys == [(row["noise_level"], row["label"]) for row in other],
            "Original class/noise grid is required")
    before_rows, after_rows, human_rows, reports = [], [], [], []
    for key, old, new in zip(keys, conditions, other, strict=True):
        noise, label = key
        human = old["human_response"]
        result = cell_result(cells[key], label, human)
        n = result["paired_paths"]
        require(n == old["native_paths"] == new["native_paths"] and human == new["human_response"],
                "Sealed human targets or native coverage changed")
        before = np.asarray(result["reference_counts"]) / n
        after = np.asarray(result["challenger_counts"]) / n
        np.testing.assert_allclose(before, old["model_response"], rtol=0, atol=TOL)
        np.testing.assert_allclose(after, new["model_response"], rtol=0, atol=TOL)
        before_rows.append(before)
        after_rows.append(after)
        human_rows.append(human)
        reports.append(dict(noise=noise, true_class=classes[label], human_response=human, **result))
    before, after, human = map(np.asarray, (before_rows, after_rows, human_rows))
    target = SimpleNamespace(matrix=human, groups=keys, k=k)
    original = scorer.fixed.old.choice_only
    a, b = original(target, before), original(target, after)
    deltas = {g: b[g] - a[g] for g in a}
    for name in a:
        np.testing.assert_allclose([a[name], b[name], deltas[name]],
                                   [score["arms"]["reference"]["metrics"][name],
                                    score["arms"]["candidate"]["metrics"][name], score["guard_deltas"][name]],
                                   rtol=0, atol=TOL)
    signed_before = (before - human).mean(axis=0)[:k]
    signed_after = (after - human).mean(axis=0)[:k]
    bias = [dict(answer=label, reference=float(x), challenger=float(y), signed_change=float(y-x))
            for label, x, y in zip(classes, signed_before, signed_after, strict=True)]
    return dict(cells=reports, transitions_by_repeat=None, guard_reference=a, guard_challenger=b,
                guard_delta=deltas, original_guard_failed=[key for key, value in deltas.items() if value > TOL],
                response_bias_by_class=bias,
                maximum_bias_answer_reference=classes[int(np.argmax(np.abs(signed_before)))],
                maximum_bias_answer_challenger=classes[int(np.argmax(np.abs(signed_after)))],
                all_cell_paired_paths=sum(row["paired_paths"] for row in reports))


def replay(counts, clock, row):
    rates = causal_rates(counts[None])
    spec = dict(rule=row["readout_rule"], threshold_hz=row["threshold_hz"],
                dwell_ms=row["readout_dwell_ms"], margin_hz=row["readout_margin_hz"],
                gate_fraction=row["readout_gate_fraction"])
    outcome = apply_policy(rates, clock, spec, window_ms=row["setting"]["window_ms"])
    require(all(outcome[key][0] == row[key] for key in ("choice", "tie", "timeout")),
            "Archived spikes did not reproduce the original native choice")
    if row["choice"] >= 0:
        np.testing.assert_allclose(outcome["neural_latency_ms"][0], 1000 * row["L_s"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(outcome["confidence_rate_gap_hz"][0], row["gap_hz"], rtol=0, atol=1e-9)
    return rates[0], outcome["crossing_time_ms"][0], outcome["availability_gate_ms"][0]


def longest_dwell(ready, clock):
    edges = np.flatnonzero(np.diff(np.r_[False, ready, False]))
    start, end = edges[::2], edges[1::2]
    return float((clock[end - 1] - clock[start]).max()) if len(start) else 0.


def predecision(rates, clock, row, rival, gate, through, crossing):
    other = np.max(np.delete(rates, rival, axis=0), axis=0)
    available = (clock >= gate) & (clock <= through + 1e-9)
    above = available & (rates[rival] > row["threshold_hz"])
    ready = above & (rates[rival] > other + row["readout_margin_hz"])
    dwell = longest_dwell(ready, clock)
    return dict(rival_above_threshold=bool(above.any()), longest_threshold_and_leading_dwell_ms=dwell,
                rival_dwell_completed=dwell >= row["readout_dwell_ms"] - 1e-9,
                rival_committed=bool(row["choice"] == rival and crossing <= through + 1e-9))


def paired_focal_R0(study, task, classes, reference, challenger):
    original = builder.read(builder.OLD_INPUTS)["tasks"][task]
    plan, input_review = checked(original["plan"]), checked(original["input_review"])
    require(input_review["plan"] == original["plan"] and input_review["exact_protected_readout_replayed"] is True,
            "Exact reference R0 source proof is required")
    old_artifacts = {(ref, version, batch): artifact for ref, version, batch, _, artifact
                     in diagnosis.reference_groups(plan, input_review)}
    require(list(old_artifacts.values()) == study["reference_activity_artifacts"],
            "Reference activity bindings changed")
    new_artifacts = {str(Path(row["member"]).parent.parent.as_posix()): row
                     for row in study["candidate_activity_members"]}
    archive = study["source"]["archive"]
    require(bind(archive["path"]) == archive, "Challenger activity bundle changed")
    focals = {classes.index(label): (classes.index(rival), label, rival) for label, rival in FOCAL[task]}
    focal = defaultdict(list)
    used_old, used_new = {}, {}
    with ZipFile(archive["path"]) as zipped:
        for key, old in reference.items():
            if key[1] != 0 or old["label"] not in focals or old["noise_level"] != .92:
                continue
            new = challenger[key]
            rival, label, rival_name = focals[old["label"]]
            path = old["physical_native_path"]
            old_binding = old_artifacts[path["ref"], path["version"], path["batch"]]
            new_binding = new_artifacts[str(Path(new["hosted_batch"]["member"]).parent.as_posix())]
            if old_binding["path"] not in used_old:
                require(bind(old_binding["path"]) == old_binding, "Reference activity changed")
                used_old[old_binding["path"]] = final_wang_native.load_archive(Path(old_binding["path"]))
            if new_binding["member"] not in used_new:
                raw = zipped.read(new_binding["member"])
                require(sha256(raw).hexdigest() == new_binding["sha256"], "Challenger activity member changed")
                with np.load(BytesIO(raw), allow_pickle=False) as value:
                    used_new[new_binding["member"]] = {name: value[name] for name in
                                                        ("pool_counts", "time_ms", "input_evidence", "gain_hz")}
            a, b = used_old[old_binding["path"]], used_new[new_binding["member"]]
            slot = old["slot"]
            clock = a["time_ms"]
            exact = a["input_evidence"][slot]
            require(old["slot"] == new["slot"] and np.array_equal(clock, b["time_ms"])
                    and np.array_equal(exact, b["input_evidence"][slot]) and a["gain_hz"] == b["gain_hz"],
                    "Retained pair did not see the same sensory schedule or clock")
            first, old_commit, old_gate = replay(a["pool_counts"][slot], clock, old)
            second, new_commit, new_gate = replay(b["pool_counts"][slot], clock, new)
            events = [x for x in (old_commit, new_commit) if np.isfinite(x)]
            through = min(events) if events else 1050.
            start = min(through, 1050.) / .1
            delivered = final_wang_native.STEPS[:-1] < start
            rival_leads = exact[:, rival] > np.max(np.delete(exact, rival, axis=1), axis=1) + TOL
            focal[label, rival_name].append(dict(
                image_index=key[0], source_id=old["source_id"], physical_seed=old["native_seed"], physical_slot=slot,
                common_predecision_end_ms=float(through), rival_input_ever_strictly_leading=bool((delivered & rival_leads).any()),
                reference=predecision(first, clock, old, rival, old_gate, through, old_commit),
                challenger=predecision(second, clock, new, rival, new_gate, through, new_commit),
                reference_outcome=response(old, len(classes)), challenger_outcome=response(new, len(classes))))
    require(set(focal) == set(FOCAL[task]), "Missing one of the predefined focal directions")
    return [dict(true_class=label, rival=rival, noise=.92, repeat_id=0, paired_paths=len(rows),
                 paths_with_competitive_rival_input=sum(x["rival_input_ever_strictly_leading"] for x in rows),
                 documents=rows) for (label, rival), rows in focal.items()]


def run(bootstrap_path, comparison_path, output, *, focal_R0):
    bootstrap_ref, comparison_ref = bind(bootstrap_path), bind(comparison_path)
    bootstrap, original = checked(bootstrap_ref), checked(comparison_ref)
    objective = bootstrap["objective_registration"]
    require(original["registration"] == objective, "The exact prior comparison uses another objective")
    args = scorer.open_lock(Path(objective["path"]))
    require(args[0] == objective and original["population_activity_repeat"] == 0
            and original["choices_repeats"] == REPEATS, "Expected the earlier reviewed native comparison")
    reports = {}
    for task, name in (("3class", "t11"), ("4class", "W0")):
        study = original["comparisons"][name]
        selection = [(proof, item) for proof in bootstrap["tasks"][task]["paired_R3_reviews"]
                     if (item := checked(proof))["pooled_score"]["candidate_setting"]["circuit"] == study["parameters"]]
        require(len(selection) == 1, "One exact hosted challenger with independently reviewed R3 is required")
        proof, item = selection[0]
        score, bank = item["pooled_score"], checked(item["bank"])
        spec, identities, target, _ = scorer.fixed.pooled_spec(args[-1], task)
        require(score["registration"] == objective and score["original_observations"] == len(target.rows)
                and score["actual_native_objective"] is True and score["repeats"] == REPEATS
                and bank["remote_archive"] == study["source"]["archive"] and bank["status"] == "verified"
                and bank["independent_review"] == study["source"]["review"]
                and measurement_circuit(score) == bank["physical_parameters"] == study["parameters"],
                "Hosted pair differs from independently verified selection")
        checked(bank["independent_review"])
        native = scorer.fixed.old
        reference = native.reference_rows(spec, identities, task, REPEATS, bank["reference_endpoints"])
        challenger = native.validate_native(native.rows(bank["endpoints"]), task, identities,
                                            spec["matched_conditions"], REPEATS)
        native.pair(challenger, reference)
        cells = transitions(reference, challenger, target.k)
        report = summarize(cells, score, target.k, spec["classes"])
        report["transitions_by_repeat"] = [dict(repeat=r, changed_outcomes=sum(
            response(reference[key], target.k) != response(challenger[key], target.k)
            for key in reference if key[1] == r)) for r in range(REPEATS)]
        report.update(R3_review=proof, native_bank=item["bank"], reference_endpoints=bank["reference_endpoints"],
                      output_order=[*spec["classes"], "tie", "timeout"], R3_repeats=[0, 1, 2],
                      same_cohort_observations=len(target.rows), distinct_images=len(identities),
                      original_human_human_margins=score["margins"], R3_reference_J=score["arms"]["reference"]["objective"]["J"],
                      R3_challenger_J=score["J"], original_R3_eligible=item["eligible_to_lock"],
                      focal_R0_predecision=paired_focal_R0(study, task, spec["classes"], reference, challenger)
                          if focal_R0 else None)
        reports[name] = report
    return save(output, dict(schema=SCHEMA, objective=objective, bootstrap=bootstrap_ref,
        archived_hosted_comparison=comparison_ref, reviews=reports,
        interpretation="Paired R3 outcome changes use the exact archived delivered schedules, shared seeds/slots "
                       "and unchanged choice rule. Focal predecision spike replays are R0 only. This empirical "
                       "comparison does not bound unexplored parameter settings or show a global sensory limitation.",
        new_native_paths=0, new_fits=0, new_remote_submissions=0, selected_new_identity=False))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("bootstrap", "comparison", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--focal-r0", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.bootstrap, args.comparison, args.output, focal_R0=args.focal_r0)))


if __name__ == "__main__":
    main()
