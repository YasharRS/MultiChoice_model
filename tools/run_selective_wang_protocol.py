"""Run the two-round, original-visual-training selective Wang protocol."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from fit_selective_conv3_wang import freeze, runtime
from selective_wang_smoke_qualification import verified_prior_midpoint
import numpy as np

from behavioral.research import selective_wang_final_inputs as inputs
from behavioral.research import selective_wang_final_report as report
from behavioral.research import selective_wang_intrinsic as intrinsic
from behavioral.research.selective_wang_native_jobs import _collect_bank, _verify_remote_result
from behavioral.research.selective_wang_prepare import load_task


TASKS = ("3class", "4class")
SCHEMA = "selective_wang_original_train_v2"
PANEL_SCHEMA = "selective_wang_original_train_v1"
SMOKE_SEEDS = (2026111501,)
FINAL_SEEDS = (2026111502, 2026111503, 2026111504)
FULL_ARMS_PER_REQUEST = 2
ROLE_MANIFEST = {
    "visual_selection": {"id": "train_augmented"},
    "human_selection": {"id": "test_noisy"},
    "wang_fitting": {"id": "test_noisy"},
    "observer_calibration": {"id": "test_noisy"},
    "guard_calibration": {"id": "test_noisy"},
    "scoring": {"id": "test_noisy"},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def panels(legacy, rows, task):
    k = int(task[0])
    ids = list(range(len(rows)))
    calibration = legacy.panel(rows, ids, k, (task, PANEL_SCHEMA, "observer"))
    avoid = {rows[i]["source_id"].rsplit("-", 2)[0] for i in calibration}
    remaining = [i for i in ids if rows[i]["source_id"].rsplit("-", 2)[0] not in avoid]
    smoke = legacy.panel(rows, remaining, k, (task, PANEL_SCHEMA, "smoke"))
    return calibration, smoke


def native_qualification(legacy, out, task, calibration, smoke):
    rates, midpoint = intrinsic.qualification_schedule(task)
    indices = sorted(calibration + smoke)
    binding = dict(protocol=SCHEMA, use="synthetic_physical_qualification")
    prior = None
    for attempt, unit in enumerate([None, *intrinsic.sobol(20261115)[:2]]):
        circuit = midpoint if unit is None else intrinsic.circuit(unit)
        evidence = binding if prior is None else dict(binding, fallback=attempt, unit=unit, prior=prior)
        key = legacy.queue(out, task, indices, SMOKE_SEEDS, {"reference": (rates, circuit)},
                           "reference", binding=evidence)
        result = legacy.result(out, key)
        if result is None:
            # The dispatcher writes its terminal result only after exact attempts
            # have ended. A pending publication or retry keeps this leg in place.
            if not legacy.technical_failure(out, key):
                return "qualification_pending", key
            status = "qualification_technical_failure"
        else:
            request = legacy.common.read(out / "jobs" / key / "request.json")
            _verify_remote_result(out, key, result, request)
            if intrinsic.control_eligibility(result, "reference", int(task[0])):
                return "qualified", key
            status = "qualification_controls_failed"
        prior = dict(job=key, status=status)
    return status, key


class NativeBankFailure(RuntimeError):
    def __init__(self, label, jobs):
        self.label, self.jobs = label, jobs
        super().__init__(f"Technical terminal result in {label}: {', '.join(jobs)}")


class Study:
    def __init__(self, legacy, data, task, out, ranks, train_receipt, qualification_source=None):
        self.legacy, self.data, self.task, self.out = legacy, data, task, out
        self.ranks = ranks
        self.folder = out / task
        self.k = int(task[0])
        self.labels = [row["label"] for row in data.rows]
        self.noise = [row["noise_level"] for row in data.rows]
        self.all_ids = list(range(len(data.rows)))
        self.calibration, self.smoke = panels(legacy, data.rows, task)
        self.qualification_source = qualification_source
        self.smoke_circuit = None
        self._rates = {}
        self.binding = dict(schema=SCHEMA, data=data.identity, visual_train=train_receipt,
                            observer_images=self.calibration, smoke_images=self.smoke,
                            smoke_seeds=list(SMOKE_SEEDS), full_seeds=list(FINAL_SEEDS), roles=ROLE_MANIFEST,
                            smoke_circuit_policy="first_exact_nominal_qualification_only",
                            qualification_source=str(qualification_source) if qualification_source else None,
                            protocol_code={Path(path).name: legacy.common.digest(path) for path in (
                                __file__, inputs.__file__, report.__file__, intrinsic.__file__,
                                Path(__file__).with_name("selective_wang_smoke_qualification.py"))})
        freeze(legacy, self.folder / "protocol.json", self.binding)
        limits_file = self.folder / "absolute_limits.json"
        if limits_file.is_file():
            self.limits = legacy.common.read(limits_file)
        else:
            self.limits = report.train_guard_limits(task, data.rows, data.human, self.all_ids)
            legacy.write_json(limits_file, self.limits)

    def rates(self, members):
        key = tuple(map(tuple, members))
        if key not in self._rates:
            _, calibration, raw, normalized = inputs.normalized_inputs(
                self.data.first_bin, key, self.labels, self.noise, self.all_ids)
            self._rates[key] = raw, normalized
            if len(self._rates) > 12:
                self._rates.pop(next(iter(self._rates)))
            check = {}
            for mode, values in (("matched_raw", raw), ("pool_normalized", normalized)):
                mean_by_image = values.mean(axis=1)
                own = mean_by_image[np.arange(len(values)), self.labels]
                other = mean_by_image.copy()
                other[np.arange(len(values)), self.labels] = -np.inf
                check[mode] = dict(mean_hz=values.mean(axis=(0, 1)).tolist(),
                                   percentiles_hz=np.percentile(values, (0, 50, 95, 99, 100), axis=(0, 1)).T.tolist(),
                                   median_target_vs_rival_hz=float(np.median(own - other.max(axis=1))))
            freeze(self.legacy, self.folder / "memberships" / f"{digest(key)[:20]}.json",
                   dict(members=[list(pool) for pool in key], sizes=list(map(len, key)),
                        calibration=json.loads(json.dumps(asdict(calibration))),
                        rate_preview=dict(percentiles=[0, 50, 95, 99, 100], arms=check)))
        return self._rates[key]

    def materialize(self, spec, seed, ids):
        if spec.get("historical_input"):
            return self.data.baseline, self.legacy.circuit(self.task)
        raw, normalized = self.rates(spec["members"])
        rates = inputs.rate_schedule(raw, normalized, spec["input"], seed, ids)
        circuit = (self.legacy.circuit(self.task) if spec.get("historical_circuit")
                   else intrinsic.circuit(spec["unit"]))
        return rates, circuit

    def qualify(self):
        if self.smoke_circuit is not None:
            return "qualified", self.smoke_circuit["job"]
        if self.qualification_source:
            indices = sorted(self.calibration + self.smoke)
            proof = verified_prior_midpoint(self.legacy, self.qualification_source, self.task, indices, SMOKE_SEEDS)
            prior_job = self.qualification_source / "jobs" / proof["job"]
            local_job = self.out / "jobs" / proof["job"]
            if not local_job.is_dir() or not local_job.samefile(prior_job):
                raise ValueError(f"Link the verified qualification directory at {local_job} for the dispatcher")
        else:
            state, key = native_qualification(self.legacy, self.out, self.task, self.calibration, self.smoke)
            if state != "qualified":
                return state, key
            folder = self.out / "jobs" / key
            request = self.legacy.common.read(folder / "request.json")
            result = self.legacy.result(self.out, key)
            proof = dict(job=key, unit=request["binding"].get("unit", [.5] * len(intrinsic.NAMES)),
                         request_sha256=self.legacy.common.digest(folder / "request.json"),
                         result_sha256=self.legacy.common.digest(folder / "result.json"),
                         receipt_sha256=result["verified_counts_receipt"]["sha256"], remote=result["remote"])
        self.smoke_circuit = freeze(self.legacy, self.folder / "smoke_circuit.json", proof)
        return "qualified", proof["job"]

    def bank(self, label, specs, *, seeds=SMOKE_SEEDS, full=False, keep_paths=False):
        """Queue evaluations in immutable batches and score only complete banks."""
        cert = self.folder / "banks" / f"{digest((label, specs, seeds, full))[:24]}.json"
        if cert.is_file() and not keep_paths:
            return self.legacy.common.read(cert)["scores"], None
        indices = self.all_ids if full else sorted(self.calibration + self.smoke)
        evaluation = self.all_ids if full else self.smoke
        collected, scores, jobs = {}, {}, []
        technical = {}
        pending = False
        batch_size = FULL_ARMS_PER_REQUEST if full else 12
        for start in range(0, len(specs), batch_size):
            batch = specs[start:start + batch_size]
            native = {}
            failed = set()
            control_failed = set()
            for repeat, seed in enumerate(seeds):
                arms = {}
                for offset, spec in enumerate(batch):
                    name = f"arm{offset:02d}"
                    try:
                        arms[name] = self.materialize(spec, seed, indices)
                    except ValueError as exc:
                        if "mean count must be positive" not in str(exc):
                            raise
                        failed.add(name)
                if not arms:
                    continue
                key = self.legacy.queue(self.out, self.task, indices, [seed], arms,
                                       "held" if label == "final-comparison" else "search",
                                       binding=dict(protocol=SCHEMA, use=label, repeat=repeat, bank=cert.stem,
                                                    designs=[digest(spec) for spec in batch]))
                jobs.append(key)
                result = self.legacy.result(self.out, key)
                if result is None:
                    failure = self.legacy.technical_failure(self.out, key)
                    if failure:
                        failed.update(arms)
                        technical[key] = failure
                    else:
                        pending = True
                    continue
                request = self.legacy.common.read(self.out / "jobs" / key / "request.json")
                _verify_remote_result(self.out, key, result, request)
                slot_ids = request.get("slots", request.get("replica_slots", range(len(indices))))
                slots = dict(zip(indices, slot_ids, strict=True))
                for name in arms:
                    if not intrinsic.control_eligibility(result, name, self.k):
                        control_failed.add(name)
                    bank = _collect_bank(self.legacy, result, name, key, self.task, slots, [seed], repeat)
                    native.setdefault(name, []).extend(bank)
            if pending:
                continue
            for offset, spec in enumerate(batch):
                name = f"arm{offset:02d}"
                tag = spec["id"]
                paths = native.get(name, [])
                if (name in failed or len(paths) != len(indices) * len(seeds)
                        or (name in control_failed and label != "final-comparison")):
                    scores[tag] = None
                else:
                    scores[tag] = report.score_absolute(self.task, self.data.rows, self.data.human, paths,
                                                        self.calibration, evaluation, self.limits,
                                                        native_controls=name not in control_failed)
                    if keep_paths:
                        collected[tag] = paths
        if pending:
            return None, None
        if technical:
            freeze(self.legacy, cert.with_name(f"{cert.stem}.technical.json"),
                   dict(label=label, specs=specs, failures=technical, scores=scores))
            raise NativeBankFailure(label, list(technical))
        summary = dict(label=label, jobs=jobs, specs=specs, scores=scores)
        freeze(self.legacy, cert, summary)
        return scores, collected

    def smoke_bank(self, label, memberships):
        if self.smoke_circuit is None:
            raise RuntimeError("Qualify the fixed smoke circuit before screening memberships")
        unit = self.smoke_circuit["unit"]
        specs = [make_spec(membership, design, unit, kind) for membership, kind in memberships.items()
                 for design in inputs.INPUT_DESIGNS]
        scores, _ = self.bank(label, specs)
        if scores is None:
            return None
        return rank_specs(specs, scores, distinct_members=True)

    def fit(self, stage, proposal):
        """Fit absolute intrinsic settings and verify the top candidates at full data fidelity."""
        path = self.folder / "intrinsic" / stage / proposal["id"] / "search.json"
        seed = 151120260 + self.k
        if path.is_file():
            state = self.legacy.common.read(path)
            if state["proposal"] != proposal:
                raise ValueError("The intrinsic search depends on different fixed input settings")
        else:
            points = [point(proposal["unit"], "Qualified smoke circuit")]
            points.extend(point(unit, "Sobol") for unit in intrinsic.sobol(seed)[:31])
            state = dict(proposal=proposal, points=points, ax=None, complete=False,
                         budget={"Qualified smoke circuit": 1, "Sobol": 31, "Bayesian": 24})
            self.legacy.write_json(path, state)
        if state["complete"]:
            return True, state["winner"]
        ledger = state["points"]
        waiting = [row for row in ledger if row["status"] == "pending"]
        if waiting:
            specs = [make_spec(proposal["members"], proposal["input"], row["unit"], stage) for row in waiting]
            scores, _ = self.bank(f"fit-{stage}-{proposal['id']}", specs, full=True)
            if scores is None:
                return False, None
            for row, spec in zip(waiting, specs, strict=True):
                measurement = measured(scores[spec["id"]])
                row.update(measurement=measurement, status="measured" if measurement else "infeasible")
        new, ax = intrinsic.ask(ledger, seed, 6, state["ax"])
        state["ax"] = ax
        if new:
            ledger.extend(dict(row, status="pending", measurement=None) for row in new)
            self.legacy.write_json(path, state)
            return False, None
        self.legacy.write_json(path, state)
        ranked = sorted((row for row in ledger if row["measurement"] is not None),
                        key=lambda row: (*intrinsic.objective_key(row["measurement"]), row["key"]))[:3]
        specs = [make_spec(proposal["members"], proposal["input"], row["unit"], stage) for row in ranked]
        scores, _ = self.bank(f"confirm-{stage}-{proposal['id']}", specs, seeds=FINAL_SEEDS, full=True)
        if scores is None:
            return False, None
        selected = rank_specs(specs, scores)
        winner = None if not selected else dict(spec=selected[0], score=scores[selected[0]["id"]])
        state.update(winner=winner, complete=True)
        self.legacy.write_json(path, state)
        return True, winner


def make_spec(members, design, unit, kind, **flags):
    result = dict(members=[list(pool) for pool in members], input=list(design), unit=list(unit), kind=kind, **flags)
    return dict(result, id=digest(result)[:20])


def point(unit, method):
    return dict(key=intrinsic.digest(unit), unit=unit, method=method, status="pending", measurement=None)


def measured(score):
    if score is None or score.get("objective") is None:
        return None
    return report.optimizer_measurement(score)


def rank_specs(specs, scores, *, distinct_members=False):
    valid = [(spec, measured(scores[spec["id"]])) for spec in specs]
    ordered = sorted(((spec, value) for spec, value in valid if value is not None),
                     key=lambda pair: (*intrinsic.objective_key(pair[1]), sum(map(len, pair[0]["members"])), pair[0]["id"]))
    unique = {}
    for spec, _ in ordered:
        unique.setdefault(digest(spec["members"]) if distinct_members else spec["id"], spec)
    return list(unique.values())


def round_one(study):
    memberships = inputs.initial_memberships(study.ranks)
    initial = study.smoke_bank("visual-initial", memberships)
    if initial is None:
        return "visual_initial_pending", None
    finalists = [tuple(map(tuple, spec["members"])) for spec in initial[:2]]
    variants = inputs.visual_refinements(study.ranks, finalists, memberships)
    refined = study.smoke_bank("visual-refinement", variants)
    if refined is None:
        return "visual_refinement_pending", None
    # Rank on a common bank from existing receipts, avoiding reevaluation of the same pairs.
    finalists = shared_smoke_rank(study, initial + refined)[:2]
    outcomes = [study.fit("round-one", spec) for spec in finalists]
    if not all(complete for complete, _ in outcomes):
        return "visual_full_fit_pending", None
    return "round_one_ready", overall(outcomes)


def shared_smoke_rank(study, proposals):
    if not proposals:
        return []
    values = {}
    for path in (study.folder / "banks").glob("*.json"):
        cert = study.legacy.common.read(path)
        if "failures" not in cert and (cert["label"] in ("visual-initial", "visual-refinement")
                                       or cert["label"].startswith("guided-size-")):
            values.update(cert["scores"])
    return rank_specs(proposals, values, distinct_members=True)


def overall(outcomes):
    complete = [winner for _, winner in outcomes if winner is not None]
    return min(complete, key=lambda item: (*intrinsic.objective_key(measured(item["score"])), item["spec"]["id"]),
               default=None)


def round_one_gate(visual):
    score = visual["score"] if visual is not None else None
    return dict(sufficient=bool(score is not None and score["round_one_sufficient"]),
                objective=None if score is None else score["objective"], threshold=1.0,
                spec_id=None if visual is None else visual["spec"]["id"])


def round_two(study, visual):
    first = tuple(map(tuple, visual["spec"]["members"])) if visual else None
    incumbent = first
    seen = set(inputs.initial_memberships(study.ranks))
    choices = study.data.human[:, :, :study.k].mean(axis=1)
    ranked = []
    for size in inputs.expansion_sizes(study.ranks):
        receipt = study.folder / "guided" / f"size-{size}.json"
        if receipt.is_file():
            proposal_sets = {tuple(map(tuple, entry["members"])): entry["proxy"]
                             for entry in study.legacy.common.read(receipt)}
        else:
            proposal_sets = inputs.guided_memberships(study.data.first_bin, study.ranks, study.labels, study.noise,
                                                      study.all_ids, choices, size, incumbent, seen)
            study.legacy.write_json(receipt, [dict(members=[list(pool) for pool in group], proxy=proxy)
                                             for group, proxy in proposal_sets.items()])
        seen.update(proposal_sets)
        current = study.smoke_bank(f"guided-size-{size}", {group: f"guided-{size}" for group in proposal_sets})
        if current is None:
            return "guided_smoke_pending", None
        ranked = shared_smoke_rank(study, ranked + current)
        if ranked:
            incumbent = tuple(map(tuple, ranked[0]["members"]))
    outcomes = [study.fit("round-two", spec) for spec in ranked[:2]]
    if not all(complete for complete, _ in outcomes):
        return "guided_full_fit_pending", None
    return "round_two_ready", overall(outcomes)


def final_report(study, visual, guided):
    specs, names, settings = [], {}, {}

    def add(name, spec):
        specs.append(spec)
        names[name] = spec["id"]
        settings[name] = dict(normalization=spec["input"][0], gain=spec["input"][1], sigma_hz=spec["input"][2],
                              sizes=list(map(len, spec["members"])), circuit=intrinsic.parameters(spec["unit"])
                              if not spec.get("historical_circuit") and not spec.get("historical_input") else None)

    for name, winner in (("round_one", visual), ("round_two", guided)):
        if winner:
            selected = winner["spec"]
            add(name, selected)
            normalized, gain, _ = selected["input"]
            add(f"{name}_zero_gaussian", make_spec(selected["members"], (normalized, gain, 0.),
                                                    selected["unit"], f"{name}-zero-gaussian"))
    winner = guided or visual
    synthetic = intrinsic.sobol(15112026)[0]
    add("incumbent", make_spec((), (1., 1., 0.), synthetic, "incumbent", historical_input=True))
    settings["incumbent"].update(circuit_source="t11" if study.task == "3class" else "W0",
                                 input_source="frozen_visual_only_causal_kernel")
    if winner:
        chosen = winner["spec"]
        add("historical_same_input", make_spec(chosen["members"], chosen["input"], chosen["unit"],
                                               "historical-same-input", historical_circuit=True))
        settings["historical_same_input"].update(circuit_source=settings["incumbent"]["circuit_source"],
                                                input_source="selected_neuron_schedule_identical_to_new_circuit")
    if visual and guided:
        frozen = guided["spec"]
        add("gain_sigma_control", make_spec(visual["spec"]["members"], frozen["input"], frozen["unit"],
                                             "fixed-sigma-gain-circuit"))
    scores, paths = study.bank("final-comparison", specs, seeds=FINAL_SEEDS, full=True, keep_paths=True)
    if scores is None:
        return False
    results = {name: scores[key] for name, key in names.items()}
    paired_banks = {name: paths[key] for name, key in names.items() if key in paths}
    paired = {}
    for before, after, key in (
            ("round_one", "round_two", "round_two_vs_round_one"),
            ("gain_sigma_control", "round_two", "round_two_vs_gain_sigma_control"),
            ("incumbent", "round_one", "round_one_vs_incumbent"),
            ("incumbent", "round_two", "round_two_vs_incumbent")):
        if before in paired_banks and after in paired_banks:
            paired[key] = report.compare_paired(study.task, study.data.rows, study.data.human,
                                                 paired_banks, before, after, study.calibration, study.all_ids,
                                                 study.limits)
    output = report.protocol_report(study.task, results, role_manifest=ROLE_MANIFEST, settings=settings,
                                    paired_comparisons=paired)
    routed = round_one_gate(visual)
    output["round_one_sufficient"] = routed["sufficient"]
    output["round_one_gate"] = dict(routed, replay_sufficient=None if results.get("round_one") is None
                                    else results["round_one"]["round_one_sufficient"])
    focus = "round_two" if guided else "round_one"
    for before, after, key in (
            ("historical_same_input", focus, "new_circuit_vs_historical_same_input"),
            ("round_one_zero_gaussian", "round_one", "round_one_gaussian_effect"),
            ("round_two_zero_gaussian", "round_two", "round_two_gaussian_effect")):
        if before in paired_banks and after in paired_banks:
            output["comparisons"][key] = report.compare_paired(study.task, study.data.rows, study.data.human,
                                                                  paired_banks, before, after, study.calibration,
                                                                  study.all_ids, study.limits)
    output.update(selection=dict(round_one=visual, round_two=guided),
                  final_comparison_native_seeds=list(FINAL_SEEDS), source=study.binding)
    freeze(study.legacy, study.folder / "comparison.json", output)
    return True


def verified_training(legacy, data, training, task):
    cache = training / f"conv3_train_presence_{task}.npz"
    assembly = training / task / "assembly.json"
    if not cache.is_file() or not assembly.is_file():
        return None
    result = legacy.common.read(assembly)
    current = legacy.common.digest(cache)
    if result["output_sha256"] != current or result["task"] != task or result["status"] != "complete_verified":
        raise ValueError("Original visual training cache does not match its independently collected receipt")
    with np.load(cache, allow_pickle=False) as saved:
        if (saved["schema"].item() != "selective_visual_train_presence_v1" or saved["task"].item() != task
                or saved["checkpoint_sha256"].item() != data.identity["checkpoint_sha256"]
                or saved["pool_sha256"].item() != data.identity["pool_sha256"]
                or saved["manifest_sha256"].item() != result["manifest_sha256"]):
            raise ValueError("Visual-training events changed model, pool, or source identity")
        ranks = inputs.visual_ranks(saved["active"], saved["n_images"], saved["labels"], saved["neuron_ids"], data.prior)
        proof = dict(cache_sha256=current, assembly_sha256=legacy.common.digest(assembly),
                     rows_sha256=saved["rows_sha256"].item(), manifest_sha256=result["manifest_sha256"],
                     stimulus_rows=int(saved["n_images"].sum()), eligible=[len(order) for order in ranks.margin])
    return ranks, proof


def run_study(study, *, prepare_only):
    if prepare_only:
        candidates = inputs.initial_memberships(study.ranks)
        for key in candidates:
            study.rates(key)
        return "visual_candidates_prepared"
    if (study.folder / "comparison.json").is_file():
        return "complete"
    state, _ = study.qualify()
    if state != "qualified":
        return state
    state, visual = round_one(study)
    if state != "round_one_ready":
        return state
    gate = freeze(study.legacy, study.folder / "round_one_gate.json", round_one_gate(visual))
    guided = None
    if not gate["sufficient"]:
        state, guided = round_two(study, visual)
        if state != "round_two_ready":
            return state
    return "complete" if final_report(study, visual, guided) else "final_comparison_pending"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--data-project", type=Path, required=True)
    cli.add_argument("--source-run", type=Path, required=True)
    cli.add_argument("--pool-file", type=Path, required=True)
    cli.add_argument("--training", type=Path, required=True)
    cli.add_argument("--qualification-from", type=Path,
                     help="Reuse an exact prior synthetic midpoint qualification with the same native scope")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    paths = (args.workspace, args.data_project, args.source_run, args.pool_file, args.training, args.out)
    workspace, project, source, pools_file, training, out = (path.resolve() for path in paths)
    qualification_source = args.qualification_from.resolve(strict=True) if args.qualification_from else None
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in (source, training)):
        cli.error("Use a new experiment directory distinct from the source and visual-training cache")
    legacy = runtime(workspace, project)
    active = {}
    inputs_by_task = {}
    while True:
        statuses = {}
        for task in args.task:
            if task not in active:
                if task not in inputs_by_task and (not args.prepare_only or (training / task / "assembly.json").is_file()):
                    inputs_by_task[task] = load_task(legacy, project, source, pools_file, task)
                if not (training / task / "assembly.json").is_file():
                    statuses[task] = "visual_training_spikes_pending"
                    if not args.prepare_only and qualification_source is None:
                        calibration, smoke = panels(legacy, inputs_by_task[task].rows, task)
                        native_qualification(legacy, out, task, calibration, smoke)
                    continue
                dataset = inputs_by_task[task]
                matching = verified_training(legacy, dataset, training, task)
                if matching is None:
                    statuses[task] = "visual_training_spikes_pending"
                    continue
                ranks, certificate = matching
                active[task] = Study(legacy, dataset, task, out, ranks, certificate, qualification_source)
            try:
                statuses[task] = run_study(active[task], prepare_only=args.prepare_only)
            except NativeBankFailure as error:
                statuses[task] = "native_technical_failure"
                legacy.write_json(out / task / "native_technical_failure.json",
                                  dict(bank=error.label, jobs=error.jobs))
        legacy.write_json(out / "status.json", statuses)
        print(json.dumps(statuses), flush=True)
        if args.prepare_only or not args.watch or not any(state.endswith("_pending") for state in statuses.values()):
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
