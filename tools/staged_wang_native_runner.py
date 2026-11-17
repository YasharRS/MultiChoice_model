"""Stages and re-decodes the existing full Wang CUDA worker without changing its dynamics."""

from pathlib import Path

from behavioral.research.control_eligibility import preferred_response
from behavioral.research.roshan_native_protocol import positive_control_name
from behavioral.research.final_wang_native import BOUNDS, load_archive, require
from behavioral.research.wang_accuracy_dt_stage import (
    activity_identity, decode_thresholds, image_ids_for_phase, phase_batches, threshold_protocols,
    verify_compact_plan,
)
from decision.synaptic_precision import SynapticCircuit
from tools.final_wang_kaggle_gpu import (
    NativeRunner, batch_identity, endpoint, native_config, native_tags, sized_batch_proof,
    trial_identity, validate_sized_counts,
)


class StagedNativeRunner(NativeRunner):
    """Use one canonical CUDA trajectory for each circuit/image/repeat and several readouts."""

    def __init__(self, code, output, deadline):
        super().__init__(code, output, deadline)
        require(self.geometry is not None and self.protocol is not None
                and self.protocol["threshold_hz"] == 25.,
                "The physical worker uses the registered enlarged 500 ms circuit and canonical 25 Hz readout")
        verify_compact_plan(self.plan, self.task)

    def _checked_parameters(self, source):
        params = SynapticCircuit.from_dict(source).to_dict()
        require(params == source and all(lo <= params[name] <= hi for name, (lo, hi) in BOUNDS.items())
                and all(params[name] == value for name, value in self.center.items() if name not in
                        {*BOUNDS, "w_minus", "effective_w_plus", "effective_w_minus"}),
                "Staged evaluation changed a fixed parameter or exceeded the native physical bounds")
        return params

    def _measure(self, mode, parameters, record, specs):
        """Reuse only verified physical prefixes and dispatch the missing batches."""
        seed = record["seed"]
        missing = [[], []]
        proofs = {}
        for index, spec in enumerate(specs):
            path = Path(spec["path"])
            key = batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol)
            if (path / "verified.json").is_file():
                proofs[index] = sized_batch_proof(path, self.geometry, key, self.protocol)
            else:
                missing[index % 2].append(spec)
        if any(missing):
            self._command(self._pair(seed), mode, parameters, missing)
            for index, spec in enumerate(specs):
                if index not in proofs:
                    key = batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol)
                    proofs[index] = sized_batch_proof(Path(spec["path"]), self.geometry, key, self.protocol)
        return [proofs[index] for index in range(len(specs))]

    def _replay_thresholds(self, spec, proof, cfg, thresholds_hz):
        raw = load_archive(Path(spec["path"]) / proof["activity"])
        validate_sized_counts(raw, cfg)
        return decode_thresholds(raw["pool_counts"], raw["time_ms"], cfg, self.protocol, thresholds_hz)

    def run_stage(self, parameters, repeat_ids, phase, thresholds_hz=(25.,)):
        """Return measured endpoints and nominal controls for every requested readout."""
        *_, result = self._stage_repeats(parameters, repeat_ids, phase, thresholds_hz)
        return result

    def run_paired_r10(self, trials, before_repeat):
        """Finish each paired repeat before the next seed replaces its GPU workers."""
        repeats = list(range(10))
        require(len(trials) > 1 and len({trial["id"] for trial in trials}) == len(trials)
                and all(trial["repeat_ids"] == repeats for trial in trials),
                "The paired final evaluation needs distinct trial IDs and all ten repeats")
        arms = [self._stage_repeats(trial["parameters"], repeats, "all", trial["thresholds_hz"])
                for trial in trials]
        for repeat in repeats:
            for trial, measure in zip(trials, arms, strict=True):
                before_repeat(trial)
                result = next(measure)
                if repeat == repeats[-1]:
                    yield trial["id"], result

    def _stage_repeats(self, parameters, repeat_ids, phase, thresholds_hz):
        """Measure one repeat per step and emit the result after coverage verification."""
        parameters = self._checked_parameters(parameters)
        repeat_ids = list(repeat_ids)
        require(repeat_ids in ([0], list(range(3)), list(range(10))),
                "Only the registered R1, R3 and R10 prefixes are eligible")
        protocols = threshold_protocols(self.protocol, thresholds_hz)
        physical_id = activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"])
        count = phase_batches(self.plan, phase)
        indices = image_ids_for_phase(self.plan, phase)
        readouts = {key: dict(trial_identity=trial_identity(parameters, self.geometry, protocol),
                             parameters=parameters, threshold_hz=protocol["threshold_hz"],
                             protocol_sha256=protocol["protocol_sha256"], phase=phase, repeat_ids=repeat_ids,
                             native_controls_eligible=True, rows=[], controls={})
                    for key, protocol in protocols.items()}
        for repeat in repeat_ids:
            record = self.plan["repeats"][repeat]
            cfg = native_config(self.task, record["seed"], self.geometry, self.protocol)
            folder = self.root / "trials" / physical_id / f"repeat-{repeat:02d}"
            print(f"Native {self.task} {physical_id[:12]} {phase} repeat {repeat}, seed {record['seed']}", flush=True)
            controls = self._control_specs(folder)
            control_proofs = self._measure("control", parameters, record, controls)
            thresholds = tuple(row["threshold_hz"] for row in readouts.values())
            background, preferred = [self._replay_thresholds(spec, proof, cfg, thresholds)
                                      for spec, proof in zip(controls, control_proofs, strict=True)]
            active = {}
            for key, row in readouts.items():
                crossings = int((~background[key]["timeout"]).sum())
                favoured = preferred_response(controls[1]["items"], preferred[key]["choice"], cfg.n_choices,
                                               stimulus_label=positive_control_name(self.protocol))
                eligible = crossings <= 1 and favoured["eligible"]
                row["controls"][str(repeat)] = dict(background_crossings=crossings, preferred=favoured, eligible=eligible)
                row["native_controls_eligible"] = row["native_controls_eligible"] and eligible
                if row["native_controls_eligible"]:
                    active[key] = row["threshold_hz"]
            if active:
                specs = [dict(items=items, slots=list(range(cfg.batch_size)), path=str(folder / f"batch-{i:04d}"))
                         for i, items in enumerate(record["batches"][:count])]
                proofs = self._measure("data", parameters, record, specs)
                for spec, proof in zip(specs, proofs, strict=True):
                    decoded = self._replay_thresholds(spec, proof, cfg, active.values())
                    for key, value in decoded.items():
                        tags = native_tags(self.geometry, protocols[key])
                        readouts[key]["rows"].extend(dict(endpoint(item, value, slot, record["seed"]), **tags)
                                                     for slot, item in enumerate(spec["items"]))
            if repeat != repeat_ids[-1]:
                yield None
        result = dict(task=self.task, phase=phase, phase_manifest_sha256=self.plan["phase_manifest_sha256"],
                      batch_count_per_repeat=count, physical_identity=physical_id, repeat_ids=repeat_ids,
                      image_ids=indices, geometry_sha256=self.geometry["geometry_sha256"], readouts=readouts)
        expected = {(repeat, index) for repeat in repeat_ids for index in indices}
        for row in readouts.values():
            if row["native_controls_eligible"]:
                measured = row["rows"]
                require(len(measured) == len(expected) and {(r["repeat"], r["index"]) for r in measured} == expected,
                        "The exact compact phase has missing or duplicate measured image paths")
            else:
                row["rows"] = []
        yield result
