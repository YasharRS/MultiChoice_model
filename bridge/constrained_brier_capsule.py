"""Stimulus-only package for one locked four-choice connector comparison."""

import json
from pathlib import Path

import numpy as np

from .data import sha256


TASK = "4class"
CONTEXT = "source_0"
CASE = "constrained_brier_source_0"
REFERENCE_CASE = "causal-kernel"
SCHEMA = "goal37_k4_constrained_connector_evidence_v1"
WINDOW_MS = (50., 1050.)
GAIN = 8.
VISUAL_Q95 = 1.1304641207245285


class ConstrainedBrierEvidence:
    """Overlay only the prespecified image evidence on the frozen visual base."""

    def __init__(self, reference, root, digest):
        root = Path(root).resolve(strict=True)
        manifest_path = root / "manifest.json"
        if sha256(manifest_path) != digest:
            raise ValueError("Constrained connector manifest changed")
        manifest = json.loads(manifest_path.read_bytes())
        if (
            manifest["schema"] != SCHEMA
            or manifest["task"] != TASK or manifest["context"] != CONTEXT
            or manifest["identity"] != reference.manifest["identity"]
            or manifest["classes"] != list(reference.classes)
            or manifest["frozen_visual_q95"] != VISUAL_Q95
            or manifest["gain_multiplier"] != GAIN
            or tuple(manifest["input_window_ms"]) != WINDOW_MS
            or manifest["human_supervision_used"] is not True
            or manifest["raw_human_rows_included"] is not False
            or manifest["human_response_targets_included"] is not False
            or manifest["normalized_probabilities_are_sensory_input"] is not False
            or manifest["held_outcomes_used"] is not False
        ):
            raise ValueError("Invalid constrained head provenance or sensory contract")
        visual = reference.cases[REFERENCE_CASE]
        if (
            manifest["reference_mapping_sha256"] != visual["mapping_sha256"]
            or visual["positive_scale95"] != VISUAL_Q95
            or manifest["mapping_sha256"] == visual["mapping_sha256"]
        ):
            raise ValueError("Wrong visual parent or missing changed head identity")
        payload = root / "evidence.npz"
        if sha256(payload) != manifest["evidence_sha256"]:
            raise ValueError("Constrained connector evidence changed")
        with np.load(payload, allow_pickle=False) as archive:
            if set(archive.files) != {"indices", "evidence"}:
                raise ValueError("Only stimulus indices and evidence belong in the package")
            indices, evidence = archive["indices"], archive["evidence"]
        if (
            indices.shape != (200,) or indices.dtype != np.int64
            or indices.tolist() != manifest["image_indices"]
            or np.any(np.diff(indices) <= 0) or indices[0] < 0 or indices[-1] >= 720
            or evidence.shape != (200, 30, 4) or evidence.dtype != np.float64
            or not np.isfinite(evidence).all() or np.any(evidence < 0)
            or evidence.max() * reference.gain_hz(REFERENCE_CASE, GAIN) * .0001 > 1
        ):
            raise ValueError("Invalid image support, shape or native rate")
        self.reference = reference
        self.classes = reference.classes
        self.samples = reference.samples
        self.manifest = manifest
        evidence.setflags(write=False)
        self._evidence = dict(zip(indices.tolist(), evidence, strict=True))
        self.cases = dict(reference.cases)
        self.cases[CASE] = dict(visual, mapping_sha256=manifest["mapping_sha256"],
                                human_supervision_used=True, training_context=CONTEXT)

    def gain_hz(self, name, multiplier):
        if name not in self.cases or multiplier != GAIN:
            raise ValueError("Fixed original visual TRAIN scale and gain required")
        return self.reference.gain_hz(REFERENCE_CASE, multiplier)

    def evidence(self, name, item):
        if name == REFERENCE_CASE:
            return self.reference.evidence(name, item)
        index = item.get("index")
        if name != CASE or item.get("split") != "test_noisy" or index not in self._evidence:
            raise ValueError("Image outside the registered 200-source_0 pilot rows")
        sample = self.samples["test_noisy"][index]
        if any(item[key] != sample[key] for key in ("source_id", "label", "noise_level")):
            raise ValueError("Image, class or noise no longer aligned")
        return self._evidence[index].copy()

