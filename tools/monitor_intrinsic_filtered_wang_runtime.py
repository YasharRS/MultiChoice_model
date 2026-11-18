"""Runtime-only Windows pin resolution for the sealed intrinsic observer.

No circuit, scorer, proposal or remote action changes. Relative historical pins
are resolved by exact SHA against their containing directory and explicitly
declared project/worktree roots. Every resolved dependency is frozen absolutely.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY_SOURCE = ROOT/"tools/monitor_intrinsic_filtered_wang.py"
LEGACY_SOURCE_SHA256 = "59af8c594b6cf34d826ade9691fa9026e0c69764bc04a2bc97e946ef10223e3c"
DECLARED_LEGACY_WORKSPACE = ROOT.parent
CONFIGURED_PIN_ROOTS = ()
NON_NUMERICAL_FRONTIERS = {
    "wang500_full_corpus_readout_release_v1": "Historical descriptive/probabilistic readout release is not executed or scored by the current native objective. Current native bank, endpoints and clock are pinned independently.",
    "sized_wang_full_fit_handoff_v1": "Historical hosted-optimization handoff is provenance only. Current capsule, geometry, source, paired plan and native request are pinned directly and validated by current admission/collector.",
    "final_wang_full_data_objective_v1": "Superseded full-data objective provenance; current DT3+C1 target, fixed clock, objective and reference are separately pinned and independently checked.",
    "final_wang_additive_DT_locked_C_objective_v1": "Superseded DT-plus-confidence objective is not consumed by the current accuracy/DT numerical pipeline; preserve its exact catalog bytes without traversing historical observer fits.",
    "six_independent_preprocessing_methods_comparison_v1": "Historical comparison of cleaning methods and old plotted fits is not rerun by the current fitter. Selected DT3+C1 manifest, endpoint-aware CSV and target arrays are separately pinned; preserve this comparison report's exact bytes as method provenance.",
}


def _io_path(path):
    path = Path(path).resolve()
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        return Path("\\\\?\\UNC\\"+str(path)[2:] if str(path).startswith("\\\\") else "\\\\?\\"+str(path))
    return path


def read_bytes(path):
    return _io_path(path).read_bytes()


def sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


if sha(LEGACY_SOURCE) != LEGACY_SOURCE_SHA256:
    raise ValueError("Sealed intrinsic observer source changed")
_spec = importlib.util.spec_from_file_location("_intrinsic_runtime_sealed_observer", LEGACY_SOURCE)
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)
_legacy.read_bytes = read_bytes  # OS transport only; hashes and parsers unchanged.
_original_source_paths = _legacy.source_paths
load_plan = _legacy.load_plan


def declared_roots(args):
    roots = [ROOT, Path(args.base_repo), DECLARED_LEGACY_WORKSPACE,
             *CONFIGURED_PIN_ROOTS, *getattr(args, "pin_roots", ())]
    result = []
    for value in roots:
        path = Path(value).resolve()
        _legacy.require(path.is_dir(), "Declared pin root is unavailable: "+str(path))
        if path not in result:
            result.append(path)
    return tuple(result)


def resolve_pin(receipt, containing_path, roots):
    """Return all byte-identical exact candidates; never guess a different copy."""
    _legacy.require(isinstance(receipt, dict) and isinstance(receipt.get("path"), str)
        and isinstance(receipt.get("sha256"), str)
        and re.fullmatch(r"[a-f0-9]{64}", receipt["sha256"]) is not None, "Valid exact SHA256 path pin required")
    target = Path(receipt["path"])
    if target.is_absolute():
        candidates = [target.resolve()]
    else:
        _legacy.require(not target.drive and not target.anchor and ":" not in str(target),
            "Unsafe relative pin drive: "+str(target))
        bases = [Path(containing_path).resolve().parent, *roots]
        allowed = tuple(Path(base).resolve() for base in bases)
        candidates = []
        for base in bases:
            base = Path(base).resolve()
            path = (base/target).resolve()
            if not any(path.is_relative_to(boundary) for boundary in allowed):
                continue  # An alternative base must never read outside all declared roots.
            if path not in candidates:
                candidates.append(path)
        _legacy.require(candidates, "Unsafe relative pin escaped every declared base: "+str(target))
    found = []
    for candidate in candidates:
        physical = _io_path(candidate)
        if not physical.is_file():
            continue
        actual = sha(candidate)
        if "bytes" in receipt:
            _legacy.require(type(receipt["bytes"]) is int and receipt["bytes"] >= 0
                and physical.stat().st_size == receipt["bytes"], "Pinned dependency byte count changed: "+str(candidate))
        found.append((candidate, actual))
    _legacy.require(found, "Pinned dependency not found under declared bases: "+str(target))
    _legacy.require(len({value for _, value in found}) == 1,
        "Ambiguous different-content relative pin candidates: "+str(target))
    _legacy.require(all(actual == receipt["sha256"] for _, actual in found),
        "Pinned dependency changed under declared bases: "+str(target)+" from "+str(containing_path))
    return tuple(path for path, _ in found)


def source_paths(base_repo):
    _legacy.require(sha(LEGACY_SOURCE) == LEGACY_SOURCE_SHA256, "Sealed intrinsic observer source changed")
    return sorted({*map(Path, _original_source_paths(base_repo)), Path(__file__).resolve()}, key=str)


def bindings(args, jobs):
    """Preserve the sealed graph and guards, resolving relative exact pins safely."""
    result, expanded, boundaries = {}, set(), []
    roots = declared_roots(args)
    def add(path, expected=None, recurse=True):
        path = Path(path).resolve()
        key, actual = str(path), sha(path)
        _legacy.require(expected is None or expected == actual, "Pinned dependency changed before monitor binding: "+key)
        _legacy.require(key not in result or result[key] == actual, "Conflicting source/dependency pin")
        result[key] = actual
        if not recurse or key in expanded:
            return
        expanded.add(key)
        try:
            value = json.loads(read_bytes(path).decode("utf-8-sig"))
        except (ValueError, UnicodeError):
            return
        if isinstance(value, dict) and value.get("schema") in NON_NUMERICAL_FRONTIERS:
            boundaries.append(dict(path=key, sha256=actual, schema=value["schema"],
                reason=NON_NUMERICAL_FRONTIERS[value["schema"]], container_bytes_frozen=True,
                historical_descendants_required_by_current_numerical_pipeline=False))
            return
        if (isinstance(value, dict) and value.get("schema") == "wang_accuracy_dt_study_preparation_v1"
                and isinstance(value.get("tasks"), dict) and "source" in value):
            # archived_inputs/_target_state consume the task contracts, not the
            # source of the historical preparer, superseded studies or objectives.
            omitted = sorted(set(value)-{"tasks", "schema"})
            boundaries.append(dict(path=key, sha256=actual, schema=value["schema"],
                reason="Historical study registration: expand every task contract/capsule; build-time source, superseded preflight/objective and older scope remain exact catalog bytes. Current executable sources are bound independently by static import closure.",
                expanded_fields=["tasks"], provenance_only_fields=omitted, container_bytes_frozen=True,
                historical_descendants_required_by_current_numerical_pipeline=False))
            value = value["tasks"]
        def walk(item):
            if isinstance(item, dict):
                if isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64:
                    for resolved in resolve_pin(item, path, roots):
                        add(resolved, item["sha256"])
                    return
                local_preparation = str(item.get("schema", "")).endswith("local_preparation_v1")
                for name, child in item.items():
                    if local_preparation and name == "deployment":
                        continue  # Same sealed exception: prepared pin predates submitted state.
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)
        walk(value)
    add(args.plan)
    add(args.prepared)
    for job in jobs:
        for name in ("bridge_lock", "deployment", "prior_history", "expected_request", "attestation", "local_preparation", "notebook", "paired_plan"):
            add(job[name]["path"], job[name]["sha256"])
    for path in source_paths(args.base_repo):
        add(path, recurse=False)
    bindings.last_resolution = dict(schema="intrinsic_runtime_pin_resolution_v1",
        declared_roots=[str(path) for path in roots],
        non_numerical_ancestry_boundaries=boundaries, bound_dependencies=len(result),
        runtime_adapter=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        sealed_observer=dict(path=str(LEGACY_SOURCE), sha256=LEGACY_SOURCE_SHA256))
    return result


def run(args):
    _legacy.bindings = bindings
    return _legacy.run(args)


def __getattr__(name):
    return getattr(_legacy, name)


def main():
    global CONFIGURED_PIN_ROOTS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pin-root", action="append", type=Path, default=[])
    extra, remaining = parser.parse_known_args()
    CONFIGURED_PIN_ROOTS = tuple(extra.pin_root)
    sys.argv = [sys.argv[0], *remaining]
    _legacy.bindings = bindings
    _legacy.main()


if __name__ == "__main__":
    main()
