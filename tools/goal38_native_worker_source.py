"""Render a task-generic prototype worker from the verified native executor."""

import ast
from hashlib import sha256
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
PARENT = "behavioral/research/constrained_brier_native_gpu.py"
PARENT_SHA = "99ee8e570b3800cc97eee7cc3881411e4be2b6fc26b482012101360301efb244"
MODULE = "behavioral/research/goal38_descriptive_native_gpu.py"
FUNCTIONS = ("merge_worker_results", "device_gate", "child", "coordinate_replay", "run_stage")
HEADER = '''"""Goal38 full-corpus native worker, derived from the verified Goal37 CUDA executor."""

from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research.case_parallel_gpu import physical_device, save_batch, validate_counts, worker_environment
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.descriptive_native_contract import (
    BACKEND, CIRCUIT_VARIANT, DATA, SEED, TECHNICAL, batch_input, dispatch,
    load_archive, load_capsule, physical_parameters, preflight_job, require, verify_anchor,
)
from behavioral.research.dual_gpu import native_equal, wait_file
from bridge.runner import progress
from decision.config import WangConfig
'''

CHANGES = {
    "device_gate": [("'--k', '4'", "'--k', str(payload['config']['n_choices'])")],
    "child": [
        ("physical_parameters()", "physical_parameters(plan)"),
        ("np.zeros((30000, 20, 4))", "np.zeros((30000, 20, cfg.n_choices))"),
        ("batch_input(capsule, batch, cfg)", "batch_input(capsule, batch, cfg, job, code)"),
        ("save_batch(destination, batch, raw, e, gain, valid, old, capsule, cfg, job)",
         "save_batch(destination, batch, raw, e, gain, valid, old, capsule, cfg,\n"
         "                              dict(job, evidence_capsule=job['descriptive_evidence']))"),
        ("constrained_evidence_sha256=job['constrained_evidence']['manifest_sha256']",
         "descriptive_evidence_sha256=job['descriptive_evidence']['manifest_sha256']"),
        ("chosen['choice'], 4)", "chosen['choice'], cfg.n_choices)"),
    ],
    "coordinate_replay": [
        ("def coordinate_replay(root, peers, allocation, deadline):",
         "def coordinate_replay(root, peers, allocation, deadline, n_choices):"),
        ("validate_counts(candidate, 4)", "validate_counts(candidate, n_choices)"),
    ],
    "run_stage": [
        ("WangConfig(4,", "WangConfig(job['n_choices'],"),
        ("evidence_capsule_sha256=job['evidence_capsule']['manifest_sha256'],\n"
         "                  constrained_evidence_sha256=job['constrained_evidence']['manifest_sha256'],",
         "descriptive_evidence_sha256=job['descriptive_evidence']['manifest_sha256'],"),
        ("goal37_K4_constrained_connector_gpu_report_v1", "goal38_descriptive_native_gpu_report_v1"),
        ("physical_parameters().to_dict()", "physical_parameters(plan).to_dict()"),
        ("human_TRAIN_connector=True", "full_corpus_descriptive_connector=True"),
        ("batch_input(capsule, batch, cfg)", "batch_input(capsule, batch, cfg, job, code)"),
        ("coordinate_replay(root, peers, allocation, work_deadline)",
         "coordinate_replay(root, peers, allocation, work_deadline, cfg.n_choices)"),
        ("K4 fixed connector paired R0 on two physical devices",
         "Goal38 shared-head full-corpus R0 on two physical devices"),
        ("paths == (0 if ineligible else 200)", "paths == (0 if ineligible else plan['coverage']['native_data_paths'])"),
    ],
}

FOOTER = '''
if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    args = parser.parse_args()
    value = child(read(args.payload))
    raise SystemExit(0 if value['status'] == 'complete' else 2)
'''


def render():
    raw = (ROOT / PARENT).read_bytes()
    if sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError("Only the exact independently verified executor can be used")
    source = raw.decode("utf-8")
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    functions = []
    for name in FUNCTIONS:
        block = textwrap.dedent(ast.get_source_segment(source, nodes[name]))
        for old, new in CHANGES.get(name, []):
            if block.count(old) != 1:
                raise ValueError(f"Expected one verified adaptation in {name}")
            block = block.replace(old, new)
        functions.append(block)
    result = HEADER + "\n\n" + "\n\n\n".join(functions) + "\n\n" + FOOTER
    ast.parse(result, filename=MODULE)
    return result.encode("utf-8")


if __name__ == "__main__":
    print(sha256(render()).hexdigest())

