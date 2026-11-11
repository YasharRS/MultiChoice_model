"""Derive the paired-image worker from the byte-exact validated dual-GPU executor."""

import ast
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PARENT = "behavioral/research/recurrence_image_gpu.py"
PARENT_SHA256 = "debec73e5ef2209e162c6faa7678d265849a8ee982af46ccb8a93518513b08fa"
MODULE = "behavioral/research/paired_recurrence_gpu.py"
FUNCTIONS = ("merge_worker_results", "child", "run_stage")
HEADER = '''"""Run the registered same-input OFF trajectories on two physical GPUs."""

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
from behavioral.research.dual_gpu import native_equal, wait_file
from behavioral.research.paired_recurrence_bank import (
    BACKEND, DATA_PHASE, SEED, FrozenBatches, dispatch, save_batch, validate_job,
)
from behavioral.research.recurrence_image_gpu import (
    physical_device, validate_counts, verify_old_anchor, worker_environment,
)
from bridge.runner import progress
from decision.config import WangConfig
'''
FOOTER = """
if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    args = parser.parse_args()
    result = child(read(args.payload))
    raise SystemExit(0 if result['status'] == 'complete' else 2)
"""
CAPSULE = "capsule=EvidenceCapsule(source,job['evidence_capsule']['manifest_sha256'],job['tasks'][0],job['expected_checkpoint_sha256'][job['tasks'][0]])"
CHANGES = {
    "child": (
        (CAPSULE, "capsule = FrozenBatches(source, job)"),
        ("batch_input(capsule,batch,cfg)", "capsule.batch_input(batch, cfg)"),
        (
            "            raw=model.collect();metadata=save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)",
            """            raw = model.collect()
            validate_counts(raw, cfg.n_choices)
            metadata = save_batch(destination, batch, raw, e, gain, valid, parameters, cfg, job, audit)""",
        ),
    ),
    "run_stage": (
        (
            """    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not True or job['circuit_variant']!='true_recurrence_transmission_runtime_v30':
        raise ValueError('Explicit locked full-Wang parallel backend required')
    from behavioral.research.case_locked_readout import validate_policy
    validate_policy(job['decision_readout'])
    cfg=WangConfig(job['n_choices'],batch_size=20,seed=native_seed_for_job(job),stim_on_ms=50,stim_off_ms=job['stimulus_envelope_ms'])""",
            """    validate_job(job)
    cfg = WangConfig(job['n_choices'], batch_size=20, seed=SEED, stim_on_ms=50, stim_off_ms=1050)""",
        ),
        (
            "recurrent_fitting=True,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,optimized_circuit_parameters=job['changed_parameters'],",
            "recurrent_fitting=False,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,optimized_circuit_parameters=[],",
        ),
        (CAPSULE, "capsule = FrozenBatches(source, job)"),
        (
            "        for batch in plan['batches']:batch_input(capsule,batch,cfg)\n",
            "",
        ),
        (
            "        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')",
            """        result['trial_count'] = sum(row['n'] for row in result['batches'] if row['phase'] == DATA_PHASE)
        if result['trial_count'] != plan['coverage']['native_data_paths']:
            raise ValueError('Completed native data count differs from the paired shard')
        report['gpu_validation'] = read(root/'gpu_validation/report.json')""",
        ),
    ),
}


def render(root=ROOT):
    parent = (Path(root) / PARENT).read_bytes()
    if sha256(parent).hexdigest() != PARENT_SHA256:
        raise ValueError("The validated dual-GPU executor bytes changed")
    source = parent.decode("utf-8")
    nodes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    blocks = []
    for name in FUNCTIONS:
        block = ast.get_source_segment(source, nodes[name])
        for old, new in CHANGES.get(name, ()):
            if block.count(old) != 1:
                raise ValueError(f"Expected exactly one registered adaptation in {name}")
            block = block.replace(old, new)
        blocks.append(block)
    result = HEADER + "\n\n" + "\n\n\n".join(blocks) + "\n\n" + FOOTER
    ast.parse(result, filename=MODULE)
    return result.encode("utf-8")

