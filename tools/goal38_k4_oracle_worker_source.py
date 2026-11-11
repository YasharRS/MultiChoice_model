"""Render the bounded K4 image oracle from the exact frozen K3 worker."""

import ast
from hashlib import sha256
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
PARENT = "behavioral/research/goal38_k3_image_oracle_gpu.py"
PARENT_SHA = "c8054660603c746fa4b6962b26235f747b079daea66d414dd447662b725b3faf"
HELPER = "tools/prepare_goal38_k3_image_oracle.py"
HELPER_SHA = "24725b74565a7bc25cfd1058fbbcc1f058358fe9134b222575475b378dc4f485"
MODULE = "behavioral/research/goal38_k4_image_oracle_gpu.py"
WORKER_NODES = (
    "configuration", "verify_rate_perturbation", "preflight_job", "stimulus", "ArchivedMapping",
    "device_gate", "child", "approve_anchors", "approve_neutral", "run_stage",
)

HEADER = '''"""Run the fixed K4 rate intervention after exact packed K4 CUDA replay."""

from argparse import ArgumentParser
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
from behavioral.research.descriptive_native_contract import IMAGE, PROTECTED, bound, load_archive, physical_parameters, verify_anchor
from behavioral.research.dual_gpu import native_equal, wait_file
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools.prepare_goal38_k3_image_oracle import digest_array, require, slot_proof


TASK = "4class"
K = 4
PATHS = 80
PACKS = 8
ORIGINAL_GROUPS = 32
DATA_PHASE = "goal38_K4_image_oracle_coarse_share_R0"
PARITY_PHASE = "goal38_K4_image_oracle_packed_neutral_anchor"
BACKEND = "two_gpu_goal38_K4_image_oracle_R0_v1"
CIRCUIT_VARIANT = "protected_physics_descriptive_head_v1"
ORIGINAL_CIRCUIT_VARIANT = "extended_runtime_v2"
SEED = 2026110201
GAIN = 283.06957658674565
READOUT = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
REFS = PROTECTED[TASK]["refs"]
REF = REFS[0]
ANCHOR_BATCH = 2
ANCHOR_RAW = "5b6b12a77e1e134d1c57635525a435d5152c38b57cb2ef95ff8f6f921022de92"
ANCHOR_READOUT = "f68146f0db08ecbd7d6054cb0fed86fb9893d657c02af69c06a477a2aef70aae"
NOISES = {.68, .74, .8, .86, .92}
ASSIGNMENT = {str(gpu): list(range(gpu, PACKS, 2)) for gpu in (0, 1)}
'''

EDITS = {
    "verify_neutral_batch": (
        ("(20, 3, 30000)", "(20, K, 30000)"),
        ("(20, 30, 3)", "(20, 30, K)"),
    ),
    "configuration": (("WangConfig(3,", "WangConfig(K,"),),
    "verify_rate_perturbation": (
        ("(60, 30, 3)", "(PATHS, 30, K)"),
        ("raw K3 input", "raw K4 input"),
    ),
    "preflight_job": (
        ("fixed t11 metadata", "fixed K4 reference metadata"),
        ('job["n_choices"] == 3 and job["tasks"] == ["3class"]', 'job["n_choices"] == K and job["tasks"] == [TASK]'),
        ('job["expected_checkpoint_sha256"]["3class"] == PROTECTED["3class"]["checkpoint"]',
         'job["expected_checkpoint_sha256"][TASK] == PROTECTED[TASK]["checkpoint"]'),
        ("Wrong K3 fixed execution scope", "Wrong K4 fixed execution scope"),
        ("goal38_K3_image_oracle_rates_v1", "goal38_K4_image_oracle_rates_v1"),
        ('payload["indices"].shape == (60,)', 'payload["indices"].shape == (PATHS,)'),
        ("Expected only the 60 original indices", "Expected only the 80 original indices"),
        ('{"task": "3class", "batches": [{"setting": setting}]}', '{"task": TASK, "batches": [{"setting": setting}]}'),
        ('scope["task"] == "3class" and scope["circuit_variant"] == CIRCUIT_VARIANT',
         'scope["task"] == TASK and scope["circuit_variant"] == CIRCUIT_VARIANT\n'
         '            and scope["original_circuit_variant"] == ORIGINAL_CIRCUIT_VARIANT\n'
         '            and scope["mode"] == "same_cohort_target_informed_descriptive_pilot"'),
        ('setting["id"] == "joint-2ea97de7c3e9" and setting["evidence_case"] == "source_0"',
         'setting["id"] == "case-baseline" and setting["evidence_case"] == "causal-kernel"'),
        ('PROTECTED["3class"]["mapping"]', 'PROTECTED[TASK]["mapping"]'),
        ('setting["gain"] == 16. and setting["contrast"] == .25', 'setting["gain"] == 8. and setting["contrast"] == 1.'),
        ("The exact archived t11 circuit", "The exact archived four-choice circuit"),
        ("goal38_K3_image_oracle_packed_plan_v1", "goal38_K4_image_oracle_packed_plan_v1"),
        ('plan["archived_paired_R0_paths"] == 60', 'plan["archived_paired_R0_paths"] == PATHS'),
        ('len(plan["batches"]) == 6', 'len(plan["batches"]) == PACKS'),
        ("Expected six mandatory packed neutral comparisons", "Expected eight mandatory packed neutral comparisons"),
        ('p["ref"] == REF and p["version"]', 'p["ref"] in REFS and p["version"]'),
        ('item["label"] in range(3)', 'item["label"] in range(K)'),
        ('len(source_noises) == 12', 'len(source_noises) == 4 * K\n'
         '            and {ref for ref, _, _, _, _ in physical_paths} == set(REFS)\n'
         '            and len({(ref, version, batch) for ref, version, batch, _, _ in physical_paths}) == ORIGINAL_GROUPS'),
        ('for label in range(3)', 'for label in range(K)'),
        ("Exact original full K3 t11 anchor", "Exact original full K4 reference anchor"),
        ("validate_counts(raw, 3)", "validate_counts(raw, K)"),
        ("(20, 30, 3)", "(20, 30, K)"),
    ),
    "stimulus": (("(20, 30, 3)", "(20, 30, K)"),),
    "device_gate": (
        ('"--k", "3"', '"--k", str(K)'),
        ("Protected K3 CPU/CUDA fixture", "Protected K4 CPU/CUDA fixture"),
    ),
    "child": (
        ("(30000, 20, 3)", "(30000, 20, K)"),
        ("All six packed neutral buckets must pass", "All eight packed neutral buckets must pass"),
    ),
    "approve_anchors": (
        ('if 7 * max(row["wall_seconds"]', 'if (1 + 2 * len(ASSIGNMENT["0"])) * max(row["wall_seconds"]'),
    ),
    "approve_neutral": (
        ("its own three archived packed buckets", "its own four archived packed buckets"),
        ('len(recorded) == 6 and sum(x["paths"] for x in recorded) == 60',
         'len(recorded) == PACKS and sum(x["paths"] for x in recorded) == PATHS'),
        ("all 60 retained paths", "all 80 retained paths"),
        ("retained_technical_paths=60", "retained_technical_paths=PATHS"),
    ),
    "run_stage": (
        ("planned_batches=6, planned_candidate_paths=60", "planned_batches=PACKS, planned_candidate_paths=PATHS"),
        ("goal38_K3_image_oracle_gpu_report_v1", "goal38_K4_image_oracle_gpu_report_v1"),
        ("snn_training=False, recurrent_fitting=False, human_data_uploaded=False)",
         "snn_training=False, recurrent_fitting=False, human_data_uploaded=False,\n"
         "                  schedules_encode_coarse_aggregate_behavior=True, held_generalization_established=False)"),
        ("K3 image oracle: exact archived rates and unchanged Wang t11", "K4 image oracle: exact archived rates and unchanged Wang reference"),
        ("batches_total=6", "batches_total=PACKS"),
        ('list(range(6)) and sum(r["n"] for r in rows) == 60', 'list(range(PACKS)) and sum(r["n"] for r in rows) == PATHS'),
        ("actual_native_image_paths=60", "actual_native_image_paths=PATHS"),
    ),
}


def load_source(path, expected):
    raw = (ROOT / path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Immutable oracle dependency changed: {path}")
    return raw.decode("utf-8")


def adapted(source, node):
    block = dedent(ast.get_source_segment(source, node))
    for old, new in EDITS.get(node.name, ()):
        if block.count(old) != 1:
            raise ValueError(f"Expected one pinned source location in {node.name}: {old}")
        block = block.replace(old, new)
    return block


def render():
    source = load_source(PARENT, PARENT_SHA)
    helper = load_source(HELPER, HELPER_SHA)
    parent_tree = ast.parse(source)
    nodes = {node.name: node for node in parent_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    neutral, = (node for node in ast.parse(helper).body if isinstance(node, ast.FunctionDef)
                and node.name == "verify_neutral_batch")
    entry, = (node for node in parent_tree.body if isinstance(node, ast.If))
    result = "\n\n\n".join([HEADER.rstrip(), adapted(helper, neutral),
                            *(adapted(source, nodes[name]) for name in WORKER_NODES),
                            ast.get_source_segment(source, entry)]) + "\n"
    ast.parse(result, filename=MODULE)
    return result.encode("utf-8")


if __name__ == "__main__":
    print(sha256(render()).hexdigest())
