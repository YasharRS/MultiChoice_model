"""Focused local half-input, exact packet and configured-finalizer tests."""
import argparse
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import half_rank_one_support_01 as half
import finalize_half_rank_one_01 as finalizer

PREP = half.OUT / "shared_K3_rank_one_half_preparation_01"


class HalfPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = half.read(PREP / "half_preparation_receipt.json")
        cls.manifest_path = half.checked(cls.receipt["input_manifest"])
        cls.manifest = half.read(cls.manifest_path)
        cls.data = half.load_half_export(cls.manifest_path)
        cls.sealed = half.read(half.checked(cls.receipt["deployment"]))
        cls.direction = half.read(half.checked(cls.manifest["pins"]["direction"]))
        cls.w0 = half.np.load(half.checked(cls.direction["base_head"]), allow_pickle=False)
        cls.head = half.np.load(half.checked(cls.manifest["payloads"]["candidate_shared_head"]), allow_pickle=False)

    def test_actual_half_reconstructs_frozen_same_direction(self):
        a, b = (half.np.asarray(self.direction[name], dtype=half.np.float64) for name in ("a", "b"))
        self.assertTrue(half.np.array_equal(self.head, self.w0 + .5 * a[:, None] * b))
        self.assertTrue(half.np.array_equal(self.head[:, 0], self.w0[:, 0]))
        self.assertEqual(self.manifest["identity"]["direction"], half.FROZEN_DIRECTION_SHA)
        self.assertEqual(self.data["candidate_evidence"].shape, (540, 30, 3))
        self.assertEqual(self.data["candidate_evidence"].dtype, half.np.float64)
        self.assertLess(self.data["domain"]["maximum_dt_times_rate"], 1.)

    def test_original_R1_worker_accepts_half_identity_without_source_change(self):
        from tools import shared_rank_one_wang_native as worker
        self.assertEqual(worker.validate_request(self.sealed["request"]), self.sealed["request"])
        self.assertEqual(self.sealed["request"]["repeat_ids"], [0])
        self.assertEqual(self.sealed["parents"], [])
        self.assertFalse(self.sealed["submission_admitted"])

    def test_amplitude_or_direction_or_double_scaling_rejected(self):
        for change in ("amplitude", "direction", "scaling"):
            manifest = deepcopy(self.manifest)
            if change == "amplitude":
                manifest["half_amplitude_experiment"]["amplitude"] = .75
            elif change == "direction":
                manifest["identity"]["direction"] = "0" * 64
            else:
                manifest["identity"]["class_gain_spec"]["class_log_gains"] = [0., .1, -.1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                half.validate_half_manifest(manifest)

    def test_old_full_amplitude_validator_rejects_half_head(self):
        phi = half.np.load(half.checked(self.direction["feature_array"]), mmap_mode="r", allow_pickle=False)
        technical = half.checked(self.manifest["payloads"]["original_technical_evidence"]).read_bytes()
        with self.assertRaisesRegex(ValueError, "registered rank-one update"):
            half.ORIGINAL_CHECK_ARRAYS(self.manifest, self.direction, phi, self.w0, self.head,
                                       self.data["candidate_evidence"], technical)

    def test_head_change_or_postrelu_average_rejected(self):
        phi = half.np.load(half.checked(self.direction["feature_array"]), mmap_mode="r", allow_pickle=False)
        technical = half.checked(self.manifest["payloads"]["original_technical_evidence"]).read_bytes()
        bad = self.head.copy(); bad[0, 1] += 1e-7
        with self.assertRaisesRegex(ValueError, "exactly W0"):
            half.check_half_arrays(self.manifest, self.direction, phi, self.w0, bad, self.data["candidate_evidence"], technical)
        full = half.np.load(half.checked(half.read(half.FULL_MANIFEST)["payloads"]["candidate_DATA_evidence"]), allow_pickle=False)
        averaged = (full + self.data["original_evidence"]) / 2
        self.assertFalse(half.np.array_equal(averaged, self.data["candidate_evidence"]))
        with self.assertRaisesRegex(ValueError, "does not reconstruct"):
            half.check_half_arrays(self.manifest, self.direction, phi, self.w0, self.head, averaged, technical)

    def test_exact_uploaded_overlay_bootstrap_and_unchanged_native_sources(self):
        from tools import collect_shared_rank_one_wang as collector
        deploy, audit = collector.adaptive.modules(half.APPROVED)
        preparation = half.read(Path(self.receipt["deployment"]["path"]).with_name("local_preparation.json"))
        overlay = collector.rank_one_uploaded_overlay(audit, self.sealed)
        expected = collector.expected_overlay(half.APPROVED, deploy, self.sealed, preparation, self.data)
        self.assertEqual(overlay, expected)
        half.verify_half_bootstrap(deploy, self.sealed, overlay, self.data)
        for name in ("shared_rank_one_wang_native.py", "shared_rank_one_wang_hosted_entry.py"):
            self.assertEqual(overlay["tools/" + name], (half.REPO / "tools" / name).read_bytes())
        self.assertNotIn("import_native_cache.json", overlay)
        self.assertNotIn("target.json", overlay)

    def test_safe_display_handles_actual_stage_without_recommendation(self):
        book = half.read(half.checked(self.sealed["notebook"]))
        source = "".join(next(c["source"] for c in book["cells"] if c["cell_type"] == "code"))
        self.assertIn('"recommended": report.get("recommended")', source)
        self.assertNotIn('"recommended": report["recommended"]', source)
        expression = next(node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Dict)
                          and any(isinstance(key, ast.Constant) and key.value == "recommended" for key in node.keys))
        result = eval(compile(ast.Expression(expression), "safe_summary_only", "eval"),
                      dict(report=dict(status="native_stage_measured", accepted=False), output="local"))
        self.assertIsNone(result["recommended"])
        self.assertFalse(result["accepted"])

    def test_input_audit_patch_restores_on_failure(self):
        original = half.core.check_arrays
        with patch.object(half, "ORIGINAL_LOAD_EXPORT", side_effect=ValueError("sentinel")):
            with self.assertRaisesRegex(ValueError, "sentinel"):
                half.load_half_export(self.manifest_path)
        self.assertIs(half.core.check_arrays, original)


class FinalizerTests(unittest.TestCase):
    def test_only_collector_route_and_extra_pins_changed(self):
        original = finalizer.load_original()
        source = inspect.getsource(original.run)
        adapted = finalizer.configured_run_source(source)
        self.assertIn("process = subprocess.Popen(command", adapted)
        self.assertIn("process.wait(timeout=1800)", adapted)
        self.assertIn("collector_liveness_unresolved", adapted)
        with self.assertRaises(ValueError):
            finalizer.configured_run_source(source.replace('collector = ROOT / "tools/collect_shared_rank_one_wang.py"', 'collector = None'))

    def make_terminal(self, root, status="COMPLETE"):
        original = finalizer.load_original()
        deployment = root / "deployment.json"
        deployment.write_text(json.dumps(dict(job=dict(kernel_slug="arminarabi/test-half"))), encoding="utf-8")
        inventory = root / "terminal_inventory.json"
        inventory.write_text(json.dumps(dict(ref="arminarabi/test-half", version_number=1, session_status=status,
            backup_complete=True, listing_stale=False, status="backed_up", available_files=3, downloaded_files=3)), encoding="utf-8")
        state = dict(schema="shared_K3_connector_backup_observer_v1", deployment=original.pin(deployment),
            ref="arminarabi/test-half", version=1, status="terminal_backup_ready_for_independent_review",
            terminal_inventory=original.pin(inventory), task_status=status, backup_complete=True)
        observer = root / "controller.json"
        observer.write_text(json.dumps(state), encoding="utf-8")
        return original, deployment, inventory, observer

    def test_error_or_incomplete_terminal_backup_cannot_collect(self):
        with tempfile.TemporaryDirectory() as folder:
            original, deployment, inventory, observer = self.make_terminal(Path(folder), "ERROR")
            with self.assertRaises(ValueError):
                original.terminal_inventory(original.read(observer), deployment)
            state = original.read(observer); state["task_status"] = "COMPLETE"
            with self.assertRaises(ValueError):
                original.terminal_inventory(state, deployment)

    def test_actual_child_handle_command_and_bank_validation_with_mock_child(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original, deployment, inventory, observer = self.make_terminal(root)
            args = argparse.Namespace(output=root / "finalizer", deployment=deployment, observer=observer,
                max_seconds=60, numerical_python=Path("BOUND_NUMERICAL_PYTHON"), base_repo=half.APPROVED)
            commands = []
            class Child:
                pid = 13579
                def __init__(self, command, **kwargs):
                    commands.append(command)
                    result = Path(command[command.index("--output") + 1]); result.mkdir()
                    (result / "verified_bank.json").write_text(json.dumps(dict(
                        schema="shared_K3_connector_verified_native_bank_v1", deployment=original.pin(deployment),
                        inventory=original.pin(inventory), accepted=False)), encoding="utf-8")
                def wait(self, timeout):
                    if timeout != 1800:
                        raise ValueError("Changed child watchdog")
                    return 0
            with patch.object(original.subprocess, "Popen", Child):
                self.assertEqual(finalizer.run(args), 0)
            self.assertEqual(Path(commands[0][2]), finalizer.HALF_COLLECTOR)
            state = original.read(args.output / "finalizer.json")
            self.assertEqual(state["collector_pid"], 13579)
            self.assertEqual(state["status"], "native_bank_collected")
            self.assertFalse(state["accepted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
