"""Offline focused tests; never invoke collection, network, or native simulation."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect_exact_rank_one_terminal_error_01 as recovery

BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
JOB = BASE / "work/k3_rank_one_n1/amiralikoohpayeh/t11-rank-one-1e3d102d058d"
ARCHIVE = JOB / "artifact_backups/t11-rank-one-1e3d102d058d/ad6039f15f3e/v1"
APPROVED = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_approved_c119e37")


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sealed = recovery.read(JOB / "deployment.json")
        cls.stage = recovery.read(ARCHIVE / "stage_result-723a56e1da3a2f.json")
        cls.identity = recovery.read(ARCHIVE / "source_identity-e044b0caf72cb7.json")
        cls.measurements = recovery.read(ARCHIVE / "native_stage_measurements-b46e832d6629e9.json")
        cls.technical = recovery.read(ARCHIVE / "technical_failure-5740a8b62066a6.json")
        cls.events = recovery.read(ARCHIVE / "published-kernel.log")
        cls.inventory_path = JOB / "artifact_inventory/t11-rank-one-1e3d102d058d.json"
        cls.inventory = recovery.read(cls.inventory_path)
        cls.source = "".join(next(cell["source"] for cell in recovery.read(JOB / "fit.ipynb")["cells"]
                                 if cell["cell_type"] == "code"))
        text = (APPROVED / "tools/review_wang_accuracy_dt_native.py").read_text(encoding="utf-8")
        cls.original_source = ast.get_source_segment(text, next(node for node in ast.parse(text).body
                                            if isinstance(node, ast.FunctionDef) and node.name == "complete_inventory"))

    def proof(self, **changes):
        values = dict(stage=self.stage, identity=self.identity, measurements=self.measurements,
                      technical=self.technical, events=self.events, sealed=self.sealed, source=self.source)
        values.update(changes)
        return recovery.stage_and_log_proof(**values)

    def test_actual_published_failure_is_recognized_without_collection(self):
        result = self.proof()
        self.assertEqual(result["reported_DATA_batches"], 54)
        self.assertTrue(result["final_progress_before_traceback"])
        self.assertTrue(result["raw_independent_audits_required"])
        self.assertEqual(result["producer_coverage"]["candidate"]["producer_rows"], 540)

    def archive_fixture(self):
        return SimpleNamespace(value=self.inventory, verified={item["name"]: Path(item["local_path"])
            for item in self.inventory["files"] if item.get("backup_status") in ("downloaded", "verified")})

    def test_actual_archived_admission_evidence_without_collection(self):
        # This reads only the bound stage, source, failure and log. It does not
        # invoke the collector or claim independent raw native verification.
        proof = recovery.error_evidence(self.archive_fixture(), self.sealed, self.inventory_path, JOB)
        self.assertEqual(proof["authoritative_terminal_status"], "ERROR")
        self.assertFalse(proof["accepted"])
        self.assertEqual(proof["new_native_runs"], 0)

    def test_missing_raw_control_or_data_proof_rejected(self):
        for name in ("control-1", "batch-0026"):
            archive = self.archive_fixture()
            physical = self.measurements["candidate"]["physical_identity"]
            archive.verified.pop(f"wang_fit/native/trials/{physical}/repeat-00/{name}/verified.json")
            with self.subTest(proof=name), self.assertRaises(ValueError):
                recovery.error_evidence(archive, self.sealed, self.inventory_path, JOB)

    def test_foreign_source_and_version_rejected(self):
        for field in ("source_fingerprint", "version"):
            sealed = deepcopy(self.sealed)
            if field == "version":
                sealed["submission"]["version_number"] = 2
            else:
                sealed[field] = "0" * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.proof(sealed=sealed)

    def test_unfinished_stage_or_missing_arm_rejected(self):
        stage = deepcopy(self.stage)
        stage["status"] = "native_measurement"
        with self.assertRaises(ValueError):
            self.proof(stage=stage)
        measurements = dict(reference=self.measurements["reference"])
        with self.assertRaises(ValueError):
            self.proof(measurements=measurements)

    def test_incomplete_rows_or_failed_nominal_controls_rejected(self):
        for field in ("rows", "controls"):
            measurements = deepcopy(self.measurements)
            arm = measurements["candidate"]["readouts"]["25.0"]
            if field == "rows":
                arm["rows"].pop()
            else:
                arm["controls"]["0"]["preferred"]["eligible"] = False
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.proof(measurements=measurements)

    def test_other_technical_failure_rejected(self):
        with self.assertRaises(ValueError):
            self.proof(technical=dict(status="technical_failure", detail="CUDA failure"))

    def test_missing_final_54_progress_rejected(self):
        events = [event for event in self.events if 'native_stage_measured' not in event.get("data", "")]
        with self.assertRaises(ValueError):
            self.proof(events=events)

    def test_traceback_before_final_progress_rejected(self):
        events = [dict(stream_name="stderr", data="Traceback (most recent call last):\n")] + self.events
        with self.assertRaises(ValueError):
            self.proof(events=events)

    def test_reporting_boundary_changed_rejected(self):
        with self.assertRaises(ValueError):
            self.proof(source=self.source.replace('"recommended": report["recommended"]', '"recommended": 123'))

    def test_terminal_adaptation_is_reversible_single_predicate_change(self):
        adapted = recovery.adapt_inventory_source(self.original_source)
        self.assertEqual(adapted.replace(recovery.TERMINAL_AFTER, recovery.TERMINAL_BEFORE), self.original_source)
        with self.assertRaises(ValueError):
            recovery.adapt_inventory_source(self.original_source.replace(recovery.TERMINAL_BEFORE, "True"))

    def inventory_reader(self, status="ERROR", mutate=None, adapted=True):
        archive = SimpleNamespace(unavailable=[], verified={"one": Path("one")},
            files={"one": dict(currently_published=True)},
            value=dict(session_status=status, backup_complete=True, listing_stale=False, available_files=1, downloaded_files=1))
        if mutate:
            mutate(archive)
        namespace = dict(bind=lambda path: dict(path=str(path)), Path=Path, require=recovery.require,
                         WindowsArtifactInventory=lambda *args: archive)
        source = recovery.adapt_inventory_source(self.original_source) if adapted else self.original_source
        exec(compile(source, "inventory_test_only", "exec"), namespace)
        return namespace["complete_inventory"](Path("inventory.json"), Path("archive"), recovery.EXPECTED_REMOTE)

    def test_only_error_status_admitted_and_authority_retained(self):
        archive, _ = self.inventory_reader()
        self.assertEqual(archive.value["session_status"], "ERROR")
        with self.assertRaises(ValueError):
            self.inventory_reader(status="COMPLETE")
        with self.assertRaises(ValueError):
            self.inventory_reader(adapted=False)
        archive, _ = self.inventory_reader(status="COMPLETE", adapted=False)
        self.assertEqual(archive.value["session_status"], "COMPLETE")

    def test_all_original_nonterminal_inventory_guards_remain_enforced(self):
        mutations = dict(
            unavailable=lambda archive: setattr(archive, "unavailable", ["missing"]),
            incomplete=lambda archive: archive.value.update(backup_complete=False),
            stale=lambda archive: archive.value.update(listing_stale=True),
            count=lambda archive: archive.value.update(downloaded_files=0),
            missing_verified=lambda archive: setattr(archive, "verified", {}),
            unpublished=lambda archive: archive.files["one"].update(currently_published=False))
        for name, mutation in mutations.items():
            with self.subTest(guard=name), self.assertRaises(ValueError):
                self.inventory_reader(mutate=mutation)

    def test_wrong_remote_rejected_by_original_owner_version_guards(self):
        namespace = dict(bind=lambda path: dict(path=str(path)), Path=Path, require=recovery.require,
                         WindowsArtifactInventory=lambda *args: self.fail("Foreign remote reached inventory"))
        exec(compile(recovery.adapt_inventory_source(self.original_source), "remote_test_only", "exec"), namespace)
        with self.assertRaises(ValueError):
            namespace["complete_inventory"]("inventory", "archive", dict(recovery.EXPECTED_REMOTE, version=0))

    def test_intake_and_inventory_functions_restored_after_failure(self):
        original_reader = lambda *args: None
        audit = SimpleNamespace(__file__=str(APPROVED / "tools/review_wang_accuracy_dt_native.py"),
                                complete_inventory=original_reader)
        original_intake = lambda *args: dict(audit=audit, sealed=self.sealed)
        collector = SimpleNamespace(intake=original_intake)
        with patch.object(recovery.inspect, "getsource", return_value=self.original_source):
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with recovery.installed_error_admission(collector, JOB / "deployment.json", {}):
                    collector.intake(APPROVED, JOB / "deployment.json")
                    self.assertIsNot(audit.complete_inventory, original_reader)
                    raise RuntimeError("sentinel")
        self.assertIs(collector.intake, original_intake)
        self.assertIs(audit.complete_inventory, original_reader)


if __name__ == "__main__":
    unittest.main(verbosity=2)
