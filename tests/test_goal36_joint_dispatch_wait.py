from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import run_goal36_reserved_joint as runner


class JointDispatchWaitTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.run = self.work / "kaggle_parallel_vision/joint-test"
        self.run.mkdir(parents=True)
        self.receipt = self.run / "joint_dispatch_wait_01.json"
        self.registration = self.work / "registration.json"
        self.smoke = self.work / "smoke/smoke_controller.json"
        self.matched = self.work / "matched/goal36_continuation.json"
        prep = self.matched.parent / "preparation.json"
        runner.write_json(prep, dict(state=str(self.matched.parent / "deployment.json")))
        runner.write_json(self.registration, dict(schema="goal36_offline_joint_execution_v1", run_id=self.run.name,
                          state=str(self.run / "deployment.json"), original_execution=dict(sha256="original")))
        self.original = dict(smoke=dict(finite_controller=str(self.smoke), ref="owner/smoke", version=1,
                                       jobs=dict(sha256="jobs"), server_submission=dict(sha256="server")),
                             matched=dict(preparation=runner.binding(prep)))
        self.set_dependency("QUEUED", "monitoring", "waiting_for_unique_smoke_controller")
        work = patch.object(runner, "WORK", self.work)
        work.start()
        self.addCleanup(work.stop)

    def set_dependency(self, native, smoke, matched):
        runner.write_json(self.smoke, dict(schema="column_joint_cuda_smoke_controller_v1", ref="owner/smoke", version=1,
                          jobs_manifest_sha256="jobs", server_audit_sha256="server", exact_status=native, status=smoke,
                          backup_complete=smoke == "terminal_preserved"))
        runner.write_json(self.matched, dict(schema="finite_goal36_smoke_to_matched_v1", registration_sha256="original",
                                           status=matched))

    def gate(self, *, ready=False, disk=True):
        return (None, self.original, None, None, None,
                dict(gates=dict(independent_smoke=ready, matched_TRAIN_review=ready, disk=disk)))

    def test_wait_then_use_existing_execute_once(self):
        def finish(_seconds):
            self.set_dependency("COMPLETE", "terminal_preserved", "matched_TRAIN_pilot_review_ready")

        with patch.object(runner, "gate", side_effect=[self.gate(), self.gate(ready=True)]) as gate, \
                patch.object(runner, "smoke_proof", return_value={}), \
                patch.object(runner.time, "sleep", side_effect=finish) as sleep, \
                patch.object(runner, "execute", return_value=0) as execute:
            self.assertEqual(runner.wait_and_execute(self.registration), 0)
            sleep.assert_called_once_with(60)
            execute.assert_called_once_with(self.registration.resolve())
            self.assertEqual(gate.call_count, 2)
            with self.assertRaises(FileExistsError):
                runner.wait_and_execute(self.registration)
        receipt = runner.read(self.receipt)
        self.assertEqual(receipt["status"], "execution_returned")
        self.assertTrue(receipt["dispatch_attempted"])
        self.assertGreater(receipt["pid"], 0)

    def test_terminal_failure_blocks_without_sleep_or_dispatch(self):
        self.set_dependency("ERROR", "monitoring", "waiting_for_unique_smoke_controller")
        with patch.object(runner, "gate", return_value=self.gate()), \
                patch.object(runner.time, "sleep") as sleep, patch.object(runner, "execute") as execute:
            self.assertEqual(runner.wait_and_execute(self.registration), 2)
            sleep.assert_not_called()
            execute.assert_not_called()
        receipt = runner.read(self.receipt)
        self.assertEqual(receipt["status"], "dependency_or_gate_blocked")
        self.assertIn("ERROR", receipt["error"])
        self.assertFalse(receipt["dispatch_attempted"])

    def test_fresh_storage_failure_blocks_ready_dependencies(self):
        self.set_dependency("COMPLETE", "terminal_preserved", "matched_TRAIN_pilot_review_ready")
        with patch.object(runner, "gate", side_effect=[self.gate(), self.gate(ready=True, disk=False)]), \
                patch.object(runner, "smoke_proof", return_value={}), patch.object(runner, "execute") as execute:
            self.assertEqual(runner.wait_and_execute(self.registration), 2)
            execute.assert_not_called()
        self.assertIn("storage", runner.read(self.receipt)["error"])

    def test_missing_matched_receipt_fails_closed(self):
        self.matched.unlink()
        with patch.object(runner, "gate", return_value=self.gate()), patch.object(runner, "execute") as execute:
            self.assertEqual(runner.wait_and_execute(self.registration), 2)
            execute.assert_not_called()
        self.assertIn("goal36_continuation.json", runner.read(self.receipt)["error"])


if __name__ == "__main__":
    unittest.main()
