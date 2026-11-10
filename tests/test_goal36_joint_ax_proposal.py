from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import propose_goal36_joint_ax as proposal
from tools.column_joint_ax import client_for
from tools.ingest_goal36_joint_ax import attach


def fixture(k, n_full):
    names = proposal.order(k)
    base = dict.fromkeys(names, 0.0)
    base["contrast"] = .3 if k == 3 else .8
    points = [base] + [dict(base, **{name: base[name] + .04}) for name in names]
    if k == 3:
        points.append(dict(base, u0=-.04, log2_gain=.04))
    rows = []
    for i, point in enumerate(points):
        metrics = {name: -.01 + i * (j + 1) * .00011 for j, name in enumerate(proposal.GUARDS)}
        if i < n_full:
            metrics["J"] = .7 + i * .02
        rows.append(dict(trial_index=i, parameters=point, data=metrics, evaluation_key=str(i),
                         status="measured" if i < n_full else "choice_only"))
    return dict(task=f"{k}class", context="source_0", contract="synthetic", records=rows)


class ProposalTests(unittest.TestCase):
    def test_full_rank_and_observed_feasibility_are_required(self):
        state = fixture(3, 5)
        self.assertTrue(proposal.readiness(state)["qLogNEI_input_ready"])
        self.assertFalse(proposal.readiness(fixture(3, 4))["qLogNEI_input_ready"])
        self.assertFalse(proposal.readiness(fixture(4, 5))["qLogNEI_input_ready"])
        self.assertTrue(proposal.readiness(fixture(4, 6))["qLogNEI_input_ready"])
        for row in state["records"]:
            row["data"]["choice_jsd"] = 1e-16
        self.assertFalse(proposal.readiness(state)["qLogNEI_input_ready"])
        state["records"][0]["status"] = "pending"
        with self.assertRaisesRegex(ValueError, "Resolve pending"):
            proposal.readiness(state)

    def test_receipt_and_terminal_hashes_fail_closed(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "column-joint-fixture"
            execution, receipt = work / "execution.json", work / "ax_ingestion_01/receipt.json"
            terminal = work / "terminal_deployment_01.json"
            proposal.write_json(execution, dict(schema="goal36_offline_joint_execution_v1", run_id=work.name,
                                               state=str(work / "deployment.json")))
            proposal.write_json(receipt, dict(schema="goal36_verified_joint_Ax_ingestion_v1",
                                              original_snapshots_modified=False, held_human_outcomes_read=False,
                                              new_ax_requests=0, J_observed_only_after_registered_choice_gate=True,
                                              tasks={"3class": {}, "4class": {}},
                                              required_Ax_loader="tools.ingest_goal36_joint_ax.restore_exact_client"))
            reg = dict(joint_execution=proposal.bind(execution), ingestion_receipt=proposal.bind(receipt))
            proposal.write_json(terminal, dict(status="COMPLETE"))
            proposal.write_json(work / "joint_controller.json",
                                dict(schema="finite_goal36_reserved_joint_v1", status="joint_TRAIN_screen_review_ready",
                                     registration=reg["joint_execution"], all_submissions_verified=True,
                                     fresh_ax_directory=str(receipt.parent), terminal=proposal.bind(terminal)))
            old = receipt.read_bytes()
            receipt.write_bytes(old + b"\n")
            with self.assertRaisesRegex(ValueError, "receipt.json"):
                proposal.load_ingestion(reg)
            receipt.write_bytes(old)
            proposal.write_json(terminal, dict(status="REPLACED"))
            with self.assertRaisesRegex(ValueError, "terminal_deployment_01.json"):
                proposal.load_ingestion(reg)

    @unittest.skipUnless(find_spec("ax") and find_spec("botorch"), "Install the registered Ax runtime")
    def test_real_qlognei_keeps_partial_guards_and_unknown_noise(self):
        state = fixture(3, 5)
        client = client_for(3)
        pending = deepcopy(state)
        measurements = {}
        for row, reserved in zip(state["records"], pending["records"], strict=True):
            _, index = client.attach_trial(parameters=row["parameters"])
            self.assertEqual(index, row["trial_index"])
            measurements[row["evaluation_key"]] = dict(mode=row["status"], data=row["data"], endpoint={},
                                                       objective=None, reason="synthetic fixture")
            reserved.update(status="pending")
            del reserved["data"]
        pending["ax_snapshot"] = client.to_json_snapshot()
        strategy = deepcopy(proposal.generation_policy(pending["ax_snapshot"]))
        attach(pending, measurements, {})
        self.assertEqual(strategy, proposal.generation_policy(pending["ax_snapshot"]))
        with TemporaryDirectory() as tmp:
            rows, _ = proposal.acquire(pending, 2, Path(tmp))
            self.assertEqual({r["trial_index"] for r in rows}, {6, 7})
            for row in rows:
                self.assertEqual(row["status"], "pending")
                self.assertIsNone(row["J"])
                self.assertEqual(row["GP_training_rows"], {"J": 5, **dict.fromkeys(proposal.GUARDS, 6)})
                self.assertFalse(row["known_observation_variance"])
            self.assertNotIn("J", pending["records"][5]["data"])


if __name__ == "__main__":
    unittest.main()
