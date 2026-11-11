"""Lifecycle tests use fake stages; no actual optimizer, humans or remote work."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools import run_goal37_recurrence_feasibility_loop as module
from tools.protected_kinetic_api import bind


class ContinuationLifecycle(unittest.TestCase):
    def make_loop(self, root, per_task=3):
        loop = object.__new__(module.FeasibilityLoop)
        loop.path = root / "registration.json"
        loop.path.write_text('{}', encoding="utf-8")
        loop.output = root / "execution"
        loop.state_path = loop.output / "recurrence_loop.json"
        loop.reg = {"prior_costs": {"path": "immutable_previous_costs", "sha256": "a" * 64}}
        loop.state = None
        loop._lock = threading.RLock()
        loop.calls = []

        def save(status=None, **fields):
            if status:
                loop.state["status"] = status
            loop.state.update(fields)
            module.write_json(loop.state_path, loop.state)

        def stage(key, program, args, **kwargs):
            loop.calls.append((key, program, kwargs.get("interpreter", "api")))
            for output in kwargs.get("outputs", []):
                output = Path(output)
                output.parent.mkdir(parents=True, exist_ok=True)
                payload = {}
                if key == "ask-02":
                    payload = {"tasks": {task: {"candidates": [dict(trial_index=i + 4)
                        for i in range(per_task)]} for task in module.retained.TASKS}}
                module.write_json(output, payload)
            loop.state["steps"][key] = {"status": "complete"}
            save(stage=key)

        def score(wave, bank, task, point):
            folder = loop.output / "scores" / task / str(point["trial_index"])
            result, review = folder / "result.json", folder / "review.json"
            module.write_json(result, {"objective": .8})
            module.write_json(review, {"status": "verified"})
            return dict(task=task, trial_index=point["trial_index"], measurement=bind(result),
                        independent_review=bind(review))

        loop.save, loop.step, loop.score_one = save, stage, score
        loop.publish_portal = lambda **kwargs: None
        return loop

    def test_one_wave_then_idempotent_terminal_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loop = self.make_loop(root)
            with patch.object(module, "WORK", root):
                self.assertEqual(loop.run(), 0)
                self.assertEqual(loop.state["status"], "finite_block_complete")
                self.assertEqual(len(loop.state["waves"]), 1)
                self.assertEqual(loop.state["waves"][0]["wave"], 2)
                self.assertEqual(loop.state["new_native_objective_observations"], 6)
                self.assertFalse(loop.state["goal_complete"])
                self.assertEqual(sum(k == "ask-02" for k, _, _ in loop.calls), 1)
                self.assertEqual(sum(k == "native-02" for k, _, _ in loop.calls), 1)
                calls = list(loop.calls)
                self.assertEqual(loop.run(), 0)
                self.assertEqual(loop.calls, calls)

    def test_over_budget_request_stops_before_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loop = self.make_loop(root, per_task=4)
            with patch.object(module, "WORK", root):
                self.assertEqual(loop.run(), 2)
                self.assertEqual(loop.state["status"], "needs_cause_review")
                self.assertFalse(any(k.startswith("prepare") for k, _, _ in loop.calls))
                self.assertFalse(loop.state["goal_complete"])

    def test_no_requests_never_prepares_or_submits(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = self.make_loop(Path(tmp), per_task=0)
            self.assertEqual(loop.run(), 0)
            self.assertEqual(loop.state["status"], "finite_block_complete")
            self.assertFalse(any(k.startswith("native") for k, _, _ in loop.calls))
            self.assertEqual(loop.state["measurements"], [])


class NominalHandoff(unittest.TestCase):
    def fixture(self, root, mismatch=None):
        def write(name, value):
            p = root / name
            module.write_json(p, value)
            return p
        reg = bind(write("reg.json", {}))
        inventory = bind(write("inventory.json", {}))
        collector = bind(write("collector.json", {}))
        params = {"w_plus": 1.6}
        point = dict(trial_index=4, evaluation_key="paired-reservation")
        if mismatch == "reservation":
            point["evaluation_key"] = "different-reservation"
        entry = dict(task="3class", parameter_key="point", unit_point=[.5] * 3,
            parameters={"w_plus": 1.7} if mismatch == "circuit" else params,
            recurrence_point=point, job="job", background_crossings=0, readout_eligible=True,
            preferred_control=dict(unique_fraction=1., preferred_accuracy=.8,
                                   recall=[1., 1., .4], eligible=True))
        bank = write("bank.json", dict(status="verified", held_human_outcomes_read=False,
            registration=reg, candidates=[entry], jobs=[dict(job="job", inventory=inventory)],
            collector=collector))
        score = write("result.json", dict(task="3class", trial_index=4, registration=reg,
            native_bank=bind(bank), parameter_key="point", unit_point=[.5] * 3,
            parameters=params, evaluation_key="paired-reservation", native_controls_eligible=True,
            status="valid"))
        review = write("review.json", dict(status="verified", native_bank=bind(bank), measurement=bind(score)))
        return bank, dict(task="3class", trial_index=4, measurement=bind(score), independent_review=bind(review))

    def test_real_score_handoff_attaches_control_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank, item = self.fixture(Path(tmp))
            loop = object.__new__(module.FeasibilityLoop)
            with patch.object(module.retained.Loop, "score_one", return_value=item):
                row = loop.score_one(2, bank, "3class", {"trial_index": 4})
            observation = row["nominal_observation"]
            self.assertEqual(observation["nominal_margin"], -.05)
            self.assertEqual(observation["measurement"], item["measurement"])
            self.assertEqual(observation["new_simulations"], 0)

    def test_different_circuit_or_reservation_rejected(self):
        for mismatch in ("circuit", "reservation"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                bank, item = self.fixture(Path(tmp), mismatch)
                with self.assertRaisesRegex(ValueError, "circuits or reservations"):
                    module.nominal_observation(bank, item)


if __name__ == "__main__":
    unittest.main()
