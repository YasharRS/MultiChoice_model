from copy import deepcopy
import unittest
from unittest.mock import patch

from tools import kaggle_terminal_dashboard as terminal


def live_dashboard():
    clock = [100.0]
    profiles = {"first": dict(name="first", role="compute")}
    reads = []

    def read_profiles():
        reads.append(clock[0])
        return deepcopy(profiles)

    class Source:
        def __init__(self):
            self.assignments = []
            self.values = dict(inventory={}, quota={}, status={}, pending=0)

        def snapshot(self, assignments, jobs):
            self.assignments.append(dict(assignments))
            return deepcopy(self.values)

    return clock, profiles, reads, read_profiles, Source


class DashboardAutoUpdateTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.profiles, self.reads, read_profiles, source = live_dashboard()
        for patcher in (
            patch.object(terminal.time, "monotonic", lambda: self.clock[0]),
            patch.object(terminal, "registered_profiles", read_profiles),
            patch.object(terminal, "OfficialSources", source),
            patch.object(terminal, "entries", lambda root: (None, [])),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.dashboard = terminal.Dashboard()

    def test_running_dashboard_discovers_new_accounts_without_restart(self):
        dashboard = self.dashboard
        dashboard.update()
        self.profiles["second"] = dict(name="second", role="compute")
        self.clock[0] += terminal.PROFILE_REFRESH - 0.1
        dashboard.update()
        self.assertEqual(len(self.reads), 1)
        self.clock[0] += 0.1
        state = dashboard.update()
        self.assertEqual(dashboard.source.assignments[-1], {"first": "first", "second": "second"})
        self.assertEqual([row[0] for row in dashboard.account_rows(state)], ["first", "second"])
        self.assertEqual(len(self.reads), 2)

    def test_removed_accounts_do_not_reappear_from_inflight_reads(self):
        dashboard = self.dashboard
        ref = "first/active"
        dashboard.source.values["status"][ref] = dict(
            status="available", latest_status="RUNNING", account="first"
        )
        dashboard.source.values["inventory"]["first"] = dict(
            status="available", kernels=[dict(ref=ref)]
        )
        dashboard.update()
        self.assertIn(ref, dashboard.tracked)
        self.profiles.clear()
        self.profiles["second"] = dict(name="second", role="compute")
        self.clock[0] += terminal.PROFILE_REFRESH
        state = dashboard.update()
        self.assertEqual(dashboard.source.assignments[-1], {"second": "second"})
        self.assertFalse(dashboard.visible_refs())
        self.assertFalse(dashboard.tracked)
        self.assertFalse(state["status"])

    def test_unreadable_registry_preserves_accounts_and_recovers(self):
        dashboard = self.dashboard
        with patch.object(terminal, "registered_profiles", side_effect=ValueError("invalid registry")):
            self.clock[0] += terminal.PROFILE_REFRESH
            dashboard.update()
        self.assertEqual(dashboard.assignments, {"first": "first"})
        self.assertEqual(dashboard.profile_error, "ValueError")
        self.profiles["second"] = dict(name="second", role="compute")
        self.clock[0] += terminal.PROFILE_REFRESH
        dashboard.update()
        self.assertEqual(dashboard.assignments, {"first": "first", "second": "second"})
        self.assertFalse(dashboard.profile_error)


if __name__ == "__main__":
    unittest.main()
