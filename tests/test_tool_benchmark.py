"""Regression tests for benchmark target arguments and prerequisites."""
import unittest

from tools.benchmark_agent_tools import prepare_release, target_arguments


class BenchmarkPlanTests(unittest.TestCase):
    def test_pick_target_supplies_required_object_id(self):
        self.assertEqual(target_arguments("pick", 0), {"object_id": "red"})

    def test_release_setup_grips_then_lifts_before_target_call(self):
        calls = []
        setup = []

        def step(name, args=None):
            calls.append((name, args or {}))
            return {"success": True, "tool": name, "status": "success"}

        blocked = prepare_release(step, setup)

        self.assertEqual(blocked, "")
        self.assertEqual(calls, [
            ("grip", {"object_id": "red"}),
            ("move_small", {"dx": 0.0, "dy": 0.0, "dz": 0.03}),
        ])
        self.assertEqual(len(setup), 2)

    def test_release_setup_does_not_lift_after_failed_grip(self):
        calls = []
        setup = []

        def step(name, args=None):
            calls.append(name)
            return {"success": False, "tool": name, "status": "failed"}

        blocked = prepare_release(step, setup)

        self.assertEqual(blocked, "setup_grip_failed")
        self.assertEqual(calls, ["grip"])


if __name__ == "__main__":
    unittest.main()
