import unittest
from types import SimpleNamespace

import time

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.aruco_stack import (
    STACK_RELEASE_CLEARANCE_M,
    SUPPORT_TOP_Z_M,
    StackGeometryError,
    support_top_center,
    verify_stack_rgb,
)
from robovlm.contracts import Observation, SkillResult
from robovlm.sim_so101 import CUBE_COLORS, CUBE_SIZE_M, SO101SimPlugin
from robovlm.stack_scenarios import (
    build_stack_schedule,
    classify_stack_attempt,
    evaluate_stack_geometry,
    evaluate_stack_ground_truth,
    summarize_stack_results,
)
from robovlm.tool_registry import PluginToolRegistry
from tools.benchmark_stack_scenarios import warm_up_renderer


class StackScenarioPlanTests(unittest.TestCase):
    def test_schedule_preserves_seeds_and_named_cube_relationship(self):
        schedule = build_stack_schedule([3, 7, 11], upper_color="red", support_color="blue")
        self.assertEqual([case.seed for case in schedule], [3, 7, 11])
        self.assertTrue(all(case.upper_color == "red" for case in schedule))
        self.assertTrue(all(case.support_color == "blue" for case in schedule))
        self.assertTrue(all(case.target_id == "blue" for case in schedule))
        self.assertEqual(len({case.case_id for case in schedule}), 3)

    def test_schedule_rejects_duplicate_seeds_and_same_cube(self):
        with self.assertRaises(ValueError):
            build_stack_schedule([2, 2], upper_color="red", support_color="blue")
        with self.assertRaises(ValueError):
            build_stack_schedule([2], upper_color="blue", support_color="blue")

    def test_geometry_and_loaded_support_contact_define_stack_success(self):
        result = evaluate_stack_geometry(
            upper_center_m=[0.200, -0.050, CUBE_SIZE_M * 1.5],
            support_center_m=[0.200, -0.050, CUBE_SIZE_M * 0.5],
            support_contact_force_n=0.25,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["reason"], "stacked")
        self.assertAlmostEqual(result["xy_error_m"], 0.0)
        self.assertAlmostEqual(result["surface_gap_m"], 0.0)

    def test_geometry_rejects_side_by_side_and_separated_cubes(self):
        side_by_side = evaluate_stack_geometry(
            upper_center_m=[0.245, -0.050, CUBE_SIZE_M * 0.5],
            support_center_m=[0.200, -0.050, CUBE_SIZE_M * 0.5],
            support_contact_force_n=1.0,
        )
        separated = evaluate_stack_geometry(
            upper_center_m=[0.200, -0.050, CUBE_SIZE_M * 1.5],
            support_center_m=[0.200, -0.050, CUBE_SIZE_M * 0.5],
            support_contact_force_n=0.0,
        )
        self.assertFalse(side_by_side["success"])
        self.assertEqual(side_by_side["reason"], "xy_misaligned")
        self.assertFalse(separated["success"])
        self.assertEqual(separated["reason"], "no_support_contact")

    def test_live_registry_admits_cube_stack_target_and_dispatches(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
        dispatched = []

        def recording_execute(name, args=None):
            dispatched.append((name, args))
            return SkillResult("success", data={"stub": True})

        plugin.execute = recording_execute
        tools = PluginToolRegistry(plugin)
        schema = tools.get_tool_schema("place")
        self.assertEqual(schema["properties"]["target_id"]["enum"], ["box", *CUBE_COLORS])
        result = tools.invoke_tool("place", {"target_id": "blue"})
        self.assertNotIn("error", result)
        self.assertTrue(result["success"])
        self.assertEqual(dispatched, [("place", {"target_id": "blue"})])

    def test_live_registry_still_rejects_unknown_destination(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
        dispatched = []
        plugin.execute = lambda name, args=None: dispatched.append((name, args))
        tools = PluginToolRegistry(plugin)
        result = tools.invoke_tool("place", {"target_id": "box2"})
        self.assertEqual(result["error"]["code"], "INVALID_ARGUMENT")
        self.assertEqual(dispatched, [])

    def test_place_on_held_cube_is_rejected_before_motion(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = SimpleNamespace(_holding="red")
        plugin._calibrated = True
        plugin._last_placed_object = None
        plugin._last_placement_verification = None
        result = plugin._place({"target_id": "red"})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.data["failure_reason"], "destination_is_held_cube")

    def test_place_on_cube_requires_calibration(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = SimpleNamespace(_holding="red")
        plugin._calibrated = False
        plugin._last_placed_object = None
        plugin._last_placement_verification = None
        result = plugin._place({"target_id": "blue"})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.data["failure_reason"], "calibrate_first")

    def test_stack_attempt_is_blocked_by_registry_argument_rejection(self):
        status, reason = classify_stack_attempt(
            {"success": False, "error": {"code": "INVALID_ARGUMENT"}},
            {"success": False, "reason": "not_stacked"},
        )
        self.assertEqual((status, reason), ("blocked", "unsupported_stack_destination_rejected_by_registry"))

    def test_setup_failure_is_failed_not_blocked(self):
        # The runner classifies a setup failure (no place call) as failed.
        self.assertEqual(classify_stack_attempt({"success": True}, {"success": True})[0], "success")
        self.assertEqual(
            classify_stack_attempt(
                {"success": False, "reason": "placement_verification_unavailable",
                 "output": {"reason": "stack_cubes_not_both_visible"}},
                {"success": False, "reason": "xy_misaligned"},
            ),
            ("failed", "placement_verification_unavailable:stack_cubes_not_both_visible"),
        )

    def test_place_success_requires_independent_stack_evaluation(self):
        status, reason = classify_stack_attempt(
            {"success": True}, {"success": False, "reason": "xy_misaligned"}
        )
        self.assertEqual((status, reason), ("failed", "stack_criteria_failed:xy_misaligned"))
        self.assertEqual(
            classify_stack_attempt({"success": True}, {"success": True, "reason": "stacked"}),
            ("success", "stacked"),
        )

    def test_attempt_summary_reconciles_outcome_categories(self):
        summary = summarize_stack_results([
            {"status": "blocked", "place_target_attempted": True},
            {"status": "failed", "place_target_attempted": True},
            {"status": "success", "place_target_attempted": False},
        ])
        self.assertEqual(summary, {
            "attempted": 3,
            "success": 1,
            "failed": 1,
            "blocked": 1,
            "place_target_attempted": 2,
        })


    def test_renderer_warmup_takes_one_observation_before_scenarios(self):
        class FakePlugin:
            def __init__(self):
                self.calls = 0

            def observe(self):
                self.calls += 1
                return type("Observation", (), {"observation_id": f"warm-{self.calls}"})()

        plugin = FakePlugin()
        self.assertEqual(warm_up_renderer(plugin), "warm-1")
        self.assertEqual(plugin.calls, 1)



def _observation(objects, *, observation_id="obs-1", ages=None, aperture_mm=52.0):
    return Observation(
        observation_id=observation_id,
        frames={},
        objects=objects,
        timestamp=time.time(),
        robot_state={"estimate_age_s": ages or {}, "jaw": {"aperture_mm": aperture_mm}},
    )


def _cube(colour, xy, *, confidence=0.5, z=CUBE_SIZE_M / 2.0, source="aruco_rgb"):
    return {"id": colour, "kind": "cube", "color": colour, "world_xy_m": list(xy),
            "z_m": z, "confidence": confidence, "source": source}


class StackGeometryTests(unittest.TestCase):
    def test_support_top_uses_known_cube_edge_above_tabletop_estimate(self):
        observation = _observation([_cube("blue", (0.1773, 0.0405))])
        placement = support_top_center(observation, "blue", upper_id="red")
        self.assertAlmostEqual(placement.support_top_z_m, SUPPORT_TOP_Z_M)
        self.assertAlmostEqual(placement.release_z_m, SUPPORT_TOP_Z_M + STACK_RELEASE_CLEARANCE_M)
        self.assertEqual(placement.release_xy_m, (0.1773, 0.0405))
        self.assertEqual(placement.observation_id, "obs-1")

    def test_support_must_be_rgb_localized_and_on_tabletop(self):
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(_observation([_cube("blue", (0.1, 0.0), source="oracle")]), "blue")
        self.assertEqual(raised.exception.reason, "support_not_rgb_localized")
        lifted = _observation([_cube("blue", (0.1, 0.0), z=CUBE_SIZE_M * 1.5)])
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(lifted, "blue")
        self.assertEqual(raised.exception.reason, "support_not_on_tabletop")
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(_observation([]), "blue")
        self.assertEqual(raised.exception.reason, "support_not_perceived")

    def test_support_rejects_low_confidence_stale_and_held_cube(self):
        low = _observation([_cube("blue", (0.1, 0.0), confidence=0.05)])
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(low, "blue")
        self.assertEqual(raised.exception.reason, "support_pose_uncertain")
        stale = _observation([_cube("blue", (0.1, 0.0))], ages={"blue": 2.5})
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(stale, "blue")
        self.assertEqual(raised.exception.reason, "support_estimate_stale")
        with self.assertRaises(StackGeometryError) as raised:
            support_top_center(_observation([_cube("red", (0.1, 0.0))]), "red", upper_id="red")
        self.assertEqual(raised.exception.reason, "support_is_held_cube")

    def test_verify_stack_rgb_requires_aligned_cubes_and_clear_jaws(self):
        observation = _observation([_cube("blue", (0.1773, 0.0405)), _cube("red", (0.1800, 0.0390))])
        placement = support_top_center(observation, "blue", upper_id="red")
        verified, report = verify_stack_rgb([observation], upper_id="red", support_id="blue",
                                            placement=placement)
        self.assertTrue(verified, report)
        misaligned = _observation([_cube("blue", (0.1773, 0.0405)), _cube("red", (0.2300, 0.0405))])
        verified, report = verify_stack_rgb([misaligned], upper_id="red", support_id="blue",
                                            placement=placement)
        self.assertFalse(verified)
        self.assertEqual(report["reason"], "upper_not_over_support")
        jaws_on = _observation([_cube("blue", (0.1773, 0.0405)), _cube("red", (0.1800, 0.0390))],
                               aperture_mm=31.0)
        verified, report = verify_stack_rgb([jaws_on], upper_id="red", support_id="blue",
                                            placement=placement)
        self.assertFalse(verified)
        self.assertEqual(report["reason"], "jaws_still_on_cube")
        missing = _observation([_cube("blue", (0.1773, 0.0405))])
        verified, report = verify_stack_rgb([missing], upper_id="red", support_id="blue",
                                            placement=placement)
        self.assertIsNone(verified)
        self.assertEqual(report["reason"], "stack_cubes_not_both_visible")


if __name__ == "__main__":
    unittest.main()
