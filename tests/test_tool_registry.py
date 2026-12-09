"""Tests for the provider-neutral agent tool adapter."""
import json
import unittest

from robovlm.contracts import ArgSpec, Capability, SkillResult
from robovlm.tool_registry import PluginToolRegistry
from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.sim_so101 import SO101SimPlugin


class FakePlugin:
    def __init__(self):
        self.calls = []

    def capabilities(self):
        return [
            Capability("observe", [], description="Get a fresh observation."),
            Capability("move", ["dx"], optional_args=["enabled"], arg_specs={
                "dx": ArgSpec("dx", "number", minimum=-0.05, maximum=0.05, unit="m"),
                "enabled": ArgSpec("enabled", "boolean"),
            }, description="Bounded movement."),
        ]

    def execute(self, action, args=None):
        self.calls.append((action, dict(args or {})))
        return SkillResult("success", data={"action": action, "args": dict(args or {})})


class PluginToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.plugin = FakePlugin()
        self.tools = PluginToolRegistry(self.plugin)

    def test_lists_openai_style_tool_schemas(self):
        definitions = self.tools.list_tools()
        self.assertEqual([x["function"]["name"] for x in definitions], ["observe", "move"])
        schema = self.tools.get_tool_schema("move")
        self.assertEqual(schema["required"], ["dx"])
        self.assertEqual(schema["properties"]["dx"]["minimum"], -0.05)
        self.assertFalse(schema["additionalProperties"])

    def test_valid_call_returns_json_and_executes_once(self):
        result = self.tools.invoke_tool("move", {"dx": 0.02, "enabled": True})
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["success"])
        self.assertEqual(self.plugin.calls, [("move", {"dx": 0.02, "enabled": True})])

    def test_rejects_bad_arguments_without_execution(self):
        for name, args in [("move", {}), ("move", {"dx": 0.06}),
                           ("move", {"dx": 0.0, "typo": 1}),
                           ("move", {"dx": True}), ("missing", {})]:
            with self.subTest(name=name, args=args):
                result = self.tools.invoke_tool(name, args)
                self.assertFalse(result["success"])
        self.assertEqual(self.plugin.calls, [])

    def test_real_plugin_capabilities_are_exportable(self):
        base = SO101SimPlugin.__new__(SO101SimPlugin)
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = base
        tools = PluginToolRegistry(plugin)
        names = [entry["function"]["name"] for entry in tools.list_tools()]
        self.assertEqual(names, ["calibrate", "observe", "move_small", "move_to", "set_gripper",
                                 "grip", "release", "home", "locate", "pick", "place", "verify_placement",
                                 "lower", "rotate", "place_left", "place_center", "place_right",
                                 "place_in_sector", "place_adjacent_to", "stack_cube"])
        self.assertEqual(tools.get_tool_schema("pick")["properties"]["object_id"]["enum"],
                         ["red", "green", "blue", "yellow"])

    def test_verify_placement_rechecks_the_most_recent_placed_object(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin._stopped = False
        plugin._last_placed_object = "red"
        plugin.sim = type("Sim", (), {})()
        plugin.observe = lambda: object()
        plugin._board_status = lambda observation: (True, "", {})
        plugin._locate_object = lambda observation, object_id: {"id": "box"}
        plugin._verify_placement_rgb = lambda object_id, box: (True, {"reason": "stable_inside_safe_region"})
        result = plugin.execute("verify_placement", {})
        self.assertEqual(result.status, "success")
        self.assertTrue(result.data["placement_verified"])
        self.assertEqual(result.data["object_id"], "red")

    def test_verify_placement_requires_a_recent_place_action(self):
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin._stopped = False
        plugin._last_placed_object = None
        result = plugin.execute("verify_placement", {})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.data["failure_reason"], "no_recent_placement_to_verify")

    def test_aruco_calibration_description_matches_implementation(self):
        base = SO101SimPlugin.__new__(SO101SimPlugin)
        plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
        plugin.sim = base
        tools = PluginToolRegistry(plugin)
        definitions = {item["function"]["name"]: item["function"]["description"]
                       for item in tools.list_tools()}
        self.assertIn("front RGB ArUco PnP", definitions["calibrate"])
        self.assertIn("known base-board transform", definitions["calibrate"])
        self.assertNotIn("both cameras", definitions["calibrate"])

    def test_unknown_schema_fails(self):
        with self.assertRaises(KeyError):
            self.tools.get_tool_schema("no_such_tool")


if __name__ == "__main__":
    unittest.main()
