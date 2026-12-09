"""Contracts for bounded, RGB-grounded high-level SO-101 tools."""

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.sim_so101 import SO101SimPlugin
from robovlm.tool_registry import PluginToolRegistry
from robovlm.agent_skills import derive_table_zone
from pathlib import Path
import os
from types import SimpleNamespace
import numpy as np
import pytest
from robovlm.aruco_sim import ArucoSO101SimPlugin, _rgb_blob_score


def test_high_level_tool_schemas_are_explicit_and_bounded():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
    registry = PluginToolRegistry(plugin)
    tools = {item["function"]["name"]: item["function"] for item in registry.list_tools()}

    expected = {"lower", "rotate", "place_left", "place_center", "place_right", "place_in_sector"}
    assert expected <= tools.keys()
    assert "push" not in tools, "contact-aware push is intentionally not advertised"
    lower = tools["lower"]
    assert lower["parameters"]["required"] == ["distance_m"]
    assert lower["parameters"]["properties"]["distance_m"]["minimum"] == 0.005
    assert lower["parameters"]["properties"]["distance_m"]["maximum"] == 0.02
    rotate = tools["rotate"]
    assert rotate["parameters"]["required"] == ["delta_deg"]
    assert rotate["parameters"]["properties"]["delta_deg"]["minimum"] == -15.0
    assert rotate["parameters"]["properties"]["delta_deg"]["maximum"] == 15.0
    for name in ("place_left", "place_center", "place_right"):
        assert tools[name]["parameters"] == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
        assert "RGB" in tools[name]["description"]
        assert "fiducial-board geometry" in tools[name]["description"]
        assert "Simulation-only" in tools[name]["description"]
    sector_tool = tools["place_in_sector"]
    assert sector_tool["parameters"]["required"] == []
    assert set(sector_tool["parameters"]["properties"]) == {"sector", "u", "v"}
    assert sector_tool["parameters"]["additionalProperties"] is False
    sector = sector_tool["parameters"]["properties"]["sector"]
    assert sector["type"] == "string"
    assert {"left", "center", "right", "left_front", "right_back"} <= set(sector["enum"])
    for axis in ("u", "v"):
        spec = sector_tool["parameters"]["properties"][axis]
        assert spec["minimum"] == 0.0 and spec["maximum"] == 1.0
    assert "Simulation-only" in sector_tool["description"]
    assert "rejected, not clamped" in sector_tool["description"]



def test_named_zones_derive_from_fiducial_dimensions_and_base_transform():
    config = SimpleNamespace(
        grid_size=(8, 6), marker_size_m=0.035, marker_gap_m=0.01,
        print_margin_m=0.005, board_size_m=(0.36, 0.27),
    )
    identity = ((1, 0, 0, 0.10), (0, 1, 0, -0.12), (0, 0, 1, 0.0002), (0, 0, 0, 1))
    left = derive_table_zone("left", identity, config)
    center = derive_table_zone("center", identity, config)
    right = derive_table_zone("right", identity, config)

    assert left.board_xy_m[0] < center.board_xy_m[0] < right.board_xy_m[0]
    assert left.base_xy_m[0] == pytest.approx(0.10 + left.board_xy_m[0])
    assert left.base_xy_m[1] == pytest.approx(-0.12 + left.board_xy_m[1])
    assert right.base_xy_m[0] == pytest.approx(0.10 + right.board_xy_m[0])

    rotated = ((0, -1, 0, 0.20), (1, 0, 0, -0.10), (0, 0, 1, 0.0002), (0, 0, 0, 1))
    rotated_left = derive_table_zone("left", rotated, config)
    assert rotated_left.base_xy_m != pytest.approx(left.base_xy_m)
    assert rotated_left.base_xy_m == pytest.approx((0.20 - left.board_xy_m[1], -0.10 + left.board_xy_m[0]))


def test_named_zone_rejects_nonlevel_or_unknown_geometry():
    config = SimpleNamespace(
        grid_size=(8, 6), marker_size_m=0.035, marker_gap_m=0.01,
        print_margin_m=0.005, board_size_m=(0.36, 0.27),
    )
    tilted = ((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))
    with pytest.raises(ValueError, match="board_not_level"):
        derive_table_zone("center", tilted, config)
    with pytest.raises(ValueError, match="unknown_zone"):
        derive_table_zone("diagonal", ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), config)


def test_sim_observation_timestamps_each_frame_after_camera_capture(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("time.time", lambda: clock[0])

    class FakeSim:
        _seq = 0
        _episode = 1
        _seed_used = 7
        _sim_time = 0.0
        _calibrated = False
        _estimates = {}
        _last_objects = {}

        def render(self, role):
            clock[0] += 0.7
            return np.zeros((8, 8, 3), dtype=np.uint8)

        def camera_intrinsics(self, role):
            return {"width": 8, "height": 8, "fx": 1.0, "fy": 1.0, "cx": 4.0, "cy": 4.0, "distortion": []}

        def localize_board(self, image):
            return SimpleNamespace(ok=False, pose=None, timestamp=clock[0], detected_ids=(),
                                   reprojection_error_px=None, confidence=0.0, reason="no_markers")

        def _refresh_holding(self):
            pass

        def _from_ctrl(self):
            return np.zeros(6)

        def _tool_point(self):
            return np.array([0.2, 0.0, 0.1])

        def _joint_aperture_m(self):
            return 0.02

    observation = ArucoSO101SimPlugin.observe(FakeSim())
    scene = observation.frames["scene"]
    wrist = observation.frames["wrist"]
    assert wrist.timestamp > scene.timestamp
    assert scene.age(now=clock[0]) <= 1.0
    assert observation.timestamp == wrist.timestamp


def test_rgb_blob_score_rejects_elongated_red_false_match_on_yellow_cube():
    true_red_blob = _rgb_blob_score(1.5177, 1.122)
    red_threshold_on_yellow_cube = _rgb_blob_score(0.7100, 2.0)
    assert true_red_blob < red_threshold_on_yellow_cube


def test_motion_skills_fail_closed_for_non_simulation_plugin():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
    plugin._stopped = False
    plugin._calibrated = True
    for action, arguments in (("lower", {"distance_m": 0.01}),
                              ("rotate", {"delta_deg": 5.0}),
                              ("place_left", {}),
                              ("place_in_sector", {"sector": "left"})):
        result = plugin.execute(action, arguments)
        assert result.status == "failed"
        assert result.reason == "SIMULATION_ONLY"


def test_zone_geometry_can_derive_near_edge_rows_without_world_coordinate_constants():
    config = SimpleNamespace(
        grid_size=(8, 6), marker_size_m=0.035, marker_gap_m=0.01,
        print_margin_m=0.005, board_size_m=(0.36, 0.27),
    )
    transform = ((0, 1, 0, 0.09), (1, 0, 0, -0.175), (0, 0, -1, 0.0002), (0, 0, 0, 1))
    left = derive_table_zone("left", transform, config, row_fraction=0.10)
    center = derive_table_zone("center", transform, config, row_fraction=0.10)
    right = derive_table_zone("right", transform, config, row_fraction=0.10)
    assert [left.base_xy_m[0], center.base_xy_m[0], right.base_xy_m[0]] == pytest.approx([0.121, 0.121, 0.121])
    assert left.base_xy_m[1] < center.base_xy_m[1] < right.base_xy_m[1]


ASSET_ROOT = Path(os.environ.get("ROBOVLM_SO101_ROOT", "/opt/lerobot/so101-tabletop-mujoco"))
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("zone_action", ["place_left", "place_center"])
@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
def test_table_zone_place_uses_rgb_verification_after_release_contact_warning(monkeypatch, zone_action):
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=0,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(720, 1280))
    try:
        def forbid_oracle(*args, **kwargs):
            raise AssertionError("high-level placement must not use ground-truth object poses")
        monkeypatch.setattr(plugin.sim, "oracle_object_pose", forbid_oracle)
        monkeypatch.setattr(plugin.sim, "oracle_cubes_in_box", forbid_oracle)
        assert plugin.execute("calibrate", {}).status == "success"
        assert plugin.execute("pick", {"object_id": "red"}).status == "success"
        result = plugin.execute(zone_action, {})
        assert result.status == "success", result
        assert result.data["placement_verified"] is True
        assert result.data["release_status"] in {"release_command_confirmed",
                                                     "release_command_contact_warning",
                                                     "contact_lost_before_open_command",
                                                     "contact_lost_during_lower"}
        assert len(result.data["observation_ids"]) == 2
    finally:
        plugin.close()


@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
def test_lower_and_rotate_verify_small_motion_in_mujoco(monkeypatch):
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=0,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(480, 640))
    try:
        def forbid_oracle(*args, **kwargs):
            raise AssertionError("motion skills must not query object ground truth")
        monkeypatch.setattr(plugin.sim, "oracle_object_pose", forbid_oracle)
        monkeypatch.setattr(plugin.sim, "oracle_cubes_in_box", forbid_oracle)
        assert plugin.execute("calibrate", {}).status == "success"
        lowered = plugin.execute("lower", {"distance_m": 0.01})
        assert lowered.status == "success", lowered
        assert lowered.data["measured_delta_m"][2] == pytest.approx(-0.01, abs=0.008)
        rotated = plugin.execute("rotate", {"delta_deg": 5.0})
        assert rotated.status == "success", rotated
        assert rotated.data["measured_delta_deg"] == pytest.approx(5.0, abs=3.0)
        assert rotated.data["object_rotation_verified"] is None
    finally:
        plugin.close()
