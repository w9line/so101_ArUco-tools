"""Schema and geometry tests for selectable table sectors (simulation only).

These tests exercise the pure geometry resolver and the tool schema.  They do
not start MuJoCo and do not read any simulator ground truth.
"""

from pathlib import Path
import os
from types import SimpleNamespace

import pytest

from robovlm.agent_skills import (
    SECTOR_NAMES,
    derive_grid_zone,
    derive_table_zone,
    sector_names,
    sector_uv,
)
from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.sim_so101 import SO101SimPlugin
from robovlm.tool_registry import PluginToolRegistry


CONFIG = SimpleNamespace(
    grid_size=(8, 6), marker_size_m=0.035, marker_gap_m=0.01,
    print_margin_m=0.005, board_size_m=(0.36, 0.27),
)
IDENTITY = ((1, 0, 0, 0.10), (0, 1, 0, -0.12), (0, 0, 1, 0.0002), (0, 0, 0, 1))
# Same orientation as the shipped SO-101 scene: board +X -> base +Y.
SCENE_LIKE = ((0, 1, 0, 0.09), (1, 0, 0, -0.175), (0, 0, -1, 0.0002), (0, 0, 0, 1))
GRID_WIDTH = 8 * 0.035 + 7 * 0.01
GRID_HEIGHT = 6 * 0.035 + 5 * 0.01


def _tools():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
    return {item["function"]["name"]: item["function"] for item in PluginToolRegistry(plugin).list_tools()}


def test_sector_selector_schema_is_bounded_and_enumerated():
    tool = _tools()["place_in_sector"]
    params = tool["parameters"]
    assert params["required"] == []
    assert params["additionalProperties"] is False
    sector = params["properties"]["sector"]
    assert sector["type"] == "string"
    assert sector["enum"] == list(sector_names())
    assert {"left", "center", "right"} <= set(sector["enum"])
    assert {"left_front", "center_front", "right_front", "left_middle", "right_middle",
            "left_back", "center_back", "right_back"} <= set(sector["enum"])
    for axis in ("u", "v"):
        assert params["properties"][axis] == {
            "type": "number", "description": params["properties"][axis]["description"],
            "minimum": 0.0, "maximum": 1.0,
        }


def test_registry_rejects_out_of_table_coordinates_before_dispatch():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin.sim = SO101SimPlugin.__new__(SO101SimPlugin)
    calls = []
    plugin.execute = lambda name, args=None: calls.append((name, args))
    registry = PluginToolRegistry(plugin)
    for bad in ({"sector": "left", "u": 1.2, "v": 0.5},
                {"sector": "left", "u": 0.5, "v": -0.01},
                {"sector": "left", "u": "0.5", "v": 0.5},
                {"sector": "diagonal"},
                {"sector": "left", "u": 0.5, "v": 0.5, "clamp": True}):
        result = registry.invoke_tool("place_in_sector", bad)
        assert result["success"] is False
        assert result["error"]["code"] == "INVALID_ARGUMENT"
    assert calls == [], "invalid sector arguments must never reach the plugin"
    # A lone u passes the numeric schema; the plugin then rejects the pair
    # before any motion (covered by the geometry tests).
    registry.invoke_tool("place_in_sector", {"sector": "left", "u": 0.5})
    assert calls == [("place_in_sector", {"sector": "left", "u": 0.5})]


def test_legacy_names_keep_their_historical_coordinates():
    for name, fraction in (("left", 1 / 6), ("center", 0.5), ("right", 5 / 6)):
        zone = derive_table_zone(name, IDENTITY, CONFIG, row_fraction=0.90)
        assert zone.board_xy_m == pytest.approx((0.005 + fraction * GRID_WIDTH, 0.005 + 0.90 * GRID_HEIGHT))
        assert zone.base_xy_m == pytest.approx((0.10 + zone.board_xy_m[0], -0.12 + zone.board_xy_m[1]))
        assert zone.grid_uv == pytest.approx((fraction, 0.90))


def test_named_sectors_cover_a_3x3_grid_inside_the_printed_area():
    assert len(SECTOR_NAMES) == 12
    assert set(SECTOR_NAMES) == set(sector_names())
    points = {}
    for name in sector_names():
        zone = derive_table_zone(name, IDENTITY, CONFIG)
        u, v = sector_uv(name)
        assert 0.0 < u < 1.0 and 0.0 < v < 1.0
        assert zone.board_xy_m == pytest.approx((0.005 + u * GRID_WIDTH, 0.005 + v * GRID_HEIGHT))
        assert zone.grid_uv == pytest.approx((u, v))
        points[name] = zone.board_xy_m
    # Row order near -> far, column order left -> right.
    for row in ("front", "middle", "back"):
        left, center, right = (points[f"{column}_{row}"] for column in ("left", "center", "right"))
        assert left[0] < center[0] < right[0]
        assert left[1] == pytest.approx(center[1]) == pytest.approx(right[1])
    assert points["center_front"][1] < points["center_middle"][1] < points["center_back"][1]
    # The legacy aliases sit on the same far row (0.90) as the *_back cells.
    for column in ("left", "center", "right"):
        assert points[column][0] == pytest.approx(points[f"{column}_back"][0])
        assert points[column][1] > points[f"{column}_back"][1]


def test_named_sectors_follow_the_calibrated_board_rotation():
    left = derive_table_zone("left", SCENE_LIKE, CONFIG)
    right = derive_table_zone("right", SCENE_LIKE, CONFIG)
    near = derive_table_zone("center_front", SCENE_LIKE, CONFIG)
    far = derive_table_zone("center_back", SCENE_LIKE, CONFIG)
    # Board +X maps to base +Y, board +Y maps to base +X in this scene.
    assert left.base_xy_m[1] < right.base_xy_m[1]
    assert left.base_xy_m[0] == pytest.approx(right.base_xy_m[0])
    assert near.base_xy_m[0] < far.base_xy_m[0]
    assert near.base_xy_m[1] == pytest.approx(far.base_xy_m[1])


def test_grid_coordinates_are_unsnapped_and_reproduce_named_columns():
    for u in (0.0, 0.25, 0.5, 0.73, 1.0):
        for v in (0.0, 0.4, 0.9, 1.0):
            zone = derive_grid_zone(u, v, IDENTITY, CONFIG)
            assert zone.board_xy_m == pytest.approx((0.005 + u * GRID_WIDTH, 0.005 + v * GRID_HEIGHT))
            assert zone.grid_uv == (u, v)
            assert zone.zone_id == f"grid({u:.3f},{v:.3f})"
    for name, u in (("left", 1 / 6), ("center", 0.5), ("right", 5 / 6)):
        named = derive_table_zone(name, IDENTITY, CONFIG)
        grid = derive_grid_zone(u, 0.90, IDENTITY, CONFIG)
        assert named.grid_uv == pytest.approx((u, 0.90))
        assert grid.base_xy_m == pytest.approx(named.base_xy_m)


@pytest.mark.parametrize("u,v", [(-0.001, 0.5), (1.001, 0.5), (0.5, -1.0), (0.5, 2.0),
                                 (float("nan"), 0.5), (0.5, float("inf")), (True, 0.5), ("0.5", 0.5)])
def test_grid_coordinates_outside_the_table_are_rejected_not_clamped(u, v):
    with pytest.raises(ValueError, match="grid_"):
        derive_grid_zone(u, v, IDENTITY, CONFIG)


def test_workspace_window_rejects_instead_of_clamping():
    # The identity board sits at base x in [0.10, 0.10 + 0.36]; a window that
    # excludes the right column must reject it, not move the point inward.
    window = {"x": (0.0, 0.10 + 0.005 + 0.5 * GRID_WIDTH), "y": (-1.0, 1.0)}
    derive_table_zone("center", IDENTITY, CONFIG, workspace=window)
    with pytest.raises(ValueError, match="sector_outside_workspace_x"):
        derive_table_zone("right", IDENTITY, CONFIG, workspace=window)
    with pytest.raises(ValueError, match="sector_outside_workspace_y"):
        derive_table_zone("center", IDENTITY, CONFIG, workspace={"x": (-1.0, 1.0), "y": (0.0, 0.0)})
    with pytest.raises(ValueError, match="invalid_workspace_window"):
        derive_table_zone("center", IDENTITY, CONFIG, workspace={"x": (1.0, 0.0), "y": (-1.0, 1.0)})


def test_unknown_names_and_invalid_rows_are_rejected():
    with pytest.raises(ValueError, match="unknown_zone"):
        derive_table_zone("diagonal", IDENTITY, CONFIG)
    with pytest.raises(ValueError, match="unknown_zone"):
        derive_table_zone("", IDENTITY, CONFIG)
    with pytest.raises(ValueError, match="invalid_zone_row_fraction"):
        derive_table_zone("left", IDENTITY, CONFIG, row_fraction=1.0)
    with pytest.raises(ValueError, match="invalid_zone_row_fraction"):
        derive_table_zone("left", IDENTITY, CONFIG, row_fraction=True)
    with pytest.raises(ValueError, match="row_fraction_only_applies_to_legacy_columns"):
        derive_table_zone("left_front", IDENTITY, CONFIG, row_fraction=0.5)


def test_plugin_selected_table_zone_rejects_bad_requests_without_motion():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin.sim = SimpleNamespace(T_base_board=lambda: IDENTITY, board_config=CONFIG)
    zone = plugin._selected_table_zone({"sector": "left_front"})
    assert zone.zone_id == "left_front"
    assert zone.grid_uv == pytest.approx((1 / 6, 1 / 6))
    override = plugin._selected_table_zone({"u": 0.75, "v": 0.25})
    assert override.zone_id == "grid(0.750,0.250)"
    assert override.base_xy_m == pytest.approx((0.10 + 0.005 + 0.75 * GRID_WIDTH, -0.12 + 0.005 + 0.25 * GRID_HEIGHT))
    for bad, reason in (({"sector": "left", "u": 0.5}, "grid_coordinates_require_both_u_and_v"),
                        ({"sector": "left", "v": 0.5}, "grid_coordinates_require_both_u_and_v"),
                        ({"sector": "left", "u": 1.5, "v": 0.5}, "grid_u_out_of_range"),
                        ({"sector": "left", "u": 0.5, "v": -0.5}, "grid_v_out_of_range"),
                        ({"sector": "nope"}, "unknown_zone:nope"),
                        ({}, "sector_or_grid_coordinates_required"),
                        ({"sector": "left", "unexpected": True}, "unexpected_sector_arguments:['unexpected']")):
        with pytest.raises(ValueError) as caught:
            plugin._selected_table_zone(bad)
        assert str(caught.value) == reason


ASSET_ROOT = Path(os.environ.get("ROBOVLM_SO101_ROOT", "/opt/lerobot/so101-tabletop-mujoco"))
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
def test_occupied_sector_is_rejected_before_motion():
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=0,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(480, 640))
    try:
        def forbid_oracle(*args, **kwargs):
            raise AssertionError("sector placement must not use ground-truth object poses")
        plugin.sim.oracle_object_pose = forbid_oracle
        plugin.sim.oracle_cubes_in_box = forbid_oracle
        assert plugin.execute("calibrate", {}).status == "success"
        assert plugin.execute("pick", {"object_id": "red"}).status == "success"
        before = plugin.sim._grasp_point().copy()
        result = plugin.execute("place_in_sector", {"sector": "center_middle"})
        assert result.status == "failed"
        assert result.reason == "ZONE_OCCUPIED"
        assert result.data["object_id"] == "green"
        assert plugin.sim._holding == "red"
        assert plugin.sim._grasp_point() == pytest.approx(before)
    finally:
        plugin.close()


@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
@pytest.mark.parametrize("request_args", [
    {"sector": "left_front"},
    {"sector": "left_back"},
    {"sector": "right"},
    {"u": 0.42, "v": 0.35},
])
def test_place_in_sector_places_and_verifies_from_rgb(monkeypatch, request_args):
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=0,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(720, 1280))
    try:
        def forbid_oracle(*args, **kwargs):
            raise AssertionError("sector placement must not use ground-truth object poses")
        monkeypatch.setattr(plugin.sim, "oracle_object_pose", forbid_oracle)
        monkeypatch.setattr(plugin.sim, "oracle_cubes_in_box", forbid_oracle)
        assert plugin.execute("calibrate", {}).status == "success"
        assert plugin.execute("pick", {"object_id": "red"}).status == "success"
        result = plugin.execute("place_in_sector", request_args)
        assert result.status == "success", result
        assert result.data["placement_verified"] is True
        assert result.data.get("sector") == request_args.get("sector")
        if "sector" not in request_args:
            assert result.data["zone_id"] == "grid(0.420,0.350)"
        assert result.data["zone_grid_uv"] is not None
        assert len(result.data["observation_ids"]) == 2
        assert "no scene truth" in result.data["verification_source"]
    finally:
        plugin.close()


@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
def test_place_in_sector_accepts_rgb_localized_bin_confidence_seed1():
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=1,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(720, 1280))
    try:
        assert plugin.execute("calibrate", {}).status == "success"
        assert plugin.execute("pick", {"object_id": "red"}).status == "success"
        result = plugin.execute("place_in_sector", {"sector": "left"})
        assert result.status == "success", result
        assert result.data["placement_verified"] is True
    finally:
        plugin.close()


@pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets are not installed")
def test_place_in_sector_rejects_out_of_table_without_moving():
    plugin = ArucoManipulationPlugin(root=str(ASSET_ROOT), seed=0,
        board_config_path=REPO_ROOT / "config/aruco_board.json", image_size=(480, 640))
    try:
        assert plugin.execute("calibrate", {}).status == "success"
        assert plugin.execute("pick", {"object_id": "red"}).status == "success"
        before = plugin.sim._grasp_point().copy()
        result = plugin.execute("place_in_sector", {"sector": "left", "u": 0.5, "v": 1.5})
        assert result.status == "failed"
        assert result.reason == "SECTOR_REJECTED"
        assert result.data["failure_reason"] == "grid_v_out_of_range"
        assert plugin.sim._holding == "red"
        assert plugin.sim._grasp_point() == pytest.approx(before)
    finally:
        plugin.close()
