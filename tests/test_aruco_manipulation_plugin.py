from pathlib import Path
import os
import pytest
pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin

ASSET_ROOT = Path(os.environ.get("ROBOVLM_SO101_ROOT", "/opt/lerobot/so101-tabletop-mujoco"))
pytestmark = pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets not installed; set ROBOVLM_SO101_ROOT")
REPO = Path(__file__).resolve().parents[1]

def make_plugin(seed=0):
    return ArucoManipulationPlugin(
        root=ASSET_ROOT, seed=seed, board_config_path=REPO / "config/aruco_board.json",
        image_size=(720, 1280),
    )

def test_rgb_aruco_plugin_picks_and_places_red_cube_in_bin(monkeypatch):
    plugin = make_plugin(0)
    try:
        original_camera_calibration = plugin.sim._camera_calibration
        def forbid_oracle(*args, **kwargs):
            raise AssertionError("controller must not call evaluator ground truth")
        def camera_calibration_without_front(role):
            if role == "scene":
                raise AssertionError("front-camera pose must come from RGB ArUco, not MuJoCo")
            return original_camera_calibration(role)
        monkeypatch.setattr(plugin.sim, "oracle_object_pose", forbid_oracle)
        monkeypatch.setattr(plugin.sim, "oracle_cubes_in_box", forbid_oracle)
        monkeypatch.setattr(plugin.sim, "_camera_calibration", camera_calibration_without_front)
        calibration = plugin.execute("calibrate", {})
        assert calibration.status == "success", calibration
        picked = plugin.execute("pick", {"object_id": "red"})
        assert picked.status == "success", picked
        assert picked.data["grasped"] is True
        observation = plugin.observe()
        assert observation.robot_state["holding"] is None, "contact-derived object identity must not leak into VLM observations"
        placed = plugin.execute("place", {"target_id": "box"})
        assert placed.status == "success", placed
        assert placed.data["placement_verified"] is True
        # Restore the isolated evaluator hooks only after controller execution.
        monkeypatch.undo()
        assert plugin.sim.oracle_cubes_in_box() >= 1
    finally:
        plugin.stop()

def test_place_without_a_grasp_fails_closed():
    plugin = make_plugin(0)
    try:
        result = plugin.execute("place", {"target_id": "box"})
        assert result.status == "failed"
        assert result.reason == "GRASP_FAILED"
    finally:
        plugin.stop()
