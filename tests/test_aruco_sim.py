"""Scene integration tests for the RGB-visible, non-colliding ArUco board."""
from pathlib import Path
import os

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from robovlm.aruco_board import load_board_config
from robovlm.aruco_sim import ArucoSO101SimPlugin
from robovlm.aruco_gridboard import GridBoardConfig
from robovlm.aruco_localization import ArUcoLocalizationProvider, LocalizationStatus
from robovlm.camera_calibration import CameraIntrinsics

REPO = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path(os.environ.get("ROBOVLM_SO101_ROOT", "/opt/lerobot/so101-tabletop-mujoco"))
pytestmark = pytest.mark.skipif(not (ASSET_ROOT / "so101_tabletop.xml").is_file(), reason="SO-101 MuJoCo assets not installed; set ROBOVLM_SO101_ROOT")


def test_scene_contains_visual_only_board_geom():
    sim = ArucoSO101SimPlugin(root=ASSET_ROOT, board_config_path=REPO / "config/aruco_board.json")
    try:
        geom = sim._model.geom("aruco_board_surface")
        assert int(sim._model.geom_contype[geom.id]) == 0
        assert int(sim._model.geom_conaffinity[geom.id]) == 0
    finally:
        sim.close()


def test_front_rgb_detects_real_configured_aruco_ids():
    cfg = load_board_config(REPO / "config/aruco_board.json")
    sim = ArucoSO101SimPlugin(root=ASSET_ROOT, board_config_path=REPO / "config/aruco_board.json", image_size=(720, 1280))
    try:
        rgb = sim.render("scene")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.dictionary))
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        _corners, ids, _rejected = detector.detectMarkers(gray)
        detected = set() if ids is None else {int(v) for v in ids.reshape(-1)}
        assert len(detected) >= 4, f"front RGB saw only {len(detected)} board markers: {sorted(detected)}"
        assert detected <= set(cfg.marker_ids)
        camera = sim.camera_intrinsics("scene")
        intr = CameraIntrinsics(width=camera["width"], height=camera["height"],
                                fx=camera["fx"], fy=camera["fy"], cx=camera["cx"], cy=camera["cy"])
        grid = GridBoardConfig(cfg.dictionary, cfg.grid_size[0], cfg.grid_size[1],
                               cfg.marker_size_m * 1000.0, cfg.marker_gap_m * 1000.0,
                               cfg.print_margin_m * 1000.0, cfg.marker_ids)
        loc = ArUcoLocalizationProvider(grid, intr, min_markers=4)
        result = loc.localize(rgb[:, :, ::-1].copy(), timestamp=3.0)
        assert result.status is LocalizationStatus.OK, result.reason
        assert result.pose is not None and result.pose.translation[2] > 0.0
        assert len(result.detected_ids) >= 4
    finally:
        sim.close()


def test_observe_uses_rgb_aruco_pose_for_metric_objects():
    sim = ArucoSO101SimPlugin(root=ASSET_ROOT, board_config_path=REPO / "config/aruco_board.json", image_size=(720, 1280))
    try:
        obs = sim.observe()
        board = obs.robot_state.get("board")
        assert board and board["status"] == "ok", board
        assert board["source"] == "aruco_rgb"
        assert "cam_pos_m" not in obs.frames["scene"].calibration
        for colour in ("red", "blue", "yellow"):
            obj = next((o for o in obs.objects if o.get("id") == colour), None)
            assert obj is not None, f"missing RGB detection for {colour}"
            assert obj["source"] == "aruco_rgb"
            truth = sim.oracle_object_pose(colour)["xpos_m"]
            error = float(np.linalg.norm(np.asarray(obj["world_xy_m"]) - np.asarray(truth[:2])))
            assert error < 0.020, f"{colour} XY error {error*1000:.1f} mm"
        box = next((o for o in obs.objects if o.get("id") == "box"), None)
        assert box is not None, "green bin must be localized from RGB"
        truth_box = sim._data.xpos[sim._box_body].copy()
        box_error = float(np.linalg.norm(np.asarray(box["world_xy_m"]) - truth_box[:2]))
        assert box_error < 0.010, f"box XY error {box_error*1000:.1f} mm"
    finally:
        sim.close()
