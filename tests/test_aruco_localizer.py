from pathlib import Path

import numpy as np
import pytest
cv2 = pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from robovlm.aruco_board import build_grid_board, load_board_config
from robovlm.aruco_gridboard import GridBoardConfig, load_config as load_grid_config
from robovlm.aruco_localization import ArUcoLocalizationProvider, LocalizationStatus
from robovlm.camera_calibration import CameraIntrinsics

REPO = Path(__file__).resolve().parents[1]

def make_configs():
    board = load_board_config(REPO / "config/aruco_board.json")
    grid = GridBoardConfig(
        dictionary=board.dictionary,
        columns=board.grid_size[0],
        rows=board.grid_size[1],
        marker_size_mm=board.marker_size_m * 1000.0,
        marker_gap_mm=board.marker_gap_m * 1000.0,
        margin_mm=board.print_margin_m * 1000.0,
        ids=board.marker_ids,
    )
    intr = CameraIntrinsics(width=800, height=600, fx=900.0, fy=900.0,
                            cx=400.0, cy=300.0, distortion=())
    return board, grid, intr

def test_localizer_solves_real_opencv_board_rgb():
    board, grid, intr = make_configs()
    model_board = build_grid_board(board)
    gray = cv2.aruco.drawPlanarBoard(model_board, (800, 600), marginSize=35, borderBits=1)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    provider = ArUcoLocalizationProvider(grid, intr, min_markers=4, max_reprojection_error_px=4.0)
    result = provider.localize(image, timestamp=123.0)
    assert result.status is LocalizationStatus.OK, result.reason
    assert result.pose is not None
    assert len(result.detected_ids) >= 4
    assert result.pose.translation[2] > 0.0
    assert result.reprojection_error_px < 4.0
    assert result.timestamp == 123.0

def test_localizer_fails_closed_on_no_markers_and_resolution_mismatch():
    _board, grid, intr = make_configs()
    provider = ArUcoLocalizationProvider(grid, intr, min_markers=4)
    blank = np.full((600, 800, 3), 255, dtype=np.uint8)
    no_markers = provider.localize(blank)
    assert no_markers.status is LocalizationStatus.NO_MARKERS
    assert no_markers.pose is None
    wrong_size = provider.localize(np.full((480, 640, 3), 255, dtype=np.uint8))
    assert wrong_size.status is LocalizationStatus.INVALID_FRAME
    assert wrong_size.pose is None


def test_gridboard_loader_accepts_the_shared_metric_json_config():
    grid = load_grid_config(REPO / "config/aruco_board.json")
    assert (grid.columns, grid.rows) == (8, 6)
    assert grid.ids == tuple(range(48))
    assert grid.marker_size_mm == pytest.approx(35.0)
    assert grid.marker_gap_mm == pytest.approx(10.0)
    assert grid.margin_mm == pytest.approx(5.0)
