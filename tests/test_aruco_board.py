"""Tests for the configured ArUco board and printable/texture renderers."""

import json

import cv2
import pytest

from robovlm.aruco_board import (
    build_grid_board,
    load_board_config,
    render_board_image,
    save_board_png,
    save_board_svg,
)


def test_default_configuration_describes_physical_board_geometry() -> None:
    config = load_board_config()

    assert config.dictionary == "DICT_4X4_50"
    assert config.grid_size == (8, 6)
    assert config.marker_ids == tuple(range(48))
    assert config.marker_size_m == pytest.approx(0.035)
    assert config.marker_gap_m == pytest.approx(0.01)
    assert config.print_margin_m == pytest.approx(0.005)
    assert config.board_size_m == pytest.approx((0.36, 0.27))


def test_opencv_grid_board_uses_configured_ids_and_marker_geometry() -> None:
    config = load_board_config()
    board = build_grid_board(config)

    assert tuple(board.getIds().flatten().tolist()) == config.marker_ids
    assert tuple(board.getGridSize()) == config.grid_size
    assert board.getMarkerLength() == pytest.approx(config.marker_size_m)
    assert board.getMarkerSeparation() == pytest.approx(config.marker_gap_m)
    right_bottom = board.getRightBottomCorner()
    assert tuple(right_bottom[:2]) == pytest.approx((0.35, 0.26))


def test_texture_image_decodes_every_configured_dictionary_id() -> None:
    config = load_board_config()
    image = render_board_image(config, dpi=100)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

    corners, detected_ids, rejected = detector.detectMarkers(image)

    assert image.ndim == 3
    assert image.shape[2] == 3
    assert detected_ids is not None
    assert sorted(detected_ids.flatten().tolist()) == sorted(config.marker_ids)


def test_png_writer_preserves_rendered_texture_dimensions(tmp_path) -> None:
    config = load_board_config()
    output = tmp_path / "board.png"

    save_board_png(config, output, dpi=100)

    rendered = cv2.imread(str(output), cv2.IMREAD_COLOR)
    assert rendered is not None
    assert rendered.shape == render_board_image(config, dpi=100).shape


def test_svg_embeds_texture_at_exact_physical_board_dimensions(tmp_path) -> None:
    config = load_board_config()
    output = tmp_path / "board.svg"

    save_board_svg(config, output, dpi=100)

    svg = output.read_text(encoding="utf-8")
    assert "width=\"360mm\"" in svg
    assert "height=\"270mm\"" in svg
    assert "viewBox=\"0 0 " in svg
    assert "data:image/png;base64," in svg
    assert "preserveAspectRatio=\"none\"" in svg


def test_configuration_rejects_board_dimensions_inconsistent_with_grid(tmp_path) -> None:
    invalid = {
        "dictionary": "DICT_4X4_50",
        "grid_size": [4, 3],
        "marker_ids": list(range(12)),
        "marker_size_m": 0.04,
        "marker_gap_m": 0.01,
        "print_margin_m": 0.005,
        "board_size_m": [0.201, 0.15],
        "border_bits": 1,
    }
    config_path = tmp_path / "invalid.json"
    config_path.write_text(json.dumps(invalid), encoding="utf-8")

    with pytest.raises(ValueError, match="board_size_m"):
        load_board_config(config_path)
