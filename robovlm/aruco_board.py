from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "aruco_board.json"
_REQUIRED_KEYS = {
    "dictionary",
    "grid_size",
    "marker_ids",
    "marker_size_m",
    "marker_gap_m",
    "print_margin_m",
    "board_size_m",
    "border_bits",
}


@dataclass(frozen=True)
class BoardConfig:
    dictionary: str
    grid_size: tuple[int, int]
    marker_ids: tuple[int, ...]
    marker_size_m: float
    marker_gap_m: float
    print_margin_m: float
    board_size_m: tuple[float, float]
    border_bits: int


def _real_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _pair_of_positive_numbers(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two positive numbers")
    pair = (_real_number(value[0], name), _real_number(value[1], name))
    if any(item <= 0 for item in pair):
        raise ValueError(f"{name} must contain exactly two positive numbers")
    return pair


def load_board_config(path: str | Path | None = None) -> BoardConfig:
    """Load and validate board dimensions and marker geometry from JSON."""
    config_path = _DEFAULT_CONFIG if path is None else Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid ArUco board JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("ArUco board configuration must be a JSON object")
    missing = _REQUIRED_KEYS - raw.keys()
    unexpected = raw.keys() - _REQUIRED_KEYS
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {sorted(missing)}")
        if unexpected:
            details.append(f"unexpected keys: {sorted(unexpected)}")
        raise ValueError("invalid ArUco board configuration (" + ", ".join(details) + ")")

    dictionary = raw["dictionary"]
    if not isinstance(dictionary, str) or re.fullmatch(r"DICT_[A-Z0-9_]+", dictionary) is None:
        raise ValueError("dictionary must name an OpenCV predefined DICT_* dictionary")

    grid = raw["grid_size"]
    if (
        not isinstance(grid, list)
        or len(grid) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in grid)
    ):
        raise ValueError("grid_size must be [columns, rows] of positive integers")
    columns, rows = grid

    ids = raw["marker_ids"]
    if (
        not isinstance(ids, list)
        or len(ids) != columns * rows
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in ids)
    ):
        raise ValueError("marker_ids must contain one nonnegative integer per grid cell")
    if len(set(ids)) != len(ids):
        raise ValueError("marker_ids must be unique")

    marker_size = _real_number(raw["marker_size_m"], "marker_size_m")
    marker_gap = _real_number(raw["marker_gap_m"], "marker_gap_m")
    margin = _real_number(raw["print_margin_m"], "print_margin_m")
    if marker_size <= 0:
        raise ValueError("marker_size_m must be positive")
    if marker_gap <= 0:
        raise ValueError("marker_gap_m must be positive")
    if margin <= 0:
        raise ValueError("print_margin_m must be positive for marker quiet zones")

    board_size = _pair_of_positive_numbers(raw["board_size_m"], "board_size_m")
    expected_size = (
        columns * marker_size + (columns - 1) * marker_gap + 2 * margin,
        rows * marker_size + (rows - 1) * marker_gap + 2 * margin,
    )
    if any(abs(actual - expected) > max(1e-9, abs(expected) * 1e-9) for actual, expected in zip(board_size, expected_size)):
        raise ValueError("board_size_m does not match marker grid, gap, and print margin")

    border_bits = _positive_integer(raw["border_bits"], "border_bits")
    return BoardConfig(
        dictionary=dictionary,
        grid_size=(columns, rows),
        marker_ids=tuple(ids),
        marker_size_m=marker_size,
        marker_gap_m=marker_gap,
        print_margin_m=margin,
        board_size_m=board_size,
        border_bits=border_bits,
    )


def _opencv_modules() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("ArUco rendering requires OpenCV contrib and NumPy") from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("ArUco rendering requires an OpenCV contrib build with cv2.aruco")
    return cv2, np


def _dictionary(config: BoardConfig, cv2: Any) -> Any:
    aruco = cv2.aruco
    dictionary_id = getattr(aruco, config.dictionary, None)
    if dictionary_id is None:
        raise ValueError(f"unsupported OpenCV ArUco dictionary: {config.dictionary}")
    try:
        dictionary = aruco.getPredefinedDictionary(dictionary_id)
        capacity = int(dictionary.bytesList.shape[0])
    except Exception as exc:
        raise ValueError(f"OpenCV could not load dictionary {config.dictionary}") from exc
    if any(marker_id >= capacity for marker_id in config.marker_ids):
        raise ValueError(f"marker_ids exceed the capacity of {config.dictionary} ({capacity})")
    return dictionary


def build_grid_board(config: BoardConfig) -> Any:
    """Build an OpenCV GridBoard with the configured IDs and metric spacing."""
    cv2, np = _opencv_modules()
    dictionary = _dictionary(config, cv2)
    ids = np.asarray(config.marker_ids, dtype=np.int32)
    return cv2.aruco.GridBoard(
        config.grid_size, config.marker_size_m, config.marker_gap_m, dictionary, ids
    )


def _render_dimensions(config: BoardConfig, dpi: int) -> tuple[int, int, int, int, int]:
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")
    pixels_per_meter = dpi / 0.0254
    marker_px = max(1, round(config.marker_size_m * pixels_per_meter))
    gap_px = max(1, round(config.marker_gap_m * pixels_per_meter))
    margin_px = max(1, round(config.print_margin_m * pixels_per_meter))
    columns, rows = config.grid_size
    width = 2 * margin_px + columns * marker_px + (columns - 1) * gap_px
    height = 2 * margin_px + rows * marker_px + (rows - 1) * gap_px
    if width * height > 100_000_000:
        raise ValueError("requested board render exceeds 100 megapixels")
    return width, height, marker_px, gap_px, margin_px


def render_board_image(config: BoardConfig, *, dpi: int = 300) -> Any:
    """Render a BGR PNG-ready texture with white quiet margins around the markers."""
    cv2, np = _opencv_modules()
    dictionary = _dictionary(config, cv2)
    width, height, marker_px, gap_px, margin_px = _render_dimensions(config, dpi)
    image = np.full((height, width), 255, dtype=np.uint8)
    columns, rows = config.grid_size
    for index, marker_id in enumerate(config.marker_ids):
        row, column = divmod(index, columns)
        x = margin_px + column * (marker_px + gap_px)
        y = margin_px + row * (marker_px + gap_px)
        marker = cv2.aruco.generateImageMarker(
            dictionary, marker_id, marker_px, borderBits=config.border_bits
        )
        image[y : y + marker_px, x : x + marker_px] = marker
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def save_board_png(
    config: BoardConfig, output_path: str | Path, *, dpi: int = 300
) -> Path:
    """Save a color PNG texture that can be referenced by MuJoCo as an image."""
    cv2, _ = _opencv_modules()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), render_board_image(config, dpi=dpi)):
        raise OSError(f"OpenCV could not write board PNG to {destination}")
    return destination


def _format_mm(meters: float) -> str:
    value = Decimal(str(meters)) * Decimal(1000)
    return format(value.normalize(), "f")


def save_board_svg(
    config: BoardConfig, output_path: str | Path, *, dpi: int = 300
) -> Path:
    """Save a self-contained SVG sized to the exact physical board dimensions."""
    cv2, _ = _opencv_modules()
    image = render_board_image(config, dpi=dpi)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("OpenCV could not encode the board texture for SVG")
    data = base64.b64encode(encoded.tobytes()).decode("ascii")
    height_px, width_px = image.shape[:2]
    width_mm = _format_mm(config.board_size_m[0])
    height_mm = _format_mm(config.board_size_m[1])
    description = (
        f"{config.grid_size[0]} columns by {config.grid_size[1]} rows; "
        f"dictionary {config.dictionary}; marker IDs {", ".join(map(str, config.marker_ids))}"
    )
    svg = (
        "<svg xmlns=\"http://www.w3.org/2000/svg\" "
        "xmlns:xlink=\"http://www.w3.org/1999/xlink\" "
        f"width=\"{width_mm}mm\" height=\"{height_mm}mm\" "
        f"viewBox=\"0 0 {width_px} {height_px}\">\n"
        f"<title>ArUco {config.dictionary} board</title>\n"
        f"<desc>{description}</desc>\n"
        f"<image x=\"0\" y=\"0\" width=\"{width_px}\" "
        f"height=\"{height_px}\" preserveAspectRatio=\"none\" "
        f"href=\"data:image/png;base64,{data}\" "
        f"xlink:href=\"data:image/png;base64,{data}\"/>\n</svg>\n"
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(svg, encoding="utf-8")
    return destination


__all__ = [
    "BoardConfig",
    "build_grid_board",
    "load_board_config",
    "render_board_image",
    "save_board_png",
    "save_board_svg",
]
