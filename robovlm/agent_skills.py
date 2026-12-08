"""Geometry-only helpers for bounded tabletop agent skills.

Named destinations are derived from the calibrated fiducial-board frame, not
from hard-coded robot-base coordinates or simulator object poses."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class TableZone:
    """One named point on the fiducial board plane and its base-frame pose."""

    zone_id: str
    board_xy_m: tuple[float, float]
    base_xy_m: tuple[float, float]
    surface_z_m: float
    half_extent_m: float = 0.045


def derive_table_zone(
    zone_id: str,
    T_base_board: Sequence[Sequence[float]],
    board_config: Any,
    *,
    row_fraction: float = 0.90,
) -> TableZone:
    """Derive left/center/right from calibrated board geometry.

    The lateral labels follow the printed board +X axis (which is image-right
    in the shipped SO-101 scene). The row is a fraction of the printed board
    grid, inside its paper margin. Callers must still validate workspace and
    current RGB-observed occupancy before moving.
    """
    fractions = {"left": 1.0 / 6.0, "center": 0.5, "right": 5.0 / 6.0}
    if zone_id not in fractions:
        raise ValueError(f"unknown_zone:{zone_id}")
    if isinstance(row_fraction, bool) or not isinstance(row_fraction, (int, float)) or not math.isfinite(float(row_fraction)) or not 0.1 <= float(row_fraction) <= 0.95:
        raise ValueError("invalid_zone_row_fraction")
    try:
        matrix = tuple(tuple(float(v) for v in row) for row in T_base_board)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_board_transform") from exc
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix) or not all(math.isfinite(v) for row in matrix for v in row):
        raise ValueError("invalid_board_transform")
    if any(abs(a - b) > 1e-5 for a, b in zip(matrix[3], (0.0, 0.0, 0.0, 1.0))):
        raise ValueError("invalid_board_transform")
    rotation = tuple(tuple(matrix[r][c] for c in range(3)) for r in range(3))
    columns = tuple(tuple(rotation[r][c] for r in range(3)) for c in range(3))
    for i in range(3):
        if abs(sum(v * v for v in columns[i]) - 1.0) > 0.02:
            raise ValueError("invalid_board_rotation")
        for j in range(i):
            if abs(sum(columns[i][k] * columns[j][k] for k in range(3))) > 0.02:
                raise ValueError("invalid_board_rotation")
    cross = (columns[0][1] * columns[1][2] - columns[0][2] * columns[1][1],
             columns[0][2] * columns[1][0] - columns[0][0] * columns[1][2],
             columns[0][0] * columns[1][1] - columns[0][1] * columns[1][0])
    determinant = sum(cross[k] * columns[2][k] for k in range(3))
    if abs(determinant - 1.0) > 0.02:
        raise ValueError("invalid_board_rotation")
    if abs(rotation[0][2]) > 0.02 or abs(rotation[1][2]) > 0.02 or abs(abs(rotation[2][2]) - 1.0) > 0.02:
        raise ValueError("board_not_level")
    if abs(matrix[2][3]) > 0.02:
        raise ValueError("board_not_on_table")
    try:
        columns_n, rows_n = (int(v) for v in board_config.grid_size)
        marker_size = float(board_config.marker_size_m)
        marker_gap = float(board_config.marker_gap_m)
        margin = float(board_config.print_margin_m)
        sheet_width, sheet_height = (float(v) for v in board_config.board_size_m)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("invalid_board_geometry") from exc
    if columns_n < 1 or rows_n < 1 or not all(math.isfinite(v) for v in (marker_size, marker_gap, margin, sheet_width, sheet_height)) or marker_size <= 0 or marker_gap < 0 or margin < 0 or sheet_width <= 0 or sheet_height <= 0:
        raise ValueError("invalid_board_geometry")
    grid_width = columns_n * marker_size + (columns_n - 1) * marker_gap
    grid_height = rows_n * marker_size + (rows_n - 1) * marker_gap
    if sheet_width + 1e-6 < grid_width + 2.0 * margin or sheet_height + 1e-6 < grid_height + 2.0 * margin:
        raise ValueError("board_grid_exceeds_sheet")
    board_x = margin + fractions[zone_id] * grid_width
    board_y = margin + float(row_fraction) * grid_height
    point = (board_x, board_y, 0.0, 1.0)
    base = tuple(sum(matrix[r][c] * point[c] for c in range(4)) for r in range(3))
    if not all(math.isfinite(v) for v in base):
        raise ValueError("invalid_zone_transform")
    return TableZone(zone_id, (board_x, board_y), (base[0], base[1]), base[2])


__all__ = ["TableZone", "derive_table_zone"]
