"""Geometry-only helpers for bounded tabletop agent skills.

Named destinations are derived from the calibrated fiducial-board frame, not
from hard-coded robot-base coordinates or simulator object poses.

Two addressing schemes are supported:

* **Named sectors** (``left``, ``center``, ``right``, ``left_front``,
  ``right_back``, ...) on a fixed 3 x 3 grid whose cell centres are fractions
  of the printed board grid.  The legacy three names keep their historical
  coordinates (columns 1/6, 1/2, 5/6 of the grid width on the far row), so
  existing callers do not move.
* **Normalized grid coordinates** ``(u, v)`` in ``[0, 1]`` that are *not*
  snapped: ``u`` runs along the printed board +X axis and ``v`` along +Y.
  ``u = 1/6, 1/2, 5/6`` reproduce the named columns exactly.

Every derived point is inside the printed grid (the paper margin is not a
placement surface) and is checked against an optional base-frame workspace
window.  Out-of-table requests raise ``ValueError``; nothing is clamped.

The board surface height comes from the calibrated board pose, so the zone is
a point on the plane the robot can actually see, not a world constant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

#: Lateral column positions as fractions of the printed grid width.
SECTOR_COLUMN_FRACTIONS: tuple[float, float, float] = (1.0 / 6.0, 0.5, 5.0 / 6.0)

#: Row positions as fractions of the printed grid height (0 = near edge).
SECTOR_ROW_FRACTIONS: tuple[float, float, float] = (1.0 / 6.0, 0.5, 5.0 / 6.0)

#: Default row for the legacy left/center/right names (the far row, 0.90).
LEGACY_ROW_FRACTION = 0.90

#: Named sectors on the 3 x 3 grid.  ``left``/``center``/``right`` are the
#: legacy far-row names; the remaining entries are explicit grid-cell names.
SECTOR_NAMES: dict[str, tuple[int, int]] = {
    # (column, row) indices into SECTOR_COLUMN_FRACTIONS / SECTOR_ROW_FRACTIONS
    "left": (0, 2),
    "center": (1, 2),
    "right": (2, 2),
    "left_front": (0, 0),
    "center_front": (1, 0),
    "right_front": (2, 0),
    "left_middle": (0, 1),
    "center_middle": (1, 1),
    "right_middle": (2, 1),
    "left_back": (0, 2),
    "center_back": (1, 2),
    "right_back": (2, 2),
}

#: Legacy names that default to the historical far row (0.90) instead of the
#: 3 x 3 grid row (5/6).  Kept so existing callers do not move.
_LEGACY_COLUMN_NAMES = frozenset({"left", "center", "right"})

#: Half-size used by callers for coarse clearance and verification radii.
DEFAULT_SECTOR_HALF_EXTENT_M = 0.045


@dataclass(frozen=True, slots=True)
class TableZone:
    """One named point on the fiducial board plane and its base-frame pose."""

    zone_id: str
    board_xy_m: tuple[float, float]
    base_xy_m: tuple[float, float]
    surface_z_m: float
    half_extent_m: float = DEFAULT_SECTOR_HALF_EXTENT_M
    #: Normalized (u, v) inside the printed grid that produced this point.
    grid_uv: tuple[float, float] | None = None


def sector_names() -> tuple[str, ...]:
    """Return every supported named sector, in a stable order."""
    return tuple(SECTOR_NAMES)


def sector_uv(name: str) -> tuple[float, float]:
    """Map a named sector to its normalized grid coordinates."""
    if not isinstance(name, str) or name not in SECTOR_NAMES:
        raise ValueError(f"unknown_zone:{name}")
    column, row = SECTOR_NAMES[name]
    v = LEGACY_ROW_FRACTION if name in _LEGACY_COLUMN_NAMES else SECTOR_ROW_FRACTIONS[row]
    return SECTOR_COLUMN_FRACTIONS[column], v


def _validate_unit_interval(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid_grid_{label}")
    converted = float(value)
    if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
        raise ValueError(f"grid_{label}_out_of_range")
    return converted


def _validate_workspace(workspace: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if workspace is None:
        return None
    try:
        x_low, x_high = (float(v) for v in workspace["x"])
        y_low, y_high = (float(v) for v in workspace["y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid_workspace_window") from exc
    if not all(math.isfinite(v) for v in (x_low, x_high, y_low, y_high)) or x_low > x_high or y_low > y_high:
        raise ValueError("invalid_workspace_window")
    return (x_low, x_high), (y_low, y_high)


def _validate_board_transform(T_base_board: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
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
    return matrix


def _board_grid_geometry(board_config: Any) -> tuple[int, int, float, float, float, float, float]:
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
    return columns_n, rows_n, marker_size, marker_gap, margin, grid_width, grid_height


def _derive_from_uv(
    zone_id: str,
    u: float,
    v: float,
    T_base_board: Sequence[Sequence[float]],
    board_config: Any,
    workspace: Any = None,
) -> TableZone:
    matrix = _validate_board_transform(T_base_board)
    _, _, _, _, margin, grid_width, grid_height = _board_grid_geometry(board_config)
    u = _validate_unit_interval(u, "u")
    v = _validate_unit_interval(v, "v")
    board_x = margin + u * grid_width
    board_y = margin + v * grid_height
    point = (board_x, board_y, 0.0, 1.0)
    base = tuple(sum(matrix[r][c] * point[c] for c in range(4)) for r in range(3))
    if not all(math.isfinite(value) for value in base):
        raise ValueError("invalid_zone_transform")
    window = _validate_workspace(workspace)
    if window is not None:
        (x_low, x_high), (y_low, y_high) = window
        if not (x_low <= base[0] <= x_high):
            raise ValueError("sector_outside_workspace_x")
        if not (y_low <= base[1] <= y_high):
            raise ValueError("sector_outside_workspace_y")
    return TableZone(zone_id, (board_x, board_y), (base[0], base[1]), base[2], grid_uv=(u, v))


def derive_table_zone(
    zone_id: str,
    T_base_board: Sequence[Sequence[float]],
    board_config: Any,
    *,
    row_fraction: float | None = None,
    workspace: Any = None,
) -> TableZone:
    """Derive a named sector from calibrated board geometry.

    ``left``/``center``/``right`` map to the historical far-row columns
    (``row_fraction`` defaults to 0.90).  Any other name in
    :data:`SECTOR_NAMES` maps to its 3 x 3 grid cell.  ``row_fraction`` may
    override the row of the legacy three names only; it must stay inside the
    printed grid.

    ``workspace`` is an optional ``{"x": (low, high), "y": (low, high)}``
    window in the robot-base frame.  A point outside it raises
    ``ValueError("sector_outside_workspace_*")`` - the caller must not clamp.
    """
    if not isinstance(zone_id, str) or zone_id not in SECTOR_NAMES:
        raise ValueError(f"unknown_zone:{zone_id}")
    u, v = sector_uv(zone_id)
    if row_fraction is not None:
        if isinstance(row_fraction, bool) or not isinstance(row_fraction, (int, float)) or not math.isfinite(float(row_fraction)) or not 0.0 < float(row_fraction) < 1.0:
            raise ValueError("invalid_zone_row_fraction")
        if zone_id in _LEGACY_COLUMN_NAMES:
            v = float(row_fraction)
        elif abs(float(row_fraction) - v) > 1e-9:
            raise ValueError("row_fraction_only_applies_to_legacy_columns")
    return _derive_from_uv(zone_id, u, v, T_base_board, board_config, workspace)


def derive_grid_zone(
    u: float,
    v: float,
    T_base_board: Sequence[Sequence[float]],
    board_config: Any,
    *,
    workspace: Any = None,
) -> TableZone:
    """Derive an arbitrary, unsnapped point on the printed board grid.

    ``u``/``v`` are normalized board-grid coordinates in ``[0, 1]``.  Values
    outside that range, non-finite values or booleans raise ``ValueError``;
    they are never clamped.  The returned ``zone_id`` is ``grid(u,v)`` with
    three decimals for logging.
    """
    u = _validate_unit_interval(u, "u")
    v = _validate_unit_interval(v, "v")
    return _derive_from_uv(f"grid({u:.3f},{v:.3f})", u, v, T_base_board, board_config, workspace)


__all__ = [
    "DEFAULT_SECTOR_HALF_EXTENT_M",
    "LEGACY_ROW_FRACTION",
    "SECTOR_COLUMN_FRACTIONS",
    "SECTOR_NAMES",
    "SECTOR_ROW_FRACTIONS",
    "TableZone",
    "derive_grid_zone",
    "derive_table_zone",
    "sector_names",
    "sector_uv",
]
