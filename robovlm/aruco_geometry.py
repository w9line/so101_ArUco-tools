"""Pure-Python geometry primitives for camera and marker coordinates.

Transforms use homogeneous column-vector convention: ``T_target_source`` maps
a point expressed in ``source`` into ``target`` by ``p_target = T @ p_source``.
This module deliberately depends only on the Python standard library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import TypeAlias

RigidTransform: TypeAlias = tuple[tuple[float, float, float, float], ...]

__all__ = [
    "RigidTransform",
    "compose_transforms",
    "invert_transform",
    "pixel_ray_plane_intersection",
    "transform_point",
    "validate_transform",
]


def _is_sequence(value: object) -> bool:
    """Accept standard sequences and array-like objects without importing them."""
    if isinstance(value, (str, bytes, bytearray)):
        return False
    return hasattr(value, "__len__") and hasattr(value, "__iter__")


def _is_real(value: object) -> bool:
    """Recognize real scalar types (including optional NumPy scalars), not bools."""
    return isinstance(value, Real) and not isinstance(value, bool)


def validate_transform(transform: Sequence[Sequence[float]]) -> RigidTransform:
    """Return a finite 4x4 transform as immutable float tuples.

    The matrix must contain a proper orthonormal rotation and a homogeneous
    last row ``(0, 0, 0, 1)``. A small absolute tolerance (1e-6) accommodates
    ordinary floating-point roundoff; scale, shear and reflections are rejected.
    """
    if not _is_sequence(transform) or len(transform) != 4:
        raise ValueError("transform must be a 4x4 sequence")
    rows: list[tuple[float, float, float, float]] = []
    for index, row in enumerate(transform):
        if not _is_sequence(row) or len(row) != 4:
            raise ValueError(f"transform row {index} must contain 4 numbers")
        values: list[float] = []
        for value in row:
            if not _is_real(value):
                raise ValueError("transform entries must be finite real numbers")
            converted = float(value)
            if not math.isfinite(converted):
                raise ValueError("transform entries must be finite real numbers")
            values.append(converted)
        rows.append((values[0], values[1], values[2], values[3]))

    tolerance = 1e-6
    expected_bottom_row = (0.0, 0.0, 0.0, 1.0)
    if any(
        abs(rows[3][i] - expected) > tolerance
        for i, expected in enumerate(expected_bottom_row)
    ):
        raise ValueError("transform last row must be (0, 0, 0, 1)")

    rotation = tuple(row[:3] for row in rows[:3])
    for i in range(3):
        for j in range(3):
            dot = sum(rotation[i][k] * rotation[j][k] for k in range(3))
            expected = 1.0 if i == j else 0.0
            if abs(dot - expected) > tolerance:
                raise ValueError("transform rotation must be orthonormal")
    a, b, c = rotation
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if abs(determinant - 1.0) > tolerance:
        raise ValueError("transform rotation must have determinant +1")
    return tuple(rows)


def invert_transform(transform: Sequence[Sequence[float]]) -> RigidTransform:
    """Invert ``T_target_source`` to obtain ``T_source_target``.

    Rigid inversion uses ``R.T`` and ``-R.T @ t``; it does not rely on a
    general-purpose matrix package.
    """
    matrix = validate_transform(transform)
    rotation_t = tuple(tuple(matrix[j][i] for j in range(3)) for i in range(3))
    translation = tuple(
        -sum(rotation_t[i][j] * matrix[j][3] for j in range(3))
        for i in range(3)
    )
    inverse = tuple(
        tuple(rotation_t[i][j] for j in range(3)) + (translation[i],)
        for i in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    return validate_transform(inverse)


def _finite_vector(value: Sequence[float], length: int, name: str) -> tuple[float, ...]:
    if not _is_sequence(value) or len(value) != length:
        raise ValueError(f"{name} must contain {length} finite numbers")
    result: list[float] = []
    for item in value:
        if not _is_real(item):
            raise ValueError(f"{name} must contain {length} finite numbers")
        converted = float(item)
        if not math.isfinite(converted):
            raise ValueError(f"{name} must contain {length} finite numbers")
        result.append(converted)
    return tuple(result)


def transform_point(
    transform: Sequence[Sequence[float]], point_source: Sequence[float]
) -> tuple[float, float, float]:
    """Map a 3D point from the source frame into the target frame.

    ``transform`` is ``T_target_source`` and points are Cartesian ``(x, y, z)``
    coordinates. Invalid or non-finite inputs raise :class:`ValueError`.
    """
    matrix = validate_transform(transform)
    point = _finite_vector(point_source, 3, "point_source")
    return tuple(
        sum(matrix[i][j] * point[j] for j in range(3)) + matrix[i][3]
        for i in range(3)
    )  # type: ignore[return-value]


def compose_transforms(
    T_target_mid: Sequence[Sequence[float]],
    T_mid_source: Sequence[Sequence[float]],
) -> RigidTransform:
    """Compose ``T_target_mid`` and ``T_mid_source`` into ``T_target_source``.

    With column vectors, the source-to-mid transform is applied first:
    ``T_target_source = T_target_mid @ T_mid_source``. Both operands must be
    valid rigid transforms.
    """
    target_mid = validate_transform(T_target_mid)
    mid_source = validate_transform(T_mid_source)
    rotation = tuple(
        tuple(
            sum(target_mid[i][k] * mid_source[k][j] for k in range(3))
            for j in range(3)
        )
        for i in range(3)
    )
    translation = tuple(
        sum(target_mid[i][k] * mid_source[k][3] for k in range(3))
        + target_mid[i][3]
        for i in range(3)
    )
    composed = tuple(
        tuple(rotation[i][j] for j in range(3)) + (translation[i],)
        for i in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    return validate_transform(composed)


def _validate_camera_matrix(
    intrinsics: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    """Validate the conventional upper-triangular pinhole camera matrix."""
    if not _is_sequence(intrinsics) or len(intrinsics) != 3:
        raise ValueError("intrinsics must be a 3x3 pinhole camera matrix")
    rows: list[tuple[float, float, float]] = []
    for index, row in enumerate(intrinsics):
        if not _is_sequence(row) or len(row) != 3:
            raise ValueError(f"intrinsics row {index} must contain 3 numbers")
        values: list[float] = []
        for item in row:
            if not _is_real(item):
                raise ValueError("intrinsics entries must be finite real numbers")
            converted = float(item)
            if not math.isfinite(converted):
                raise ValueError("intrinsics entries must be finite real numbers")
            values.append(converted)
        rows.append((values[0], values[1], values[2]))

    tolerance = 1e-12
    if (
        abs(rows[1][0]) > tolerance
        or abs(rows[2][0]) > tolerance
        or abs(rows[2][1]) > tolerance
        or abs(rows[2][2] - 1.0) > tolerance
    ):
        raise ValueError("intrinsics must have form ((fx, skew, cx), (0, fy, cy), (0, 0, 1))")
    if rows[0][0] <= 0.0 or rows[1][1] <= 0.0:
        raise ValueError("intrinsics focal lengths fx and fy must be positive")
    return (
        rows[0],
        (0.0, rows[1][1], rows[1][2]),
        (0.0, 0.0, 1.0),
    )


def pixel_ray_plane_intersection(
    pixel: Sequence[float],
    intrinsics: Sequence[Sequence[float]],
    T_target_camera: Sequence[Sequence[float]],
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
) -> tuple[float, float, float] | None:
    """Intersect an image pixel's pinhole ray with a plane.

    Coordinates follow the computer-vision camera convention: camera ``+X``
    points right, ``+Y`` down, and ``+Z`` forward. ``intrinsics`` is
    ``((fx, skew, cx), (0, fy, cy), (0, 0, 1))`` in pixel units.
    ``T_target_camera`` maps camera coordinates into the frame in which
    ``plane_point`` and ``plane_normal`` are expressed. The plane is defined by
    ``dot(plane_normal, point - plane_point) == 0``; its normal need not be
    normalized.

    Returns the intersection in the target frame, or ``None`` if the ray is
    parallel to the plane or meets it only behind (or at) the camera. Invalid
    matrices, vectors, or non-finite inputs raise :class:`ValueError`. This is
    ideal pinhole geometry and does not apply lens-distortion corrections.
    """
    u, v = _finite_vector(pixel, 2, "pixel")
    camera_matrix = _validate_camera_matrix(intrinsics)
    camera_to_target = validate_transform(T_target_camera)
    point_on_plane = _finite_vector(plane_point, 3, "plane_point")
    normal = _finite_vector(plane_normal, 3, "plane_normal")
    if sum(component * component for component in normal) <= 1e-24:
        raise ValueError("plane_normal must be non-zero")

    fx, skew, cx = camera_matrix[0]
    _, fy, cy = camera_matrix[1]
    ray_y = (v - cy) / fy
    ray_camera = ((u - cx - skew * ray_y) / fx, ray_y, 1.0)
    ray_target = tuple(
        sum(camera_to_target[i][j] * ray_camera[j] for j in range(3))
        for i in range(3)
    )
    origin_target = tuple(camera_to_target[i][3] for i in range(3))
    numerator = sum(
        normal[i] * (point_on_plane[i] - origin_target[i])
        for i in range(3)
    )
    denominator = sum(normal[i] * ray_target[i] for i in range(3))
    if abs(denominator) <= 1e-12:
        return None
    distance_scale = numerator / denominator
    if distance_scale <= 0.0:
        return None
    return tuple(
        origin_target[i] + distance_scale * ray_target[i]
        for i in range(3)
    )  # type: ignore[return-value]
