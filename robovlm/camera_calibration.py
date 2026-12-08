"""Hardware-free camera intrinsics calibration data layer.

This module only *describes* a calibrated camera. It never opens a capture
device, never touches OpenCV and never moves the robot, so it stays usable in
simulation, in tests and on machines without a camera.

Coordinate frames and units
---------------------------
* ``camera_optical`` frame: right-handed, +x right, +y down, +z forward along
  the optical axis (the OpenCV / ROS ``optical_frame`` convention). Points are
  expressed in metres.
* Image plane: pixel coordinates ``u`` to the right, ``v`` down, origin at the
  top-left corner of the top-left pixel. Width/height and the principal point
  are measured in pixels.
* Focal lengths ``fx``/``fy`` are in pixels (pixels per metre at unit depth).
* Distortion coefficients are dimensionless and ordered as OpenCV expects for
  the declared model (``k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4]]]``).

Persisted JSON (ChArUco / ``cv2.calibrateCamera`` style)::

    {
      "camera_name": "front",
      "image_width": 1280,
      "image_height": 720,
      "camera_matrix": {"rows": 3, "cols": 3,
                        "data": [fx, 0, cx, 0, fy, cy, 0, 0, 1]},
      "distortion_model": "plumb_bob",
      "distortion_coefficients": {"rows": 1, "cols": 5,
                                  "data": [k1, k2, p1, p2, k3]}
    }

``camera_matrix`` may also be given as a flat 9-element list.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "CameraIntrinsics",
    "SUPPORTED_DISTORTION_LENGTHS",
    "load_intrinsics",
]

#: Distortion vector lengths accepted by OpenCV's calibration models.
SUPPORTED_DISTORTION_LENGTHS: tuple[int, ...] = (0, 4, 5, 8, 12, 14)

_FRAME_CONVENTION = (
    "camera_optical: right-handed, +x right, +y down, +z forward along the "
    "optical axis; 3D points are in meters, image coordinates in pixels with "
    "the origin at the top-left corner"
)


def _finite(value: Any, name: str) -> float:
    """Coerce ``value`` to a finite float or raise ``ValueError``."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, not bool")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be a whole number of pixels, got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from None
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with optional distortion.

    Constructing the object validates every field, so any instance that exists
    is safe to use for projection. See the module docstring for frames/units.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = ()
    camera_name: str = "camera"

    def __post_init__(self) -> None:
        width = _positive_int(self.width, "width")
        height = _positive_int(self.height, "height")
        fx = _finite(self.fx, "fx")
        fy = _finite(self.fy, "fy")
        cx = _finite(self.cx, "cx")
        cy = _finite(self.cy, "cy")
        if fx <= 0 or fy <= 0:
            raise ValueError(f"focal lengths must be positive, got fx={fx}, fy={fy}")
        if not (0.0 <= cx <= width and 0.0 <= cy <= height):
            raise ValueError(
                f"principal point (cx={cx}, cy={cy}) must lie inside the "
                f"{width}x{height} image"
            )
        if isinstance(self.distortion, (str, bytes)) or not isinstance(self.distortion, Iterable):
            raise ValueError("distortion must be a sequence of numbers")
        distortion = tuple(_finite(value, "distortion") for value in self.distortion)
        if len(distortion) not in SUPPORTED_DISTORTION_LENGTHS:
            raise ValueError(
                f"distortion must have length one of {SUPPORTED_DISTORTION_LENGTHS}, "
                f"got {len(distortion)}"
            )
        if not isinstance(self.camera_name, str) or not self.camera_name.strip():
            raise ValueError("camera_name must be a non-empty string")

        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        object.__setattr__(self, "cx", cx)
        object.__setattr__(self, "cy", cy)
        object.__setattr__(self, "distortion", distortion)
        object.__setattr__(self, "camera_name", self.camera_name.strip())

    # --- derived views -------------------------------------------------
    @property
    def camera_matrix(self) -> tuple[tuple[float, float, float], ...]:
        """3x3 row-major intrinsic matrix ``K`` (no skew)."""
        return (
            (self.fx, 0.0, self.cx),
            (0.0, self.fy, self.cy),
            (0.0, 0.0, 1.0),
        )

    @property
    def pixel_units(self) -> str:
        return "pixels"

    @property
    def optical_frame(self) -> str:
        return "camera_optical"

    @property
    def frame_convention(self) -> str:
        return _FRAME_CONVENTION

    # --- geometry ------------------------------------------------------
    def project(self, point: Sequence[float]) -> tuple[float, float]:
        """Project a camera-frame point (metres) to undistorted pixel coords.

        Distortion is intentionally not applied here: this layer only carries
        calibration data, so callers that need it should use the coefficients.
        """
        if len(point) != 3:
            raise ValueError(f"point must have 3 components, got {len(point)}")
        x, y, z = (_finite(value, "point") for value in point)
        if z <= 0:
            raise ValueError(f"point must have positive depth (+z forward), got z={z}")
        return (self.fx * x / z + self.cx, self.fy * y / z + self.cy)

    def to_dict(self) -> dict[str, Any]:
        """Round-trip to the persisted ChArUco-style JSON layout."""
        return {
            "camera_name": self.camera_name,
            "image_width": self.width,
            "image_height": self.height,
            "camera_matrix": {
                "rows": 3,
                "cols": 3,
                "data": [value for row in self.camera_matrix for value in row],
            },
            "distortion_model": "plumb_bob",
            "distortion_coefficients": {
                "rows": 1,
                "cols": len(self.distortion),
                "data": list(self.distortion),
            },
        }


def _matrix_data(raw: dict[str, Any], key: str) -> list[Any]:
    """Extract a flat numeric list from ``{rows, cols, data}`` or a flat list."""
    value = raw[key]
    if isinstance(value, dict):
        try:
            rows = int(value["rows"])
            cols = int(value["cols"])
            data = value["data"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} must contain rows, cols and data: {exc}") from exc
        if rows < 0 or cols < 0:
            raise ValueError(f"{key} rows/cols must be non-negative")
        if not isinstance(data, list) or len(data) != rows * cols:
            raise ValueError(
                f"{key}.data must hold exactly {rows * cols} values for "
                f"{rows}x{cols}, got {len(data) if isinstance(data, list) else type(data).__name__}"
            )
        return data
    if isinstance(value, list):
        return value
    raise ValueError(f"{key} must be an object with rows/cols/data or a flat list")


def load_intrinsics(path: str | Path) -> CameraIntrinsics:
    """Load and validate intrinsics from a persisted calibration JSON file."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"calibration file not found: {source}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid calibration JSON in {source}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"could not read calibration file {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"calibration JSON root must be an object, got {type(raw).__name__}")

    for key in ("image_width", "image_height", "camera_matrix", "distortion_coefficients"):
        if key not in raw:
            raise ValueError(f"missing required key: {key}")

    matrix = _matrix_data(raw, "camera_matrix")
    if len(matrix) != 9:
        raise ValueError(f"camera_matrix must be 3x3 (9 values), got {len(matrix)}")
    values = [_finite(value, "camera_matrix") for value in matrix]
    fx, skew, cx = values[0], values[1], values[2]
    fy, cy = values[4], values[5]
    if skew != 0.0:
        raise ValueError(f"camera_matrix skew must be 0, got {skew}")
    if values[3] != 0.0 or values[6] != 0.0 or values[7] != 0.0 or values[8] != 1.0:
        raise ValueError(
            "camera_matrix must have last row [0, 0, 1] and zero (1, 0) entry"
        )

    distortion = [_finite(value, "distortion_coefficients") for value in _matrix_data(raw, "distortion_coefficients")]

    camera_name = raw.get("camera_name", source.stem)
    return CameraIntrinsics(
        width=raw["image_width"],
        height=raw["image_height"],
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        distortion=tuple(distortion),
        camera_name=camera_name,
    )
