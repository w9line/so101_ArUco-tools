"""Pure OpenCV RGB ArUco localization provider.

This module turns one RGB frame into a camera-frame pose of the printed
gridboard.  It is deliberately standalone:

* **No MuJoCo, no simulator, no target-object truth.**  The only inputs are the
  image, the gridboard geometry (``GridBoardConfig`` from
  :mod:`robovlm.aruco_gridboard`) and the camera intrinsics.  Nothing here
  reads a scene state or a ground-truth object pose.
* **Fail closed.**  Every failure is reported as a :class:`LocalizationStatus`
  with ``pose is None``; the provider never raises for a bad frame and never
  returns a pose it did not measure.  A pose is only returned when the markers
  were detected, PnP solved, and the reprojection RMS stayed under the
  configured limit.
* **Pure function of its inputs.**  ``localize`` holds no state between calls,
  so it is safe to run per-frame from a capture loop.

Units: board geometry is configured in millimetres and converted to metres
here; ``PoseEstimate.translation`` is metres in the OpenCV camera frame
(``x`` right, ``y`` down, ``z`` forward), ``PoseEstimate.rotation`` is a 3x3
rotation matrix taking board coordinates to camera coordinates.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from .aruco_gridboard import GridBoardConfig
from .camera_calibration import CameraIntrinsics

__all__ = [
    "DEFAULT_MAX_REPROJECTION_ERROR_PX",
    "ArUcoLocalizationProvider",
    "CameraIntrinsics",
    "LocalizationConfigError",
    "LocalizationResult",
    "LocalizationStatus",
    "POSE_FRAME",
    "PoseEstimate",
]

#: Default reprojection RMS limit (pixels).  Above this the pose is rejected:
#: a wrong pose that fits the markers loosely is worse than no pose.
DEFAULT_MAX_REPROJECTION_ERROR_PX = 3.0


class LocalizationConfigError(ValueError):
    """Raised at construction time for invalid intrinsics or thresholds.

    Configuration errors are programmer errors, not per-frame conditions, so
    they raise immediately instead of becoming a per-frame status.
    """


class LocalizationStatus(str, Enum):
    """Structured outcome of one :meth:`ArUcoLocalizationProvider.localize`.

    ``OK`` is the only status that carries a pose.  Every other status is a
    fail-closed result the caller can branch on without parsing text.
    """

    OK = "ok"
    INVALID_FRAME = "invalid_frame"
    NO_MARKERS = "no_markers"
    INSUFFICIENT_MARKERS = "insufficient_markers"
    POSE_FAILED = "pose_failed"
    HIGH_REPROJECTION_ERROR = "high_reprojection_error"


#: The board coordinate frame that :class:`PoseEstimate` reports.
#: ``"marker_grid_origin"``: origin at the top-left corner of the first
#: (top-left) marker, x to the right, y down, z follows the right-handed OpenCV object-point convention, in
#: metres.  This is OpenCV ``GridBoard``'s native object frame; it excludes the
#: printed white margins.  To express the pose in the *sheet* frame (origin at
#: the top-left corner of the printable sheet, margins included) add
#: ``(margin_mm, margin_mm, 0)`` in board coordinates before applying the pose.
POSE_FRAME = "marker_grid_origin"


@dataclass(frozen=True)
class PoseEstimate:
    """Board pose in the camera frame, plus its fit quality.

    ``translation``/``tvec`` are metres in the OpenCV camera frame (x right,
    y down, z forward) and locate the board origin named by :data:`POSE_FRAME`
    (the first marker's top-left corner), **not** the printable sheet origin.
    ``rotation`` maps board coordinates to camera coordinates.
    """

    rotation: np.ndarray  # (3, 3) board -> camera
    translation: np.ndarray  # (3,) metres, camera frame
    rvec: np.ndarray  # (3,) Rodrigues rotation vector
    tvec: np.ndarray  # (3,) metres, camera frame
    reprojection_error_px: float
    inlier_ids: Tuple[int, ...]
    frame: str = POSE_FRAME

    def __post_init__(self) -> None:
        for name in ("rotation", "translation", "rvec", "tvec"):
            value = np.array(getattr(self, name), dtype=np.float64)
            object.__setattr__(self, name, value)
        if self.rotation.shape != (3, 3) or self.translation.shape != (3,):
            raise ValueError("pose rotation must be 3x3 and translation length 3")

    def quaternion(self) -> Tuple[float, float, float, float]:
        """``(w, x, y, z)`` quaternion of the rotation."""
        m = self.rotation
        trace = m[0, 0] + m[1, 1] + m[2, 2]
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        if w < 0.0:  # canonical hemisphere
            w, x, y, z = -w, -x, -y, -z
        return (w, x, y, z)

    def as_dict(self) -> dict:
        return {
            "rotation": [list(map(float, row)) for row in self.rotation],
            "translation": [float(v) for v in self.translation],
            "quaternion": [float(v) for v in self.quaternion()],
            "reprojection_error_px": float(self.reprojection_error_px),
            "inlier_ids": list(self.inlier_ids),
            "frame": self.frame,
        }


@dataclass(frozen=True)
class LocalizationResult:
    """Fail-closed outcome of one localization call.

    ``status`` is the machine-readable verdict; ``reason`` is a short
    operator-facing explanation for non-``OK`` results.  ``detected_ids`` is
    always populated with what was actually seen (possibly empty) so callers
    can log partial detections even when the pose was rejected.
    """

    status: LocalizationStatus
    timestamp: float
    detected_ids: Tuple[int, ...] = ()
    pose: Optional[PoseEstimate] = None
    reprojection_error_px: Optional[float] = None
    confidence: float = 0.0
    reason: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, LocalizationStatus):
            object.__setattr__(self, "status", LocalizationStatus(self.status))
        if self.status is LocalizationStatus.OK and self.pose is None:
            raise ValueError("an OK localization result must carry a pose")
        if self.status is not LocalizationStatus.OK and self.pose is not None:
            raise ValueError("a non-OK localization result must not carry a pose")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be within [0, 1]")
        object.__setattr__(self, "detected_ids", tuple(int(i) for i in self.detected_ids))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def ok(self) -> bool:
        return self.status is LocalizationStatus.OK

    @property
    def marker_count(self) -> int:
        return len(self.detected_ids)

    def as_dict(self) -> dict:
        payload: dict[str, Any] = {
            "status": self.status.value,
            "ok": self.ok,
            "timestamp": float(self.timestamp),
            "detected_ids": list(self.detected_ids),
            "marker_count": self.marker_count,
            "reprojection_error_px": None
            if self.reprojection_error_px is None
            else float(self.reprojection_error_px),
            "confidence": float(self.confidence),
            "reason": self.reason,
            "pose": None if self.pose is None else self.pose.as_dict(),
            "meta": dict(self.meta),
        }
        return payload


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


class ArUcoLocalizationProvider:
    """Detect the gridboard in an RGB frame and estimate its camera-frame pose.

    Parameters
    ----------
    config:
        Gridboard geometry (dictionary, grid, marker size/gap).  Millimetres.
    intrinsics:
        Pinhole intrinsics of the capturing camera.
    max_reprojection_error_px:
        Reject a pose whose reprojection RMS exceeds this many pixels.
    min_markers:
        Minimum detected markers required before attempting PnP.
    detect_params:
        Optional ``cv2.aruco.DetectorParameters`` override; a tuned default
        (adaptive threshold, corner refinement) is used otherwise.
    """

    def __init__(
        self,
        config: GridBoardConfig,
        intrinsics: CameraIntrinsics,
        *,
        max_reprojection_error_px: float = DEFAULT_MAX_REPROJECTION_ERROR_PX,
        min_markers: int = 4,
        detect_params: Any = None,
    ) -> None:
        if not isinstance(config, GridBoardConfig):
            raise LocalizationConfigError(f"config must be a GridBoardConfig, got {type(config).__name__}")
        if not isinstance(intrinsics, CameraIntrinsics):
            raise LocalizationConfigError(
                f"intrinsics must be CameraIntrinsics, got {type(intrinsics).__name__}"
            )
        if not _finite(max_reprojection_error_px) or float(max_reprojection_error_px) <= 0.0:
            raise LocalizationConfigError(
                f"max_reprojection_error_px must be a positive finite number, got {max_reprojection_error_px!r}"
            )
        if not isinstance(min_markers, int) or isinstance(min_markers, bool) or min_markers < 1:
            raise LocalizationConfigError(f"min_markers must be a positive integer, got {min_markers!r}")
        if min_markers > len(config.ids):
            raise LocalizationConfigError(
                f"min_markers {min_markers} exceeds the {len(config.ids)} markers on the board"
            )

        self.config = config
        self.intrinsics = intrinsics
        self.max_reprojection_error_px = float(max_reprojection_error_px)
        self.min_markers = int(min_markers)

        try:
            import cv2
            aruco = cv2.aruco
        except (ImportError, AttributeError) as exc:  # pragma: no cover - env guard
            raise RuntimeError("OpenCV contrib with cv2.aruco is required") from exc
        self._cv2 = cv2
        self._aruco = aruco

        dictionary_id = getattr(aruco, config.dictionary, None)
        if dictionary_id is None or not config.dictionary.startswith("DICT_"):
            raise LocalizationConfigError(f"unknown dictionary: {config.dictionary}")
        self._dictionary = aruco.getPredefinedDictionary(dictionary_id)
        self._board = aruco.GridBoard(
            (config.columns, config.rows),
            config.marker_size_mm,
            config.marker_gap_mm,
            self._dictionary,
            np.array(config.ids, dtype=np.int32),
        )
        if detect_params is not None:
            self._detect_params = detect_params
        else:
            params = aruco.DetectorParameters()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self._detect_params = params
        self._detector = aruco.ArucoDetector(self._dictionary, self._detect_params)
        self._camera_matrix = np.asarray(intrinsics.camera_matrix, dtype=np.float64)
        distortion = tuple(intrinsics.distortion)
        self._dist_coeffs = np.asarray(distortion if distortion else (0.0, 0.0, 0.0, 0.0, 0.0), dtype=np.float64).reshape(1, -1)

    # -- public API ------------------------------------------------------

    def localize(self, image: Any, timestamp: Optional[float] = None) -> LocalizationResult:
        """Localize the board in one BGR frame; never raises for a bad frame."""
        stamp = time.time() if timestamp is None else float(timestamp)

        problem = self._frame_problem(image)
        if problem is not None:
            return self._fail(LocalizationStatus.INVALID_FRAME, stamp, reason=problem)

        gray = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        detected_ids = () if ids is None else tuple(int(i) for i in ids.reshape(-1))

        if not detected_ids:
            return self._fail(
                LocalizationStatus.NO_MARKERS, stamp, reason="no ArUco markers detected in frame"
            )
        if len(detected_ids) < self.min_markers:
            return self._fail(
                LocalizationStatus.INSUFFICIENT_MARKERS,
                stamp,
                detected_ids=detected_ids,
                reason=f"detected {len(detected_ids)} marker(s), need at least {self.min_markers}",
            )

        try:
            object_points, image_points = self._board.matchImagePoints(corners, ids)
            # GridBoard object points are in the configured millimetres; scale to
            # metres so the returned translation is metres.
            object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3) / 1000.0
            image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
            if object_points.shape[0] < 4:
                return self._fail(
                    LocalizationStatus.INSUFFICIENT_MARKERS,
                    stamp,
                    detected_ids=detected_ids,
                    reason=(
                        f"only {object_points.shape[0] // 4} board marker(s) matched, "
                        f"need at least {self.min_markers}"
                    ),
                )
            solved, rvec, tvec = self._cv2.solvePnP(
                object_points,
                image_points,
                self._camera_matrix,
                self._dist_coeffs,
                flags=self._cv2.SOLVEPNP_ITERATIVE,
            )
            if not solved:
                return self._fail(
                    LocalizationStatus.POSE_FAILED,
                    stamp,
                    detected_ids=detected_ids,
                    reason="solvePnP reported no solution",
                )
            projected, _ = self._cv2.projectPoints(
                object_points, rvec, tvec, self._camera_matrix, self._dist_coeffs
            )
            residuals = projected.reshape(-1, 2) - image_points
            rms = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))
        except Exception as exc:  # noqa: BLE001 - OpenCV raises cv2.error on degenerate input
            return self._fail(
                LocalizationStatus.POSE_FAILED,
                stamp,
                detected_ids=detected_ids,
                reason=f"PnP solve failed: {exc}",
            )

        rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return self._fail(
                LocalizationStatus.POSE_FAILED,
                stamp,
                detected_ids=detected_ids,
                reason="PnP produced a non-finite pose",
            )
        if tvec[2] <= 0.0:
            return self._fail(
                LocalizationStatus.POSE_FAILED,
                stamp,
                detected_ids=detected_ids,
                reason=f"board resolved behind the camera (z={tvec[2]:.3f} m)",
            )

        rms = float(rms)
        if not math.isfinite(rms):
            return self._fail(
                LocalizationStatus.POSE_FAILED,
                stamp,
                detected_ids=detected_ids,
                reason="reprojection error was not finite",
            )
        if rms > self.max_reprojection_error_px:
            return self._fail(
                LocalizationStatus.HIGH_REPROJECTION_ERROR,
                stamp,
                detected_ids=detected_ids,
                reprojection_error_px=rms,
                reason=(
                    f"reprojection RMS {rms:.3f}px exceeds limit "
                    f"{self.max_reprojection_error_px:.3f}px"
                ),
            )

        pose = PoseEstimate(
            rotation=self._cv2.Rodrigues(rvec)[0],
            translation=tvec,
            rvec=rvec,
            tvec=tvec,
            reprojection_error_px=rms,
            inlier_ids=detected_ids,
        )
        confidence = self._confidence(rms, len(detected_ids))
        return LocalizationResult(
            status=LocalizationStatus.OK,
            timestamp=stamp,
            detected_ids=detected_ids,
            pose=pose,
            reprojection_error_px=rms,
            confidence=confidence,
            meta={
                "dictionary": self.config.dictionary,
                "board_markers": len(self.config.ids),
                "max_reprojection_error_px": self.max_reprojection_error_px,
                "pose_frame": POSE_FRAME,
                "margin_mm": self.config.margin_mm,
            },
        )

    # -- helpers ---------------------------------------------------------

    def _frame_problem(self, image: Any) -> Optional[str]:
        if image is None:
            return "frame is None"
        if not isinstance(image, np.ndarray):
            return f"frame must be a numpy array, got {type(image).__name__}"
        if image.ndim != 3 or image.shape[2] != 3:
            return f"frame must be an HxWx3 BGR image, got shape {tuple(image.shape)}"
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            return f"frame is empty, shape {tuple(image.shape)}"
        expected = (self.intrinsics.height, self.intrinsics.width)
        if (image.shape[0], image.shape[1]) != expected:
            return (
                f"frame size {image.shape[1]}x{image.shape[0]} does not match "
                f"intrinsics resolution {self.intrinsics.width}x{self.intrinsics.height}"
            )
        if image.dtype != np.uint8:
            return f"frame dtype must be uint8, got {image.dtype}"
        return None

    def _confidence(self, rms: float, marker_count: int) -> float:
        """Heuristic confidence in [0, 1]: fit quality scaled by marker coverage.

        Not a calibrated probability.  A perfect fit with the whole board seen
        approaches 1.0; a loose fit or few markers lowers it.
        """
        fit = 1.0 - min(1.0, rms / self.max_reprojection_error_px)
        coverage = min(1.0, marker_count / float(len(self.config.ids)))
        return float(max(0.0, min(1.0, 0.5 * fit + 0.5 * coverage)))

    def _fail(
        self,
        status: LocalizationStatus,
        timestamp: float,
        *,
        detected_ids: Sequence[int] = (),
        reprojection_error_px: Optional[float] = None,
        reason: str = "",
    ) -> LocalizationResult:
        return LocalizationResult(
            status=status,
            timestamp=timestamp,
            detected_ids=tuple(detected_ids),
            pose=None,
            reprojection_error_px=reprojection_error_px,
            confidence=0.0,
            reason=reason,
        )
