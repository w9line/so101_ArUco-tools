"""RGB-only cube-on-cube placement geometry.

This module is the narrow extension that lets the composite ``place`` action
target a *perceived cube* instead of only the green bin.  It contains no
controller and no simulator access:

* :func:`support_top_center` turns a fresh RGB support-cube estimate and the
  known 30 mm cube geometry into the release pose for the upper cube;
* :func:`verify_stack_rgb` checks, from fresh front/wrist RGB only, that the
  released upper cube sits over the support cube and that the jaws are clear.

The support cube is localized on the tabletop plane by the existing colour
detector (``world_xy_m``, ``z_m``).  A cube resting on the table has its centre
at half its edge height, so its top face is one full edge above that plane.
That is known geometry, not scene ground truth.  MuJoCo body poses and contact
forces are never read here; the independent post-action evaluator lives in
:mod:`robovlm.stack_scenarios`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import Observation
from .sim_so101 import CUBE_COLORS, CUBE_SIZE_M

__all__ = [
    "StackGeometryError",
    "StackPlacement",
    "SUPPORT_TOP_Z_M",
    "STACK_RELEASE_CLEARANCE_M",
    "support_top_center",
    "verify_stack_rgb",
]

#: Top face height of a support cube resting on the tabletop (m).
SUPPORT_TOP_Z_M = CUBE_SIZE_M
#: Gripper pinch-point height above the support top face when the upper cube is
#: released.  The upper cube hangs ~3.5 mm below the measured pinch point on
#: this tool; 11 mm leaves ~7.5 mm of drop clearance (measured 0.4 mm contact at
#: release) while staying well inside the 12 mm evaluator XY tolerance.
STACK_RELEASE_CLEARANCE_M = 0.011
#: Minimum front-RGB confidence accepted for a support cube used as a target.
MIN_SUPPORT_CONFIDENCE = 0.10
#: Maximum age of the support estimate at the moment the release pose is built.
MAX_SUPPORT_ESTIMATE_AGE_S = 1.0


class StackGeometryError(ValueError):
    """Raised when a perceived support cube cannot define a safe stack pose."""

    def __init__(self, reason: str, detail: Mapping[str, Any] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = dict(detail or {})


@dataclass(frozen=True)
class StackPlacement:
    """Release pose and RGB evidence for one cube-on-cube placement."""

    support_id: str
    support_xy_m: tuple[float, float]
    support_top_z_m: float
    release_xy_m: tuple[float, float]
    release_z_m: float
    observation_id: str
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "support_id": self.support_id,
            "support_xy_m": list(self.support_xy_m),
            "support_top_z_m": self.support_top_z_m,
            "release_xy_m": list(self.release_xy_m),
            "release_z_m": self.release_z_m,
            "observation_id": self.observation_id,
            "confidence": self.confidence,
            "geometry_source": "rgb_support_cube_estimate + known 30 mm cube edge",
        }


def _support_object(observation: Observation, support_id: str) -> Mapping[str, Any]:
    for item in observation.objects:
        if isinstance(item, Mapping) and item.get("id") == support_id and item.get("kind") == "cube":
            return item
    raise StackGeometryError("support_not_perceived", {"support_id": support_id,
                                                       "observation_id": observation.observation_id})


def support_top_center(
    observation: Observation,
    support_id: str,
    *,
    cube_size_m: float = CUBE_SIZE_M,
    release_clearance_m: float = STACK_RELEASE_CLEARANCE_M,
    min_confidence: float = MIN_SUPPORT_CONFIDENCE,
    max_estimate_age_s: float = MAX_SUPPORT_ESTIMATE_AGE_S,
    upper_id: str | None = None,
) -> StackPlacement:
    """Build the release pose for stacking the held cube on ``support_id``.

    ``observation`` must be a fresh front-RGB observation whose ``objects``
    include the support cube localized by colour (``source`` starting with
    ``aruco_rgb``/``colour_threshold``/``rgb``).  The support must be resting on
    the tabletop (``z_m`` within a few millimetres of half the cube edge);
    anything else - a support that is already lifted, tilted, or not a cube -
    is rejected rather than guessed.
    """
    if support_id not in CUBE_COLORS:
        raise StackGeometryError("unsupported_support_id", {"support_id": support_id})
    if upper_id is not None and upper_id == support_id:
        raise StackGeometryError("support_is_held_cube", {"support_id": support_id})
    if not (0.0 < cube_size_m <= 0.10) or not (0.0 <= release_clearance_m <= 0.10):
        raise StackGeometryError("invalid_geometry_parameters")
    support = _support_object(observation, support_id)
    source = support.get("source")
    if not isinstance(source, str) or not source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
        raise StackGeometryError("support_not_rgb_localized", {"source": source})
    try:
        xy = tuple(float(v) for v in support["world_xy_m"])
        confidence = float(support.get("confidence", 0.0))
        z = float(support.get("z_m", math.nan))
    except (KeyError, TypeError, ValueError) as exc:
        raise StackGeometryError("support_estimate_malformed") from exc
    if len(xy) != 2 or not all(math.isfinite(v) for v in (*xy, confidence, z)):
        raise StackGeometryError("support_estimate_malformed")
    if confidence < min_confidence:
        raise StackGeometryError("support_pose_uncertain", {"confidence": confidence})
    ages = (observation.robot_state or {}).get("estimate_age_s") or {}
    age = ages.get(support_id)
    if age is not None and (not isinstance(age, (int, float)) or float(age) > max_estimate_age_s):
        raise StackGeometryError("support_estimate_stale", {"estimate_age_s": age})
    # A support cube that has already left the tabletop cannot be stacked on
    # with this constant-height plan; its top face is not where geometry says.
    if abs(z - cube_size_m / 2.0) > 0.008:
        raise StackGeometryError("support_not_on_tabletop", {"support_z_m": z})
    top_z = z + cube_size_m / 2.0
    return StackPlacement(
        support_id=support_id,
        support_xy_m=(xy[0], xy[1]),
        support_top_z_m=top_z,
        release_xy_m=(xy[0], xy[1]),
        release_z_m=top_z + release_clearance_m,
        observation_id=observation.observation_id,
        confidence=confidence,
    )


def _rgb_xy(observation: Observation, object_id: str) -> tuple[tuple[float, float], float] | None:
    for item in observation.objects:
        if not isinstance(item, Mapping) or item.get("id") != object_id:
            continue
        source = item.get("source")
        if not isinstance(source, str) or not source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
            return None
        try:
            xy = tuple(float(v) for v in item["world_xy_m"])
            confidence = float(item.get("confidence", 0.0))
        except (KeyError, TypeError, ValueError):
            return None
        if len(xy) != 2 or not all(math.isfinite(v) for v in (*xy, confidence)):
            return None
        return (xy[0], xy[1]), confidence
    return None


def _wrist_jaw_clear(observation: Observation) -> bool | None:
    jaw = (observation.robot_state or {}).get("jaw")
    if not isinstance(jaw, Mapping):
        return None
    aperture = jaw.get("aperture_mm")
    if not isinstance(aperture, (int, float)) or not math.isfinite(float(aperture)):
        return None
    return float(aperture) >= 40.0


def verify_stack_rgb(
    observations: Sequence[Observation],
    *,
    upper_id: str,
    support_id: str,
    placement: StackPlacement,
    xy_tolerance_m: float = 0.012,
    minimum_confidence: float = 0.10,
    max_interframe_displacement_m: float = 0.004,
) -> tuple[bool | None, dict[str, Any]]:
    """Verify a cube-on-cube release from RGB evidence only.

    ``observations`` are fresh front-RGB observations captured after the jaws
    opened.  Success requires, in every frame: the upper cube and the support
    cube both localized, the upper cube's planar centre within
    ``xy_tolerance_m`` of the support's, the upper cube still near the release
    XY, and - when the observation carries jaw feedback - the jaws measurably
    open (clear of the cube).  The vertical gap is not visible from the front
    camera, so it is deliberately not asserted here; the independent
    post-action evaluator checks it in MuJoCo.
    """
    if not observations:
        return None, {"reason": "no_verification_frames"}
    if upper_id not in CUBE_COLORS or support_id not in CUBE_COLORS or upper_id == support_id:
        return False, {"reason": "invalid_stack_ids"}
    samples: list[dict[str, Any]] = []
    for observation in observations:
        upper = _rgb_xy(observation, upper_id)
        support = _rgb_xy(observation, support_id)
        if upper is None or support is None:
            return None, {"reason": "stack_cubes_not_both_visible",
                          "observation_id": observation.observation_id,
                          "upper_seen": upper is not None, "support_seen": support is not None}
        if upper[1] < minimum_confidence or support[1] < minimum_confidence:
            return None, {"reason": "low_rgb_confidence", "upper_confidence": upper[1],
                          "support_confidence": support[1], "observation_id": observation.observation_id}
        dx = upper[0][0] - support[0][0]
        dy = upper[0][1] - support[0][1]
        offset = math.hypot(dx, dy)
        from_release = math.hypot(upper[0][0] - placement.release_xy_m[0],
                                  upper[0][1] - placement.release_xy_m[1])
        jaws_clear = _wrist_jaw_clear(observation)
        samples.append({
            "observation_id": observation.observation_id,
            "upper_xy_m": list(upper[0]), "support_xy_m": list(support[0]),
            "center_offset_m": offset, "offset_from_release_m": from_release,
            "jaws_clear": jaws_clear,
        })
    if any(sample["center_offset_m"] > xy_tolerance_m for sample in samples):
        return False, {"reason": "upper_not_over_support", "samples": samples}
    if any(sample["offset_from_release_m"] > max_interframe_displacement_m for sample in samples):
        return False, {"reason": "upper_moved_off_release_pose", "samples": samples}
    if any(sample["jaws_clear"] is False for sample in samples):
        return False, {"reason": "jaws_still_on_cube", "samples": samples}
    return True, {
        "reason": "stable_over_support",
        "samples": samples,
        "xy_tolerance_m": xy_tolerance_m,
        "verification_source": "front RGB colour blobs + known cube geometry + jaw feedback; no scene truth",
    }
