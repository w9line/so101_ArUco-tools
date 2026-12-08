"""Fail-closed, RGB-verified placement and release primitive.

This module deliberately depends on a small controller surface rather than a
specific pick/transfer implementation:

* ``controller.execute("move_to", {"x", "y", "z"})`` must use the robot's
  bounded position actuators and report ``SkillResult``;
* ``controller.execute("set_gripper", {"opening_pct": 100.0})`` must physically
  open the gripper and report measured encoder/aperture feedback;
* ``controller.observe()`` must return fresh RGB observations with calibrated
  robot-tool feedback.  Object positions used for verification must be
  explicitly RGB-derived (for example ``source="colour_threshold:scene"``).

Targets may be made from a public calibrated board transform or from a
caller-supplied metric localization derived from a fresh RGB frame.  The coordinate suffix ``world`` means the caller's calibrated robot-base
frame, matching ``PickTarget`` and ``transfer_cube``.  A transfer can end at
``target.release_position_world_m`` and then call ``place_and_release`` on the
same plugin; this module handles only final bounded positioning, opening, and
RGB verification.

This file never reads evaluator state, object poses, simulator qpos/xpos, depth,
masks, or segmentation.  A missing/ambiguous target, failed motion, absent RGB
evidence, or uncertain release never reports success.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from robovlm.aruco_geometry import transform_point, validate_transform
from robovlm.contracts import Frame, Observation, SkillResult

__all__ = [
    "ActionRecord",
    "PlacementEvidence",
    "PlacementResult",
    "PlacementTarget",
    "RGBRegionEstimate",
    "place_and_release",
    "verify_rgb_placement",
]

_MIN_TARGET_CONFIDENCE = 0.75
_MAX_TARGET_ERROR_M = 0.010
_OBJECT_RADIUS_M = 0.015
_MAX_RGB_CONFIDENCE = 1.0


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"target_uncertain:{name}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"target_uncertain:{name}")
    return result


def _vector(value: Sequence[float], size: int, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not hasattr(value, "__len__") or len(value) != size:
        raise ValueError(f"target_uncertain:{name}")
    result = tuple(_finite_number(item, name) for item in value)
    return result


def _unit(vector: Sequence[float], name: str) -> tuple[float, float, float]:
    values = _vector(vector, 3, name)
    norm = math.sqrt(sum(item * item for item in values))
    if norm <= 1e-9:
        raise ValueError(f"target_uncertain:{name}")
    return tuple(item / norm for item in values)  # type: ignore[return-value]


def _confidence(value: Any, name: str) -> float:
    confidence = _finite_number(value, name)
    if not 0.0 <= confidence <= _MAX_RGB_CONFIDENCE:
        raise ValueError(f"target_uncertain:{name}")
    return confidence


def _require_scene_frame(observation: Observation, role: str, now: float, max_age_s: float) -> Frame:
    frame = observation.frames.get(role)
    if not isinstance(frame, Frame) or not frame.is_available:
        raise ValueError("target_uncertain:rgb_frame_unavailable")
    age = now - frame.timestamp
    if age < -0.5 or age > max_age_s:
        raise ValueError("target_uncertain:stale_rgb_localization")
    if not observation.observation_id:
        raise ValueError("target_uncertain:missing_observation_id")
    return frame


@dataclass(frozen=True)
class RGBRegionEstimate:
    """Metric bin-region estimate produced from a particular RGB frame.

    A localizer should populate this from RGB pixels plus public camera
    calibration, with no simulator/evaluator pose. ``center_world_xy_m`` is the
    estimated planar center, not a simulator object or bin pose.
    """

    center_world_xy_m: tuple[float, float]
    surface_z_m: float
    half_extents_m: tuple[float, float]
    confidence: float
    localization_error_m: float
    observation_id: str
    frame_timestamp: float
    frame_role: str = "scene"
    axis_u_world: tuple[float, float, float] = (1.0, 0.0, 0.0)
    axis_v_world: tuple[float, float, float] = (0.0, 1.0, 0.0)
    normal_world: tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class PlacementTarget:
    """A horizontal destination region and an actuator release pose."""

    release_position_world_m: tuple[float, float, float]
    region_center_world_m: tuple[float, float, float]
    axis_u_world: tuple[float, float, float]
    axis_v_world: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    half_extents_m: tuple[float, float]
    release_height_m: float
    confidence: float
    localization_error_m: float
    localized_at: float
    source: str
    calibration_id: str | None = None
    observation_id: str | None = None

    @property
    def release_position_robot_base_m(self) -> tuple[float, float, float]:
        """Alias for transfer controllers; ``world`` is the calibrated base frame."""
        return self.release_position_world_m

    @property
    def region_center_robot_base_m(self) -> tuple[float, float, float]:
        return self.region_center_world_m

    def __post_init__(self) -> None:
        release = _vector(self.release_position_world_m, 3, "release_position")
        center = _vector(self.region_center_world_m, 3, "region_center")
        axis_u = _unit(self.axis_u_world, "region_axis_u")
        axis_v = _unit(self.axis_v_world, "region_axis_v")
        normal = _unit(self.normal_world, "region_normal")
        extents = _positive_half_extents(self.half_extents_m)
        height = _positive_release_height(self.release_height_m)
        confidence = _confidence(self.confidence, "target_confidence")
        error = _nonnegative_error(self.localization_error_m)
        localized_at = _finite_number(self.localized_at, "target_timestamp")
        dot_uv = sum(axis_u[i] * axis_v[i] for i in range(3))
        dot_un = sum(axis_u[i] * normal[i] for i in range(3))
        dot_vn = sum(axis_v[i] * normal[i] for i in range(3))
        expected_release = tuple(center[i] + normal[i] * height for i in range(3))
        if abs(dot_uv) > 1e-5 or abs(dot_un) > 1e-5 or abs(dot_vn) > 1e-5:
            raise ValueError("target_uncertain:invalid_region_frame")
        if normal[2] < 0.98 or abs(axis_u[2]) > 0.05 or abs(axis_v[2]) > 0.05:
            raise ValueError("target_uncertain:board_not_level")
        if math.dist(release, expected_release) > 1e-5:
            raise ValueError("target_uncertain:release_pose_inconsistent")
        if self.source not in {"board_geometry", "rgb_localization"}:
            raise ValueError("target_uncertain:unsupported_target_source")
        if self.source == "board_geometry" and (not isinstance(self.calibration_id, str) or not self.calibration_id.strip()):
            raise ValueError("target_uncertain:missing_calibration_id")
        if self.source == "rgb_localization" and (not isinstance(self.observation_id, str) or not self.observation_id.strip()):
            raise ValueError("target_uncertain:missing_rgb_observation_id")
        object.__setattr__(self, "release_position_world_m", release)
        object.__setattr__(self, "region_center_world_m", center)
        object.__setattr__(self, "axis_u_world", axis_u)
        object.__setattr__(self, "axis_v_world", axis_v)
        object.__setattr__(self, "normal_world", normal)
        object.__setattr__(self, "half_extents_m", extents)
        object.__setattr__(self, "release_height_m", height)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "localization_error_m", error)
        object.__setattr__(self, "localized_at", localized_at)

    @classmethod
    def from_board_region(
        cls,
        *,
        T_world_board: Sequence[Sequence[float]],
        center_board_m: Sequence[float],
        half_extents_m: Sequence[float],
        release_height_m: float,
        calibration_id: str,
        calibration_timestamp: float,
        calibration_confidence: float,
        calibration_error_m: float,
    ) -> "PlacementTarget":
        """Build from the public board coordinate frame and its calibration.

        ``T_world_board`` must come from an external board calibration. This
        factory validates the transform and rejects a board whose target plane
        is not essentially horizontal; it does not attempt to infer transforms
        from simulator state.
        """
        try:
            matrix = validate_transform(T_world_board)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"target_uncertain:invalid_board_transform:{exc}") from exc
        center = _vector(center_board_m, 3, "board_region_center")
        half_extents = _positive_half_extents(half_extents_m)
        height = _positive_release_height(release_height_m)
        confidence = _confidence(calibration_confidence, "calibration_confidence")
        error = _nonnegative_error(calibration_error_m)
        if not isinstance(calibration_id, str) or not calibration_id.strip():
            raise ValueError("target_uncertain:missing_calibration_id")
        timestamp = _finite_number(calibration_timestamp, "calibration_timestamp")
        axes = tuple(tuple(matrix[row][col] for row in range(3)) for col in range(3))
        axis_u, axis_v, normal = (_unit(axis, "board_axis") for axis in axes)
        if normal[2] < 0.98 or abs(axis_u[2]) > 0.05 or abs(axis_v[2]) > 0.05:
            raise ValueError("target_uncertain:board_not_level")
        center_world = transform_point(matrix, center)
        release_world = tuple(center_world[i] + normal[i] * height for i in range(3))
        return cls(
            release_position_world_m=release_world,
            region_center_world_m=center_world,
            axis_u_world=axis_u,
            axis_v_world=axis_v,
            normal_world=normal,
            half_extents_m=half_extents,
            release_height_m=height,
            confidence=confidence,
            localization_error_m=error,
            localized_at=timestamp,
            source="board_geometry",
            calibration_id=calibration_id,
        )

    @classmethod
    def from_rgb_localization(
        cls,
        estimate: RGBRegionEstimate,
        observation: Observation,
        *,
        release_height_m: float,
        max_frame_age_s: float = 2.0,
    ) -> "PlacementTarget":
        """Bind a metric region estimate to the exact fresh scene frame used."""
        if not isinstance(estimate, RGBRegionEstimate):
            raise ValueError("target_uncertain:invalid_rgb_estimate")
        if not isinstance(observation, Observation):
            raise ValueError("target_uncertain:invalid_localization_observation")
        if estimate.frame_role != "scene":
            raise ValueError("target_uncertain:localization_must_use_scene_rgb")
        if estimate.observation_id != observation.observation_id:
            raise ValueError("target_uncertain:rgb_observation_mismatch")
        frame_stamp = _finite_number(estimate.frame_timestamp, "rgb_frame_timestamp")
        if time.time() - frame_stamp < -0.5 or time.time() - frame_stamp > max_frame_age_s:
            raise ValueError("target_uncertain:stale_rgb_localization")
        frame = _require_scene_frame(observation, estimate.frame_role, time.time(), max_frame_age_s)
        if abs(frame_stamp - frame.timestamp) > 0.050:
            raise ValueError("target_uncertain:rgb_frame_timestamp_mismatch")
        center_xy = _vector(estimate.center_world_xy_m, 2, "rgb_region_center")
        surface_z = _finite_number(estimate.surface_z_m, "rgb_surface_z")
        half_extents = _positive_half_extents(estimate.half_extents_m)
        confidence = _confidence(estimate.confidence, "rgb_localization_confidence")
        error = _nonnegative_error(estimate.localization_error_m)
        height = _positive_release_height(release_height_m)
        center_world = (center_xy[0], center_xy[1], surface_z)
        axis_u = _unit(estimate.axis_u_world, "rgb_region_axis_u")
        axis_v = _unit(estimate.axis_v_world, "rgb_region_axis_v")
        normal = _unit(estimate.normal_world, "rgb_region_normal")
        release_world = tuple(center_world[i] + normal[i] * height for i in range(3))
        return cls(
            release_position_world_m=release_world,
            region_center_world_m=center_world,
            axis_u_world=axis_u,
            axis_v_world=axis_v,
            normal_world=normal,
            half_extents_m=half_extents,
            release_height_m=height,
            confidence=confidence,
            localization_error_m=error,
            localized_at=frame.timestamp,
            source="rgb_localization",
            observation_id=observation.observation_id,
        )


def _positive_half_extents(value: Sequence[float]) -> tuple[float, float]:
    extents = _vector(value, 2, "region_half_extents")
    if any(item <= 0.0 for item in extents):
        raise ValueError("target_uncertain:region_half_extents")
    return extents[0], extents[1]


def _positive_release_height(value: Any) -> float:
    height = _finite_number(value, "release_height")
    if not 0.01 <= height <= 0.20:
        raise ValueError("target_uncertain:release_height_out_of_range")
    return height


def _nonnegative_error(value: Any) -> float:
    error = _finite_number(value, "localization_error")
    if error < 0.0:
        raise ValueError("target_uncertain:localization_error")
    return error


def _target_uncertainty_reason(target: PlacementTarget, now: float, max_target_age_s: float) -> str | None:
    if target.source not in {"board_geometry", "rgb_localization"}:
        return "target_uncertain:unsupported_target_source"
    if target.confidence < _MIN_TARGET_CONFIDENCE:
        return "target_uncertain:calibration_confidence" if target.source == "board_geometry" else "target_uncertain:rgb_localization_confidence"
    if target.localization_error_m > _MAX_TARGET_ERROR_M:
        return "target_uncertain:localization_error"
    if now - target.localized_at < -0.5 or now - target.localized_at > max_target_age_s:
        return "target_uncertain:stale_target"
    if any(extent <= _OBJECT_RADIUS_M + target.localization_error_m for extent in target.half_extents_m):
        return "target_uncertain:region_too_small_for_object"
    return None


@dataclass(frozen=True)
class ActionRecord:
    """Auditable command and measured result returned by the adapter."""

    action: str
    arguments: Mapping[str, Any]
    status: str
    reason: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class PlacementEvidence:
    """Conservative result of a post-release RGB check."""

    confirmed: bool | None
    reason: str
    source: str
    observation_ids: tuple[str, ...]
    estimated_world_xy_m: tuple[float, float] | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class PlacementResult:
    """Complete outcome; failed results retain the exact motion and release log."""

    status: str
    reason: str
    target_source: str
    target_pose_world_m: tuple[float, float, float]
    commands: tuple[ActionRecord, ...]
    verification: PlacementEvidence | None = None


def _tool_point(observation: Observation) -> tuple[float, float, float] | None:
    state = observation.robot_state
    if not isinstance(state, Mapping):
        return None
    try:
        return _vector(state.get("tool_point_m"), 3, "tool_point")  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _validate_controller_observation(
    observation: Any,
    *,
    now: float,
    max_frame_age_s: float,
    require_calibrated: bool,
    after_timestamp: float | None = None,
) -> tuple[tuple[float, float, float] | None, str | None]:
    if not isinstance(observation, Observation):
        return None, "invalid_observation"
    frame = observation.frames.get("scene")
    if not isinstance(frame, Frame) or not frame.is_available:
        return None, "scene_rgb_unavailable"
    age = now - frame.timestamp
    if age < -0.5 or age > max_frame_age_s:
        return None, "stale_scene_rgb"
    if after_timestamp is not None and frame.timestamp <= after_timestamp:
        return None, "scene_rgb_not_fresh_after_action"
    if require_calibrated:
        if not isinstance(observation.robot_state, Mapping) or observation.robot_state.get("calibrated") is not True:
            return None, "not_calibrated"
    tool = _tool_point(observation)
    if tool is None:
        return None, "tool_feedback_unavailable"
    return tool, None


_PRIVILEGED_RESULT_KEYS = {
    "holding",
    "contacts",
    "jaw_contacts",
    "oracle",
    "oracle_used",
    "qpos",
    "xpos",
    "xquat",
    "object_pose",
    "held_width_mm",
}


def _sanitized_result_data(value: Any) -> Any:
    """Retain action feedback but never forward object/oracle state downstream."""
    if isinstance(value, Mapping):
        return {
            key: _sanitized_result_data(item)
            for key, item in value.items()
            if not isinstance(key, str)
            or key.lower() not in _PRIVILEGED_RESULT_KEYS
            and "oracle" not in key.lower()
            and "object_pose" not in key.lower()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitized_result_data(item) for item in value]
    return value


def _as_action_record(action: str, arguments: Mapping[str, Any], result: Any) -> ActionRecord | None:
    if not isinstance(result, SkillResult):
        return None
    return ActionRecord(
        action=action,
        arguments=dict(arguments),
        status=result.status,
        reason=result.reason,
        data=_sanitized_result_data(result.data),
    )


def _object_position(observation: Observation, object_id: str) -> tuple[tuple[float, float], float, str] | None:
    for item in observation.objects:
        if not isinstance(item, Mapping) or item.get("id") != object_id:
            continue
        source = item.get("source")
        rgb_sources = ("colour_threshold:", "rgb:", "aruco_rgb")
        if not isinstance(source, str) or not source.startswith(rgb_sources):
            return None
        try:
            position = _vector(item.get("world_xy_m"), 2, "object_rgb_position")
            confidence = _confidence(item.get("confidence"), "object_rgb_confidence")
        except (TypeError, ValueError):
            return None
        return (position[0], position[1]), confidence, source
    return None


def _position_inside_target(
    position: Sequence[float], target: PlacementTarget, object_radius_m: float
) -> bool:
    dx = float(position[0]) - target.region_center_world_m[0]
    dy = float(position[1]) - target.region_center_world_m[1]
    u = dx * target.axis_u_world[0] + dy * target.axis_u_world[1]
    v = dx * target.axis_v_world[0] + dy * target.axis_v_world[1]
    margin = object_radius_m + target.localization_error_m
    return abs(u) + margin <= target.half_extents_m[0] and abs(v) + margin <= target.half_extents_m[1]


def verify_rgb_placement(
    observations: Sequence[Observation],
    target: PlacementTarget,
    object_id: str,
    *,
    object_radius_m: float = _OBJECT_RADIUS_M,
    minimum_confidence: float = 0.60,
    max_interframe_displacement_m: float = 0.025,
) -> PlacementEvidence:
    """Confirm a visible object remains inside the target in two RGB captures.

    Perceived positions must be explicitly tagged as RGB-derived. Missing or
    weak detections return ``confirmed=None`` rather than treating occlusion as
    negative evidence. Two distinct captures and a conservative region inset
    reduce single-frame false positives; this remains a vision estimate, not an
evaluator or ground-truth check.
    """
    ids = tuple(obs.observation_id for obs in observations if isinstance(obs, Observation))
    if len(observations) < 2 or len(ids) < 2 or len(set(ids)) != len(ids):
        return PlacementEvidence(None, "insufficient_distinct_rgb_frames", "rgb", ids)
    positions: list[tuple[float, float]] = []
    confidences: list[float] = []
    for observation in observations:
        detection = _object_position(observation, object_id)
        if detection is None:
            return PlacementEvidence(None, "object_not_visible", "rgb", ids)
        position, confidence, _ = detection
        if confidence < minimum_confidence:
            return PlacementEvidence(None, "object_detection_low_confidence", "rgb", ids, position, confidence)
        if not _position_inside_target(position, target, object_radius_m):
            return PlacementEvidence(False, "object_outside_target_region", "rgb", ids, position, confidence)
        positions.append(position)
        confidences.append(confidence)
    displacement = math.dist(positions[0], positions[1])
    if displacement > max_interframe_displacement_m:
        return PlacementEvidence(None, "object_position_unstable", "rgb", ids, positions[-1], min(confidences))
    mean_position = (
        sum(position[0] for position in positions) / len(positions),
        sum(position[1] for position in positions) / len(positions),
    )
    return PlacementEvidence(True, "placement_verified_rgb", "rgb", ids, mean_position, min(confidences))


def _rgb_only_observation(observation: Observation) -> Observation:
    """Strip robot/evaluator metadata before invoking placement verification."""
    frame = observation.frames["scene"]
    rgb_objects: list[dict[str, Any]] = []
    for item in observation.objects:
        if not isinstance(item, Mapping):
            continue
        rgb_objects.append({
            key: item[key]
            for key in ("id", "world_xy_m", "confidence", "source")
            if key in item
        })
    return Observation(
        observation_id=observation.observation_id,
        frames={"scene": frame},
        objects=rgb_objects,
        timestamp=observation.timestamp,
        robot_state=None,
        meta={"placement_verification": "RGB-only"},
    )


def place_and_release(
    controller: Any,
    target: PlacementTarget,
    object_id: str,
    *,
    max_step_m: float = 0.04,
    position_tolerance_m: float = 0.006,
    max_motion_steps: int = 12,
    max_frame_age_s: float = 2.0,
    max_target_age_s: float = 30.0,
    settle_time_s: float = 0.10,
    verification_interval_s: float = 0.08,
    verifier: Callable[[Sequence[Observation], PlacementTarget, str], PlacementEvidence] = verify_rgb_placement,
) -> PlacementResult:
    """Move to a trusted release pose, physically open, and verify via fresh RGB.

    Motion is closed-loop through bounded absolute ``move_to`` actuator calls;
    each next command is based on a new observation's calibrated tool feedback.
    A current gripper-sensor ``holding`` identity is required before motion;
    it is not inferred from a missing RGB detection. The function never invokes
    ``release`` as a teleport/composite action and does not use evaluator/scene
    truth. Every outcome includes exact commands,
    adapter results and a stable machine-readable reason.
    """
    records: list[ActionRecord] = []

    def failed(reason: str, evidence: PlacementEvidence | None = None) -> PlacementResult:
        return PlacementResult("failed", reason, target.source, target.release_position_world_m, tuple(records), evidence)

    if not isinstance(target, PlacementTarget):
        return PlacementResult("failed", "target_uncertain:invalid_target", "unknown", (0.0, 0.0, 0.0), ())
    if not isinstance(object_id, str) or not object_id.strip():
        return failed("invalid_object_id")
    now = time.time()
    uncertainty = _target_uncertainty_reason(target, now, max_target_age_s)
    if uncertainty is not None:
        return failed(uncertainty)
    if isinstance(max_step_m, bool) or not isinstance(max_step_m, (int, float)) or not math.isfinite(max_step_m) or not (0.0 < max_step_m <= 0.05):
        return failed("invalid_motion_limit")
    if (
        isinstance(position_tolerance_m, bool)
        or not isinstance(position_tolerance_m, (int, float))
        or not math.isfinite(position_tolerance_m)
        or position_tolerance_m <= 0.0
        or isinstance(max_motion_steps, bool)
        or not isinstance(max_motion_steps, int)
        or max_motion_steps < 1
    ):
        return failed("invalid_motion_configuration")
    if (
        not math.isfinite(max_frame_age_s)
        or max_frame_age_s <= 0
        or not math.isfinite(max_target_age_s)
        or max_target_age_s <= 0
        or not math.isfinite(settle_time_s)
        or settle_time_s < 0
        or not math.isfinite(verification_interval_s)
        or verification_interval_s < 0
        or not callable(verifier)
    ):
        return failed("invalid_verification_configuration")
    if not callable(getattr(controller, "execute", None)) or not callable(getattr(controller, "observe", None)):
        return failed("controller_interface_missing:execute_or_observe")

    try:
        observation = controller.observe()
    except Exception as exc:  # noqa: BLE001 - report adapter faults, do not release
        return failed(f"observation_failed:{type(exc).__name__}:{exc}")
    current, issue = _validate_controller_observation(
        observation, now=time.time(), max_frame_age_s=max_frame_age_s, require_calibrated=True
    )
    if issue is not None or current is None:
        return failed(f"precondition_failed:{issue or 'tool_feedback_unavailable'}")
    state = observation.robot_state
    if not isinstance(state, Mapping) or state.get("holding") != object_id:
        return failed("precondition_failed:object_not_confirmed_held")

    pose = target.release_position_world_m
    last_observation_id = observation.observation_id
    previous_frame_timestamp = observation.frames["scene"].timestamp
    for _ in range(max_motion_steps):
        delta = tuple(pose[index] - current[index] for index in range(3))
        distance = math.sqrt(sum(value * value for value in delta))
        if distance <= position_tolerance_m:
            break
        step = tuple(max(-max_step_m, min(max_step_m, value)) for value in delta)
        command_pose = tuple(current[index] + step[index] for index in range(3))
        args = {"x": command_pose[0], "y": command_pose[1], "z": command_pose[2]}
        try:
            result = controller.execute("move_to", args)
        except Exception as exc:  # noqa: BLE001
            return failed(f"motion_exception:{type(exc).__name__}:{exc}")
        record = _as_action_record("move_to", args, result)
        if record is None:
            return failed("motion_result_invalid:expected_SkillResult")
        records.append(record)
        if result.status != "success":
            return failed(f"motion_failed:{result.reason}")
        try:
            observation = controller.observe()
        except Exception as exc:  # noqa: BLE001
            return failed(f"motion_feedback_failed:{type(exc).__name__}:{exc}")
        measured, issue = _validate_controller_observation(
            observation,
            now=time.time(),
            max_frame_age_s=max_frame_age_s,
            require_calibrated=True,
            after_timestamp=previous_frame_timestamp,
        )
        if issue is not None or measured is None:
            return failed(f"motion_feedback_failed:{issue or 'tool_feedback_unavailable'}")
        if observation.observation_id == last_observation_id:
            return failed("motion_feedback_failed:duplicate_observation_id")
        actual = tuple(measured[index] - current[index] for index in range(3))
        actual_distance = math.sqrt(sum(value * value for value in actual))
        if max(abs(value) for value in actual) > max_step_m + 0.010:
            return failed("motion_feedback_failed:measurement_discontinuity")
        progress = sum(actual[index] * step[index] for index in range(3))
        if progress <= 1e-6 or actual_distance <= 1e-4:
            return failed("motion_failed:no_measured_progress")
        if actual_distance > math.sqrt(sum(value * value for value in step)) + 0.010:
            return failed("motion_feedback_failed:overshoot")
        current = measured
        last_observation_id = observation.observation_id
        previous_frame_timestamp = observation.frames["scene"].timestamp
    else:
        return failed("motion_failed:max_steps_exhausted")

    residual = math.dist(current, pose)
    if residual > position_tolerance_m:
        return failed(f"release_pose_not_reached:residual_m={residual:.4f}")

    open_args = {"opening_pct": 100.0}
    try:
        result = controller.execute("set_gripper", open_args)
    except Exception as exc:  # noqa: BLE001
        return failed(f"gripper_open_exception:{type(exc).__name__}:{exc}")
    record = _as_action_record("set_gripper", open_args, result)
    if record is None:
        return failed("gripper_open_result_invalid:expected_SkillResult")
    records.append(record)
    if result.status != "success":
        return failed(f"gripper_open_failed:{result.reason}")
    reached = result.data.get("reached_pct")
    aperture = result.data.get("aperture_mm")
    checks: list[bool] = []
    if reached is not None:
        checks.append(
            isinstance(reached, (int, float))
            and not isinstance(reached, bool)
            and math.isfinite(float(reached))
            and float(reached) >= 90.0
        )
    if aperture is not None:
        checks.append(
            isinstance(aperture, (int, float))
            and not isinstance(aperture, bool)
            and math.isfinite(float(aperture))
            and float(aperture) >= 40.0
        )
    if not checks or not all(checks):
        return failed("gripper_open_unconfirmed:missing_or_insufficient_encoder_feedback")

    opened_at = time.time()
    if settle_time_s > 0:
        time.sleep(settle_time_s)
    fresh: list[Observation] = []
    for index in range(2):
        try:
            observation = controller.observe()
        except Exception as exc:  # noqa: BLE001
            return failed(f"verification_observation_failed:{type(exc).__name__}:{exc}")
        _, issue = _validate_controller_observation(
            observation,
            now=time.time(),
            max_frame_age_s=max_frame_age_s,
            require_calibrated=True,
            after_timestamp=opened_at,
        )
        if issue is not None:
            return failed(f"verification_unknown:{issue}")
        if observation.observation_id == last_observation_id or any(
            observation.observation_id == prior.observation_id for prior in fresh
        ):
            return failed("verification_unknown:duplicate_observation_id")
        if fresh and observation.frames["scene"].timestamp <= fresh[-1].frames["scene"].timestamp:
            return failed("verification_unknown:non_increasing_frame_timestamp")
        fresh.append(observation)
        last_observation_id = observation.observation_id
        if index == 0 and verification_interval_s > 0:
            time.sleep(verification_interval_s)

    try:
        evidence = verifier(tuple(_rgb_only_observation(obs) for obs in fresh), target, object_id)
    except Exception as exc:  # noqa: BLE001
        return failed(f"verification_failed:{type(exc).__name__}:{exc}")
    if not isinstance(evidence, PlacementEvidence):
        return failed("verification_failed:invalid_evidence")
    if evidence.source != "rgb" or evidence.observation_ids != tuple(obs.observation_id for obs in fresh):
        return failed("verification_failed:evidence_provenance_mismatch", evidence)
    if evidence.confirmed is not True:
        if evidence.confirmed is False:
            return failed(f"placement_not_verified:{evidence.reason}", evidence)
        return failed(f"verification_unknown:{evidence.reason}", evidence)
    return PlacementResult(
        "success",
        "placement_verified_rgb",
        target.source,
        target.release_position_world_m,
        tuple(records),
        evidence,
    )
