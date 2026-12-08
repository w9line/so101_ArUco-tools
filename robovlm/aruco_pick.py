"""Bounded RGB-target pick action for the SO101SimPlugin interface.

The caller supplies a recent RGB-derived object centre already expressed in
``robot_base`` metres. This module does not detect, transform, or infer the
target. It drives only the plugin's declared ``move_to`` and ``set_gripper``
actuator APIs, then checks a fresh post-lift observation. It intentionally does
not call ``grip``: in SO101SimPlugin that skill may do a small optional lateral
pinch correction and close the jaw, but it does not perform approach/descent or
lift motion.

Simulation-only: tool/jaw observations and contact/encoder evidence are
provided by the simulator. This is not hardware-safety logic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from robovlm.contracts import SkillResult

__all__ = [
    "MAX_CARTESIAN_STEP_M",
    "MAX_TARGET_AGE_S",
    "PickTarget",
    "pick",
]

# Motion is split into steps smaller than SO101SimPlugin.move_to's 50 mm
# per-axis limit, leaving margin for measurement and float rounding.
MAX_CARTESIAN_STEP_M = 0.035
MAX_STEPS_PER_STAGE = 12
POSITION_TOLERANCE_M = 0.006
MAX_TARGET_AGE_S = 2.0
PREGRASP_HEIGHT_M = 0.075
GRASP_Z_OFFSET_M = 0.005
LIFT_HEIGHT_M = 0.070
MIN_VERIFIED_LIFT_M = 0.050
OPENING_PCT = 50.0
CLOSED_PCT = 0.0
MIN_HELD_WIDTH_MM = 4.0
SUPPORTED_OBJECT_IDS = frozenset(("red", "green", "blue", "yellow"))
WRIST_FLEX_DEG = 85.0
WRIST_ROLL_DEG = -90.0
WORKSPACE = {"x": (0.06, 0.38), "y": (-0.22, 0.22), "z": (0.008, 0.34)}


@dataclass(frozen=True)
class PickTarget:
    """RGB-derived object centre in robot-base coordinates (metres).

    ``object_id`` must match the plugin's object identifier (for the bundled
    SO-101 scene: ``red``, ``green``, ``blue`` or ``yellow``). ``position_m`` is
    the object centre, not the gripper control point. ``age_s`` is the target
    age at action start; targets older than :data:`MAX_TARGET_AGE_S` are
    rejected. ``source`` and ``frame`` are explicit provenance guards.
    """

    object_id: str
    position_m: Sequence[float]
    age_s: float
    frame: str
    source: str


@dataclass(frozen=True)
class _Pose:
    tool: tuple[float, float, float]
    pinch: tuple[float, float, float]


def _vec3(value: Any, name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes, bytearray)) or not hasattr(value, "__len__"):
        raise ValueError(f"{name} must contain three finite numbers")
    if len(value) != 3:
        raise ValueError(f"{name} must contain three finite numbers")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"{name} must contain three finite numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain three finite numbers")
        result.append(number)
    return (result[0], result[1], result[2])


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _result_failure(
    stage: str,
    reason: str,
    *,
    trace: list[dict[str, Any]],
    retryable: bool = False,
    data: Mapping[str, Any] | None = None,
) -> SkillResult:
    details: dict[str, Any] = {"stage": stage, "trace": list(trace)}
    if data:
        details.update(data)
    return SkillResult("failed", reason, data=details, retryable=retryable)


def _observation_pose(observation: Any) -> _Pose:
    state = getattr(observation, "robot_state", None)
    if not isinstance(state, Mapping):
        raise ValueError("observation has no robot_state mapping")
    jaw = state.get("jaw")
    if not isinstance(jaw, Mapping):
        raise ValueError("observation has no measured jaw state")
    return _Pose(
        _vec3(state.get("tool_point_m"), "tool_point_m"),
        _vec3(jaw.get("pinch_point_m"), "jaw.pinch_point_m"),
    )


def _sensor_evidence(observation: Any, object_id: str) -> dict[str, Any] | None:
    """Return measured contact/encoder evidence for the requested cube.

    This reads only the plugin observation: it never looks up an object pose.
    """
    state = getattr(observation, "robot_state", None)
    if not isinstance(state, Mapping):
        return None
    jaw = state.get("jaw")
    if not isinstance(jaw, Mapping):
        return None
    contacts = jaw.get("contacts")
    try:
        aperture_mm = float(jaw.get("aperture_mm"))
        closed_gap_mm = float(jaw.get("closed_gap_mm"))
    except (TypeError, ValueError):
        return None
    if (
        not isinstance(contacts, Sequence)
        or isinstance(contacts, (str, bytes, bytearray))
        or not math.isfinite(aperture_mm)
        or not math.isfinite(closed_gap_mm)
    ):
        return None
    contact_names = [str(name) for name in contacts]
    held_width_mm = max(0.0, aperture_mm - closed_gap_mm)
    if f"{object_id}_cube" not in contact_names or held_width_mm < MIN_HELD_WIDTH_MM:
        return None
    return {
        "jaw_contacts": contact_names,
        "aperture_mm": aperture_mm,
        "closed_gap_mm": closed_gap_mm,
        "held_width_mm": held_width_mm,
        "holding": state.get("holding"),
    }


def _move_pinch_to(
    plugin: Any,
    goal: Sequence[float],
    *,
    stage: str,
    trace: list[dict[str, Any]],
    posture: bool,
    max_steps: int = MAX_STEPS_PER_STAGE,
) -> tuple[SkillResult | None, Any, _Pose | None]:
    """Move the measured pinch point toward a goal with bounded Cartesian steps.

    ``move_to`` controls the tool point, while ``jaw.pinch_point_m`` is the
    grasp-relevant point. The controller measures both after each command and
    advances incrementally; it never assumes their offset is fixed during IK.
    """
    goal_vec = _vec3(goal, "pinch goal")
    observation: Any = None
    no_progress = 0
    for step_index in range(max_steps + 1):
        try:
            observation = plugin.observe()
            pose = _observation_pose(observation)
        except Exception as exc:  # noqa: BLE001 - malformed/lost feedback fails closed
            return SkillResult("failed", f"observation_failed:{type(exc).__name__}"), observation, None
        delta = [goal_vec[i] - pose.pinch[i] for i in range(3)]
        error_before = _distance(goal_vec, pose.pinch)
        if error_before <= POSITION_TOLERANCE_M:
            return None, observation, pose
        if step_index >= max_steps:
            return SkillResult("failed", f"positioning_not_converged:{error_before * 1000:.1f}mm", retryable=True), observation, pose

        bounded = [max(-MAX_CARTESIAN_STEP_M, min(MAX_CARTESIAN_STEP_M, value)) for value in delta]
        target_tool = [pose.tool[i] + bounded[i] for i in range(3)]
        args: dict[str, float] = {"x": target_tool[0], "y": target_tool[1], "z": target_tool[2]}
        if posture:
            args["wrist_flex_deg"] = WRIST_FLEX_DEG
            args["wrist_roll_deg"] = WRIST_ROLL_DEG
        if any(abs(target_tool[i] - pose.tool[i]) > MAX_CARTESIAN_STEP_M + 1e-9 for i in range(3)):
            return SkillResult("failed", "internal_step_limit_exceeded"), observation, pose
        try:
            action_result = plugin.execute("move_to", args)
        except Exception as exc:  # noqa: BLE001 - actuator API failure fails closed
            return SkillResult("failed", f"motion_exception:{type(exc).__name__}"), observation, pose
        trace.append(
            {
                "stage": stage,
                "action": "move_to",
                "step": step_index + 1,
                "tool_target_m": [round(v, 5) for v in target_tool],
                "status": getattr(action_result, "status", "unknown"),
                "reason": getattr(action_result, "reason", ""),
            }
        )
        if not getattr(action_result, "ok", False):
            return action_result, observation, pose
        try:
            after_observation = plugin.observe()
            after_pose = _observation_pose(after_observation)
        except Exception as exc:  # noqa: BLE001 - missing feedback fails closed
            return SkillResult("failed", f"observation_failed:{type(exc).__name__}"), observation, None
        error_after = _distance(goal_vec, after_pose.pinch)
        if error_after >= error_before - 0.0002:
            no_progress += 1
        else:
            no_progress = 0
        if no_progress >= 2:
            return SkillResult("failed", f"no_motion_progress:{error_after * 1000:.1f}mm", retryable=True), after_observation, after_pose
        observation = after_observation
    return SkillResult("failed", "motion_step_budget_exhausted", retryable=True), observation, None


def _validated_target(target: Any) -> tuple[str, tuple[float, float, float]]:
    if not isinstance(target, PickTarget):
        raise ValueError("target must be a PickTarget")
    if not isinstance(target.object_id, str) or not target.object_id.strip():
        raise ValueError("object_id must be a non-empty string")
    if target.frame != "robot_base":
        raise ValueError("target frame must be robot_base")
    if target.source != "rgb":
        raise ValueError("target source must be rgb")
    if target.object_id.strip() not in SUPPORTED_OBJECT_IDS:
        raise ValueError("unsupported_object_id")
    if isinstance(target.age_s, bool) or not isinstance(target.age_s, Real):
        raise ValueError("target age_s must be finite and non-negative")
    age = float(target.age_s)
    if not math.isfinite(age) or age < 0.0:
        raise ValueError("target age_s must be finite and non-negative")
    if age > MAX_TARGET_AGE_S:
        raise ValueError(f"stale_target:{age:.3f}s>{MAX_TARGET_AGE_S:.1f}s")
    position = _vec3(target.position_m, "position_m")
    if not (WORKSPACE["x"][0] <= position[0] <= WORKSPACE["x"][1]):
        raise ValueError("target x is outside the SO101 workspace")
    if not (WORKSPACE["y"][0] <= position[1] <= WORKSPACE["y"][1]):
        raise ValueError("target y is outside the SO101 workspace")
    if not (0.0 <= position[2] <= 0.24):
        raise ValueError("target z must be a supported object-centre height in [0, 0.24] m")
    if position[2] + PREGRASP_HEIGHT_M > WORKSPACE["z"][1]:
        raise ValueError("pregrasp target would exceed the SO101 workspace")
    return target.object_id.strip(), position


def pick(plugin: Any, target: PickTarget) -> SkillResult:
    """Pregrasp, descend, physically close, lift and independently verify.

    Required plugin surface: ``observe()``, ``execute("move_to", args)``,
    ``execute("set_gripper", {"opening_pct": ...})``, and
    ``verify({"kind": "holding", "object_id": id}, observation)``. All
    Cartesian steps are at most 35 mm per axis. The action stops on any motion
    error, missing contact/encoder evidence, or failed fresh post-lift check; it
    never retries a failed command automatically.
    """
    trace: list[dict[str, Any]] = []
    try:
        object_id, object_centre = _validated_target(target)
    except (TypeError, ValueError) as exc:
        return _result_failure("validate_target", str(exc), trace=trace)

    if (
        not callable(getattr(plugin, "observe", None))
        or not callable(getattr(plugin, "execute", None))
        or not callable(getattr(plugin, "verify", None))
    ):
        return _result_failure("validate_plugin", "plugin_missing_required_api", trace=trace)

    try:
        initial = plugin.observe()
        initial_state = getattr(initial, "robot_state", None)
        if not isinstance(initial_state, Mapping) or initial_state.get("calibrated") is not True:
            return _result_failure("precheck", "plugin_not_calibrated", trace=trace, retryable=True)
        if initial_state.get("holding") is not None:
            return _result_failure("precheck", "already_holding", trace=trace)
        _observation_pose(initial)
    except Exception as exc:  # noqa: BLE001 - no motion without valid state
        return _result_failure("precheck", f"observation_failed:{type(exc).__name__}", trace=trace, retryable=True)

    try:
        opened = plugin.execute("set_gripper", {"opening_pct": OPENING_PCT})
    except Exception as exc:  # noqa: BLE001 - actuator API failure fails closed
        return _result_failure("pregrasp", f"gripper_open_exception:{type(exc).__name__}", trace=trace)
    trace.append({"stage": "pregrasp", "action": "set_gripper", "opening_pct": OPENING_PCT, "status": getattr(opened, "status", "unknown")})
    if not getattr(opened, "ok", False):
        return _result_failure("pregrasp", f"gripper_open_failed:{getattr(opened, 'reason', 'unknown')}", trace=trace, retryable=getattr(opened, "retryable", False))

    # Raise to clearance using the current posture, then set the known
    # horizontal-jaw approach posture above the object. This avoids rotating
    # the wrist close to the table when the caller starts low.
    pregrasp = (object_centre[0], object_centre[1], object_centre[2] + PREGRASP_HEIGHT_M)
    try:
        pose = _observation_pose(plugin.observe())
    except Exception as exc:  # noqa: BLE001
        return _result_failure("pregrasp", f"observation_failed:{type(exc).__name__}", trace=trace, retryable=True)
    clearance = (pose.pinch[0], pose.pinch[1], max(pose.pinch[2], pregrasp[2]) + 0.015)
    motion, _, _ = _move_pinch_to(plugin, clearance, stage="pregrasp_clearance", trace=trace, posture=False)
    if motion is not None:
        return _result_failure("pregrasp", f"motion_failed:{motion.reason}", trace=trace, retryable=motion.retryable, data={"motion_reason": motion.reason})

    try:
        pose = _observation_pose(plugin.observe())
        posture_result = plugin.execute(
            "move_to",
            {
                "x": pose.tool[0],
                "y": pose.tool[1],
                "z": pose.tool[2],
                "wrist_flex_deg": WRIST_FLEX_DEG,
                "wrist_roll_deg": WRIST_ROLL_DEG,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result_failure("pregrasp", f"posture_exception:{type(exc).__name__}", trace=trace, retryable=True)
    trace.append({"stage": "pregrasp_posture", "action": "move_to", "status": getattr(posture_result, "status", "unknown"), "wrist_flex_deg": WRIST_FLEX_DEG, "wrist_roll_deg": WRIST_ROLL_DEG})
    if not getattr(posture_result, "ok", False):
        return _result_failure("pregrasp", f"posture_failed:{getattr(posture_result, 'reason', 'unknown')}", trace=trace, retryable=getattr(posture_result, "retryable", False))

    motion, _, _ = _move_pinch_to(plugin, pregrasp, stage="pregrasp", trace=trace, posture=True)
    if motion is not None:
        return _result_failure("pregrasp", f"motion_failed:{motion.reason}", trace=trace, retryable=motion.retryable, data={"motion_reason": motion.reason})

    grasp_point = (object_centre[0], object_centre[1], object_centre[2] + GRASP_Z_OFFSET_M)
    motion, _, _ = _move_pinch_to(plugin, grasp_point, stage="descent", trace=trace, posture=True)
    if motion is not None:
        return _result_failure("descent", f"motion_failed:{motion.reason}", trace=trace, retryable=motion.retryable, data={"motion_reason": motion.reason})

    try:
        close_result = plugin.execute("set_gripper", {"opening_pct": CLOSED_PCT})
    except Exception as exc:  # noqa: BLE001
        return _result_failure("close", f"gripper_close_exception:{type(exc).__name__}", trace=trace)
    trace.append({"stage": "close", "action": "set_gripper", "opening_pct": CLOSED_PCT, "status": getattr(close_result, "status", "unknown")})
    if not getattr(close_result, "ok", False):
        return _result_failure("close", f"gripper_close_failed:{getattr(close_result, 'reason', 'unknown')}", trace=trace, retryable=getattr(close_result, "retryable", False))

    # Do not lift based on close-action success alone. Require a named jaw/cube
    # contact and an encoder-obstructed aperture in both the close response and
    # a newly sampled observation.
    response_data = getattr(close_result, "data", {})
    response_contacts = response_data.get("jaw_contacts", []) if isinstance(response_data, Mapping) else []
    try:
        response_width = float(response_data.get("held_width_mm", 0.0)) if isinstance(response_data, Mapping) else 0.0
    except (TypeError, ValueError):
        response_width = 0.0
    immediate_contact = (
        f"{object_id}_cube" in response_contacts
        if isinstance(response_contacts, Sequence) and not isinstance(response_contacts, (str, bytes, bytearray))
        else False
    )
    if not immediate_contact or not math.isfinite(response_width) or response_width < MIN_HELD_WIDTH_MM:
        return _result_failure("close", "grasp_not_established", trace=trace, data={"close_response": dict(response_data) if isinstance(response_data, Mapping) else {}})
    try:
        closed_observation = plugin.observe()
        closed_evidence = _sensor_evidence(closed_observation, object_id)
        closed_pose = _observation_pose(closed_observation)
    except Exception as exc:  # noqa: BLE001
        return _result_failure("close", f"post_close_observation_failed:{type(exc).__name__}", trace=trace)
    if closed_evidence is None:
        return _result_failure("close", "grasp_not_established", trace=trace, data={"close_response": dict(response_data) if isinstance(response_data, Mapping) else {}})

    lift_goal = (closed_pose.pinch[0], closed_pose.pinch[1], closed_pose.pinch[2] + LIFT_HEIGHT_M)
    motion, _, _ = _move_pinch_to(plugin, lift_goal, stage="lift", trace=trace, posture=True)
    if motion is not None:
        return _result_failure("lift", f"motion_failed:{motion.reason}", trace=trace, retryable=False, data={"motion_reason": motion.reason})

    # This is an independent, fresh sensor sample after lift, not the close
    # result. The plugin verifier is observation-only; explicit jaw contact,
    # encoder obstruction and measured lift are also required here.
    try:
        verification_observation = plugin.observe()
        verification_pose = _observation_pose(verification_observation)
        verification_state = verification_observation.robot_state
        evidence = _sensor_evidence(verification_observation, object_id)
        verifier = getattr(plugin, "verify", None)
        verified = verifier({"kind": "holding", "object_id": object_id}, verification_observation) if callable(verifier) else None
    except Exception as exc:  # noqa: BLE001
        return _result_failure("verify", f"verification_observation_failed:{type(exc).__name__}", trace=trace)
    lift_m = verification_pose.pinch[2] - closed_pose.pinch[2]
    holding = verification_state.get("holding") if isinstance(verification_state, Mapping) else None
    verification = {
        "holding": holding,
        "jaw_contacts": evidence["jaw_contacts"] if evidence else [],
        "aperture_mm": evidence["aperture_mm"] if evidence else None,
        "held_width_mm": evidence["held_width_mm"] if evidence else None,
        "lift_m": round(lift_m, 5),
        "plugin_verify": verified,
        "observation_id": getattr(verification_observation, "observation_id", None),
    }
    if verified is not True or holding != object_id or evidence is None or lift_m < MIN_VERIFIED_LIFT_M:
        return _result_failure("verify", "grasp_verification_failed", trace=trace, data={"verification": verification})
    return SkillResult("success", data={"stage": "verified", "object_id": object_id, "target_position_m": list(object_centre), "verification": verification, "trace": list(trace)})
