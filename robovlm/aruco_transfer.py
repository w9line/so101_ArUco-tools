"""Fail-closed cube transfer using sensor-reported holding, scratch IK, and actuator moves.
Coordinates are metres in robot_base. The known tabletop and box-rim envelope sets clearance;
this is not a general collision checker, and the caller must select a safe destination.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Protocol

from robovlm.contracts import SkillResult
from robovlm.sim_so101 import MAX_STEP_M, WORKSPACE

__all__ = [
    "HeldObjectState", "SO101TransferController", "TransferConfig",
    "TransferController", "choose_clearance_height", "transfer_cube",
]
DEFAULT_CUBE_DIMENSIONS_M = (0.030, 0.030, 0.030)


class TransferController(Protocol):
    def read_state(self) -> Mapping[str, Any]: ...
    def solve_ik(
        self, target_robot_base_m: Sequence[float], joints_deg: Sequence[float]
    ) -> tuple[Sequence[float], float]: ...
    def move_to(self, target_robot_base_m: Sequence[float]) -> Any: ...
    def stop(self) -> None: ...


@dataclass(frozen=True)
class HeldObjectState:
    """Object identity and item geometry only; no world pose is stored.

    The controller must independently confirm the held identity before movement.
    """
    # Identity and known geometry only; never contains a world/object pose.
    object_id: str
    dimensions_m: tuple[float, float, float] = DEFAULT_CUBE_DIMENSIONS_M
    center_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ValueError("object_id must be a non-empty string")
        dimensions = _finite_vector(self.dimensions_m, "dimensions_m")
        if any(value <= 0.0 for value in dimensions):
            raise ValueError("dimensions_m values must be positive")
        offset = _finite_vector(self.center_offset_tool_m, "center_offset_tool_m")
        object.__setattr__(self, "dimensions_m", dimensions)
        object.__setattr__(self, "center_offset_tool_m", offset)

    @property
    def conservative_radius_m(self) -> float:
        half_diagonal = math.sqrt(sum((side / 2.0) ** 2 for side in self.dimensions_m))
        offset_radius = math.sqrt(sum(value * value for value in self.center_offset_tool_m))
        return half_diagonal + offset_radius


@dataclass(frozen=True)
class TransferConfig:
    max_step_m: float = 0.040
    clearance_margin_m: float = 0.020
    table_top_m: float = 0.0
    static_obstacle_top_m: float = 0.035
    ik_tolerance_m: float = 0.005
    reached_tolerance_m: float = 0.010
    max_waypoints: int = 64

    def __post_init__(self) -> None:
        numeric = (self.max_step_m, self.clearance_margin_m, self.table_top_m,
                   self.static_obstacle_top_m, self.ik_tolerance_m, self.reached_tolerance_m)
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in numeric):
            raise ValueError("transfer limits must be finite real numbers")
        if not 0.0 < self.max_step_m <= MAX_STEP_M:
            raise ValueError(f"max_step_m must be in (0, {MAX_STEP_M}] metres")
        if self.clearance_margin_m < 0 or self.ik_tolerance_m < 0 or self.reached_tolerance_m <= 0:
            raise ValueError("margins/tolerances must be non-negative; reached tolerance must be positive")
        if self.static_obstacle_top_m < self.table_top_m:
            raise ValueError("static_obstacle_top_m cannot be below table_top_m")
        if (
            isinstance(self.max_waypoints, bool)
            or not isinstance(self.max_waypoints, int)
            or self.max_waypoints < 1
        ):
            raise ValueError("max_waypoints must be a positive integer")


class SO101TransferController:
    # Adapter for observe(), scratch-data _ik(), bounded execute(move_to), stop().
    def __init__(self, plugin: Any) -> None:
        required = ("observe", "_ik", "_tool_point", "_site_pose", "execute", "stop")
        missing = [name for name in required if not callable(getattr(plugin, name, None))]
        if missing:
            missing_text = ", ".join(missing)
            raise TypeError(f"SO101SimPlugin adapter missing methods: {missing_text}")
        self._plugin = plugin

    def read_state(self) -> Mapping[str, Any]:
        observation = self._plugin.observe()
        state = getattr(observation, "robot_state", None)
        if not isinstance(state, Mapping):
            raise RuntimeError("controller observation has no robot_state mapping")
        return state

    def solve_ik(
        self, target_robot_base_m: Sequence[float], joints_deg: Sequence[float]
    ) -> tuple[Sequence[float], float]:
        tool = self._plugin._tool_point()
        site, _ = self._plugin._site_pose()
        site_target = tuple(float(site[i]) + float(target_robot_base_m[i]) - float(tool[i]) for i in range(3))
        solution, error = self._plugin._ik(site_target, joints_deg)
        return tuple(float(value) for value in solution), float(error)

    def move_to(self, target_robot_base_m: Sequence[float]) -> SkillResult:
        x, y, z = target_robot_base_m
        return self._plugin.execute("move_to", {"x": x, "y": y, "z": z})

    def stop(self) -> None:
        self._plugin.stop()


def choose_clearance_height(start_tool_m: Sequence[float], destination_robot_base_m: Sequence[float],
                            held_object: HeldObjectState, config: TransferConfig = TransferConfig()) -> float:
    start = _finite_vector(start_tool_m, "start_tool_m")
    destination = _finite_vector(destination_robot_base_m, "destination_robot_base_m")
    if not isinstance(held_object, HeldObjectState):
        raise ValueError("held_object must be HeldObjectState")
    obstacle_top = max(config.table_top_m, config.static_obstacle_top_m)
    obstacle_top += held_object.conservative_radius_m + config.clearance_margin_m
    return max(start[2], destination[2], obstacle_top)


def transfer_cube(controller: TransferController, held_object: HeldObjectState,
                  destination_robot_base_m: Sequence[float], *,
                  config: TransferConfig = TransferConfig()) -> SkillResult:
    """Carry to a final tool-point target, preflighting workspace and IK first.

    State is rechecked after each bounded move. Any uncertain execution or
    lost holding claim stops the controller; this function never opens jaws.
    """
    try:
        if not isinstance(held_object, HeldObjectState):
            raise ValueError("held_object must be HeldObjectState")
        destination = _finite_vector(destination_robot_base_m, "destination_robot_base_m")
        state = controller.read_state()
        start = _state_vector(state, "tool_point_m")
        joints = _state_vector(state, "joints_deg", minimum_length=1)
        if state.get("holding") != held_object.object_id:
            return SkillResult(
                "failed", "held_object_not_confirmed",
                data={"expected_object_id": held_object.object_id, "holding": state.get("holding")},
                retryable=False,
            )
        _check_workspace(start)
        clearance_z = choose_clearance_height(start, destination, held_object, config)
        clearance = (start[0], start[1], clearance_z)
        over_destination = (destination[0], destination[1], clearance_z)
        waypoints = _make_waypoints(start, clearance, over_destination, destination, config)
        previous = start
        for point in waypoints:
            _check_workspace(point)
            delta = [point[axis] - previous[axis] for axis in range(3)]
            if max(abs(value) for value in delta) > config.max_step_m + 1e-9:
                raise ValueError("planned waypoint exceeds configured step limit")
            previous = point

        predicted_joints = tuple(joints)
        for index, point in enumerate(waypoints, start=1):
            solution, residual = controller.solve_ik(point, predicted_joints)
            predicted_joints = _finite_vector(
                solution, f"IK solution at waypoint {index}", minimum_length=len(joints)
            )
            if (
                isinstance(residual, bool) or not isinstance(residual, Real)
                or not math.isfinite(residual) or residual < 0
            ):
                return SkillResult("failed", f"ik_invalid_residual:waypoint={index}", retryable=False)
            if residual > config.ik_tolerance_m:
                return SkillResult("failed", f"ik_unreachable:waypoint={index}:residual_m={residual:.6f}",
                                   data={"waypoint_count": len(waypoints),
                                         "clearance_z_m": round(clearance_z, 5)}, retryable=False)
    except Exception as exc:  # noqa: BLE001 - malformed controller state must fail closed
        return SkillResult("failed", f"transfer_preflight_failed:{exc}", retryable=False)

    completed = 0
    for index, point in enumerate(waypoints, start=1):
        try:
            result = controller.move_to(point)
            if getattr(result, "status", None) != "success":
                reason = getattr(result, "reason", "unknown")
                return _stop_failure(controller, f"move_failed:waypoint={index}:{reason}",
                                     {"completed_waypoints": completed, "waypoint_count": len(waypoints)})
            completed += 1
            observed = controller.read_state()
            if observed.get("holding") != held_object.object_id:
                return _stop_failure(controller, f"held_object_lost:waypoint={index}",
                                     {"completed_waypoints": completed, "waypoint_count": len(waypoints)})
            actual_tool = _state_vector(observed, "tool_point_m")
            error = math.sqrt(sum((actual_tool[axis] - point[axis]) ** 2 for axis in range(3)))
            if error > config.reached_tolerance_m:
                return _stop_failure(controller, f"position_error:waypoint={index}:error_m={error:.5f}",
                                     {"completed_waypoints": completed, "waypoint_count": len(waypoints)})
        except Exception as exc:  # noqa: BLE001 - uncertain motion must stop
            return _stop_failure(controller, f"controller_error:waypoint={index}:{type(exc).__name__}:{exc}",
                                 {"completed_waypoints": completed, "waypoint_count": len(waypoints)})

    return SkillResult("success", data={
        "object_id": held_object.object_id, "destination_robot_base_m": list(destination),
        "clearance_z_m": round(clearance_z, 5), "waypoint_count": len(waypoints),
        "completed_waypoints": completed, "holding": held_object.object_id, "release_performed": False,
    })


def _make_waypoints(start: tuple[float, float, float], clearance: tuple[float, float, float],
                    over_destination: tuple[float, float, float], destination: tuple[float, float, float],
                    config: TransferConfig) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    current = start
    for target in (clearance, over_destination, destination):
        count = max(1, math.ceil(max(abs(target[i] - current[i]) for i in range(3)) / config.max_step_m))
        for index in range(1, count + 1):
            fraction = index / count
            point = tuple(current[axis] + (target[axis] - current[axis]) * fraction for axis in range(3))
            if not points or any(abs(point[axis] - points[-1][axis]) > 1e-12 for axis in range(3)):
                points.append(point)
                if len(points) > config.max_waypoints:
                    raise ValueError(f"planned path exceeds max_waypoints={config.max_waypoints}")
        current = target
    return points


def _check_workspace(point: Sequence[float]) -> None:
    for axis, value in zip(("x", "y", "z"), point):
        low, high = WORKSPACE[axis]
        if not low <= value <= high:
            raise ValueError(f"out_of_bounds:{axis}={value:.4f} not in [{low},{high}]")


def _is_vector(value: Any) -> bool:
    return (
        not isinstance(value, (str, bytes, bytearray))
        and hasattr(value, "__len__")
        and hasattr(value, "__iter__")
    )


def _state_vector(state: Mapping[str, Any], key: str, *, minimum_length: int = 3) -> tuple[float, ...]:
    if not isinstance(state, Mapping):
        raise ValueError("controller state must be a mapping")
    value = state.get(key)
    if not _is_vector(value) or len(value) < minimum_length:
        raise ValueError(f"controller state {key!r} must contain at least {minimum_length} numbers")
    converted: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item):
            raise ValueError(f"controller state {key!r} must contain finite real numbers")
        converted.append(float(item))
    return tuple(converted)


def _finite_vector(value: Sequence[float], name: str, *, minimum_length: int = 3) -> tuple[float, ...]:
    if not _is_vector(value) or len(value) != minimum_length:
        raise ValueError(f"{name} must contain exactly {minimum_length} numbers")
    converted: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item):
            raise ValueError(f"{name} must contain finite real numbers")
        converted.append(float(item))
    return tuple(converted)


def _stop_failure(controller: TransferController, reason: str, data: Mapping[str, Any]) -> SkillResult:
    stop_error = None
    try:
        controller.stop()
    except Exception as exc:  # noqa: BLE001 - preserve the original failure
        stop_error = f"{type(exc).__name__}:{exc}"
    payload = dict(data)
    payload["stopped"] = stop_error is None
    if stop_error is not None:
        payload["stop_error"] = stop_error
    return SkillResult("failed", reason, data=payload, retryable=False)
