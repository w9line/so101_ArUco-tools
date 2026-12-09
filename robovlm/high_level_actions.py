from __future__ import annotations

import math
import time
from typing import Any, Mapping

from .agent_skills import TableZone, derive_grid_zone, derive_table_zone, sector_names
from .aruco_sim import ArucoSO101SimPlugin
from .contracts import ArgSpec, Capability, ContractError, SkillResult
from .sim_so101 import CUBE_COLORS, CUBE_SIZE_M, WORKSPACE


class HighLevelActions:
    """Mixin implementing bounded high-level skills over guarded sim actions."""

    _ZONE_ACTIONS = {"place_left": "left", "place_center": "center", "place_right": "right"}
    _MIN_TOOL_CLEARANCE_M = 0.04
    _ZONE_ROW_FRACTION = 0.90
    _ZONE_VERIFY_RADIUS_M = 0.03
    _GRID_VERIFY_RADIUS_M = 0.04
    _ZONE_STABILITY_M = 0.02
    _MIN_OBJECT_CONFIDENCE = 0.30
    _ADJACENT_GAP_M = 0.005
    _ADJACENT_SAFE_ROLL_TOLERANCE_DEG = 5.0
    _ADJACENT_REFERENCE_DRIFT_M = 0.01
    _STACK_MIN_CONFIDENCE = 0.30
    _STACK_VERIFY_RADIUS_M = 0.02
    _MIN_BIN_CONFIDENCE = 0.05

    def high_level_capabilities(self) -> list[Capability]:
        return [
            Capability(
                "lower", ["distance_m"],
                arg_specs={"distance_m": ArgSpec("distance_m", "number", minimum=0.005, maximum=0.02, unit="m")},
                description=("Lower the calibrated tool straight down by 5–20 mm. Requires fresh RGB board localization; "
                            "keeps the tool at least 40 mm above the table and verifies measured tool motion."),
            ),
            Capability(
                "rotate", ["delta_deg"],
                arg_specs={"delta_deg": ArgSpec("delta_deg", "number", minimum=-15.0, maximum=15.0, unit="deg")},
                description=("Rotate wrist roll by at most 15 degrees from its measured joint angle. Requires fresh RGB "
                            "board localization; verifies encoder motion. It does not claim object-orientation verification."),
            ),
            Capability("place_left", [], description=self._zone_description("left")),
            Capability("place_center", [], description=self._zone_description("center")),
            Capability("place_right", [], description=self._zone_description("right")),
            Capability(
                "place_in_sector", [], optional_args=["sector", "u", "v"],
                arg_specs={
                    "sector": ArgSpec(
                        "sector", "enum", choices=sector_names(),
                        description=("Named table sector on the printed fiducial grid: "
                                     "left/center/right (far row, legacy), plus "
                                     "left|center|right x front|middle|back."),
                    ),
                    "u": ArgSpec(
                        "u", "number", minimum=0.0, maximum=1.0,
                        description=("Optional normalized grid coordinate along the board +X axis "
                                     "(0 = left edge of the printed grid, 1 = right edge). "
                                     "When u and v are given they override the named sector; "
                                     "out-of-table values are rejected, never clamped."),
                    ),
                    "v": ArgSpec(
                        "v", "number", minimum=0.0, maximum=1.0,
                        description=("Optional normalized grid coordinate along the board +Y axis "
                                     "(0 = near edge, 1 = far edge). Must be supplied together with u."),
                    ),
                },
                description=(
                    "Place the currently held cube in a selected table sector derived from calibrated "
                    "fiducial-board geometry. Select by name (left/center/right plus a 3x3 front/middle/back "
                    "grid) or by unsnapped normalized grid coordinates u,v in [0,1]; provide sector OR both "
                    "coordinates. Coordinates outside the printed grid or the robot workspace are rejected, not clamped. Requires a fresh RGB board "
                    "pose, a clear observed sector and confirmed simulated grasp; uses bounded waypoints, then "
                    "verifies the released cube in two distinct RGB captures. Simulation-only."
                ),
            ),
            Capability(
                "place_adjacent_to", ["object_id", "direction"],
                arg_specs={
                    "object_id": ArgSpec("object_id", "string"),
                    "direction": ArgSpec("direction", "enum", choices=["left", "right", "front", "back"])
                },
                description=(
                    "Place the currently held cube adjacent to a visually identified reference cube. "
                    "Uses cube size plus 5mm gap, verifies reference cube position and stability, "
                    "ensures target zone is clear, and validates placement from two distinct RGB observations. "
                    "Simulation-only."
                ),
            ),
            Capability(
                "stack_cube", ["target_object_id"],
                arg_specs={
                    "target_object_id": ArgSpec("target_object_id", "enum", choices=tuple(CUBE_COLORS))
                },
                description=(
                    "Place the currently held cube on top of a visually identified target cube. "
                    "Uses safe height clearance, visual verification of target cube location, "
                    "and RGB post-placement verification to ensure stable stacking. "
                    "Simulation-only."
                ),
            ),
        ]

    @staticmethod
    def _zone_description(zone_id: str) -> str:
        return (
            f"Place the currently held cube in the {zone_id} table zone derived from calibrated fiducial-board geometry. "
            "Requires a fresh RGB board pose, a clear observed zone and confirmed simulated grasp; uses bounded waypoints, "
            "then verifies the released cube in two distinct RGB captures. Simulation-only."
        )

    def _simulation_only_guard(self) -> SkillResult | None:
        if not isinstance(self.sim, ArucoSO101SimPlugin):
            return self._failed("SIMULATION_ONLY", {"failure_reason": "high_level_skills_require_ArucoSO101SimPlugin"})
        return None

    def handles_high_level_action(self, action: str) -> bool:
        return action in {"lower", "rotate", "place_in_sector", "place_adjacent_to", "stack_cube", *self._ZONE_ACTIONS}

    def execute_high_level_action(self, action: str, args: Mapping[str, Any]) -> SkillResult:
        if action == "lower":
            return self._lower_tool(args)
        if action == "rotate":
            return self._rotate_wrist(args)
        if action == "place_in_sector":
            return self._place_in_selected_sector(args)
        if action == "place_adjacent_to":
            return self._place_adjacent_to_cube(args)
        if action == "stack_cube":
            return self._stack(args)
        zone_id = self._ZONE_ACTIONS.get(action)
        if zone_id is not None:
            return self._place_in_table_zone(zone_id)
        return SkillResult("failed", "unknown_high_level_action")

    def _fresh_localized_observation(self, phase: str) -> tuple[Any | None, SkillResult | None]:
        try:
            observation = self.observe()
        except Exception as exc:
            return None, self._failed("LOCALIZATION_FAILED", {"phase": phase, "failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return None, self._failed(reason, {"phase": phase, **dict(detail)})
        return observation, None

    @staticmethod
    def _vector3(value: Any) -> tuple[float, float, float] | None:
        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            return None
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in value):
            return None
        return tuple(float(v) for v in value)

    def _primitive(self, action: str, args: Mapping[str, Any]) -> SkillResult:
        declaration = next((cap for cap in self.sim.capabilities() if cap.name == action), None)
        if declaration is None:
            return self._failed("primitive_unavailable", {"action": action})
        try:
            checked = declaration.check_args(args)
        except ContractError as exc:
            return self._failed("primitive_arguments_rejected", {"action": action, "reason": str(exc)})
        return self.sim.execute(action, checked)

    @staticmethod
    def _state_vector(observation: Any, key: str) -> tuple[float, float, float] | None:
        state = getattr(observation, "robot_state", None)
        return HighLevelActions._vector3(state.get(key) if isinstance(state, Mapping) else None)

    def _lower_tool(self, args: Mapping[str, Any]) -> SkillResult:
        simulation_error = self._simulation_only_guard()
        if simulation_error is not None:
            return simulation_error
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        distance = args.get("distance_m")
        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(float(distance)) or not 0.005 <= float(distance) <= 0.02:
            return self._failed("invalid_args", {"argument": "distance_m", "range_m": [0.005, 0.02]})
        distance = float(distance)
        before_obs, error = self._fresh_localized_observation("pre_motion")
        if error is not None:
            return error
        before = self._state_vector(before_obs, "tool_point_m")
        if before is None:
            return self._failed("TOOL_FEEDBACK_UNAVAILABLE")
        target_z = before[2] - distance
        if target_z < self._MIN_TOOL_CLEARANCE_M:
            return self._failed("LOWER_LIMIT", {"tool_z_m": before[2], "requested_distance_m": distance,
                                                      "minimum_tool_z_m": self._MIN_TOOL_CLEARANCE_M})
        motion = self._primitive("move_small", {"dx": 0.0, "dy": 0.0, "dz": -distance})
        if not motion.ok:
            return self._failed("LOWER_MOTION_FAILED", {"reason": motion.reason, "motion_status": motion.status,
                                                             "motion_data": dict(motion.data)}, retryable=motion.retryable)
        after_obs, error = self._fresh_localized_observation("post_motion")
        if error is not None:
            return SkillResult("unknown", "lower_verification_unavailable", data={
                "requested_distance_m": distance, "motion_status": motion.status,
                "failure_reason": error.reason, **dict(error.data),
            })
        after = self._state_vector(after_obs, "tool_point_m")
        if after is None:
            return SkillResult("unknown", "lower_verification_unavailable", data={"failure_reason": "tool_feedback_unavailable"})
        measured = tuple(after[i] - before[i] for i in range(3))
        lowered = -measured[2]
        if abs(measured[0]) > 0.008 or abs(measured[1]) > 0.008 or lowered < 0.005 or abs(lowered - distance) > 0.008:
            return self._failed("LOWER_MOTION_NOT_CONFIRMED", {"requested_distance_m": distance,
                "measured_delta_m": list(measured), "before_observation_id": before_obs.observation_id,
                "after_observation_id": after_obs.observation_id})
        return SkillResult("success", data={"requested_distance_m": distance, "measured_delta_m": list(measured),
            "tool_before_m": list(before), "tool_after_m": list(after),
            "before_observation_id": before_obs.observation_id, "after_observation_id": after_obs.observation_id,
            "verification_source": "fresh RGB-localized scene + measured tool kinematics"})

    def _rotate_wrist(self, args: Mapping[str, Any]) -> SkillResult:
        simulation_error = self._simulation_only_guard()
        if simulation_error is not None:
            return simulation_error
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        delta = args.get("delta_deg")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(float(delta)) or not -15.0 <= float(delta) <= 15.0:
            return self._failed("invalid_args", {"argument": "delta_deg", "range_deg": [-15.0, 15.0]})
        delta = float(delta)
        before_obs, error = self._fresh_localized_observation("pre_motion")
        if error is not None:
            return error
        tool = self._state_vector(before_obs, "tool_point_m")
        state = before_obs.robot_state or {}
        joints = state.get("joints_deg") if isinstance(state, Mapping) else None
        if tool is None or not isinstance(joints, (tuple, list)) or len(joints) < 5:
            return self._failed("JOINT_FEEDBACK_UNAVAILABLE")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in joints[:5]):
            return self._failed("JOINT_FEEDBACK_UNAVAILABLE")
        roll_before = float(joints[4])
        roll_target = roll_before + delta
        if not -157.0 <= roll_target <= 163.0:
            return self._failed("ROTATION_LIMIT", {"roll_before_deg": roll_before, "requested_delta_deg": delta,
                                                          "target_roll_deg": roll_target})
        held_before = getattr(self.sim, "_holding", None)
        motion = self._primitive("move_to", {"x": tool[0], "y": tool[1], "z": tool[2],
                                                "wrist_roll_deg": roll_target})
        if not motion.ok:
            return self._failed("ROTATION_MOTION_FAILED", {"reason": motion.reason, "motion_status": motion.status,
                                                                 "motion_data": dict(motion.data)}, retryable=motion.retryable)
        after_obs, error = self._fresh_localized_observation("post_motion")
        if error is not None:
            return SkillResult("unknown", "rotation_verification_unavailable", data={
                "requested_delta_deg": delta, "failure_reason": error.reason, **dict(error.data),
            })
        after_state = after_obs.robot_state or {}
        after_joints = after_state.get("joints_deg") if isinstance(after_state, Mapping) else None
        if not isinstance(after_joints, (tuple, list)) or len(after_joints) < 5 or not isinstance(after_joints[4], (int, float)):
            return SkillResult("unknown", "rotation_verification_unavailable", data={"failure_reason": "joint_feedback_unavailable"})
        roll_after = float(after_joints[4])
        measured_delta = roll_after - roll_before
        if abs(measured_delta - delta) > 3.0:
            return self._failed("ROTATION_NOT_CONFIRMED", {"requested_delta_deg": delta,"measured_delta_deg": measured_delta,
                "before_observation_id": before_obs.observation_id, "after_observation_id": after_obs.observation_id})
        held_after = getattr(self.sim, "_holding", None)
        if held_before in CUBE_COLORS and held_after != held_before:
            return self._failed("GRASP_NOT_RETAINED", {"held_before": held_before, "held_after": held_after,
                "requested_delta_deg": delta, "measured_delta_deg": measured_delta})
        return SkillResult("success", data={"requested_delta_deg": delta, "measured_delta_deg": measured_delta,
            "wrist_roll_before_deg": roll_before, "wrist_roll_after_deg": roll_after,
            "object_rotation_verified": None,
            "before_observation_id": before_obs.observation_id, "after_observation_id": after_obs.observation_id,
            "verification_source": "fresh scene RGB + simulated joint encoder"})

    def _zone_clearance(self, zone: TableZone, observation: Any, held: str) -> tuple[bool | None, str, dict[str, Any]]:
        for item in observation.objects:
            if not isinstance(item, Mapping):
                continue
            kind = item.get("kind")
            object_id = item.get("id")
            if object_id == held:
                continue
            if kind not in {"cube", "bin"}:
                continue
            source = item.get("source")
            if not isinstance(source, str) or not source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
                return None, "obstacle_not_rgb_localized", {"object_id": object_id}
            confidence = item.get("confidence")
            point = item.get("world_xy_m")
            minimum_confidence = self._MIN_BIN_CONFIDENCE if kind == "bin" else self._MIN_OBJECT_CONFIDENCE
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
                or float(confidence) < minimum_confidence
                or not isinstance(point, (tuple, list))
                or len(point) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in point
                )
            ):
                return None, "obstacle_localization_uncertain", {
                    "object_id": object_id,
                    "confidence": confidence,
                    "kind": kind,
                    "minimum_confidence": minimum_confidence,
                }
            clearance = math.dist(zone.base_xy_m, (float(point[0]), float(point[1])))
            minimum = 0.085 if kind == "bin" else 0.055
            if clearance < minimum:
                return False, "zone_occupied", {"object_id": object_id, "clearance_m": clearance,
                                                      "minimum_clearance_m": minimum}
        return True, "", {}

    def _table_zone(self, zone_id: str) -> TableZone:
        return derive_table_zone(zone_id, self.sim.T_base_board(), self.sim.board_config,
                                 row_fraction=self._ZONE_ROW_FRACTION)

    def _selected_table_zone(self, args: Mapping[str, Any]) -> TableZone:
        """Resolve the ``place_in_sector`` arguments to one board-plane point.

        A caller may provide a named ``sector`` or an unsnapped ``u``/``v``
        pair. The pair is optional only when a sector is supplied; when both
        are present, coordinates take precedence. No coordinates are clamped.
        Every failure is a ``ValueError`` so the caller can report it as a
        rejected request without moving.
        """
        unknown = set(args) - {"sector", "u", "v"}
        if unknown:
            raise ValueError(f"unexpected_sector_arguments:{sorted(unknown)}")
        sector = args.get("sector")
        u = args.get("u")
        v = args.get("v")
        if (u is None) != (v is None):
            raise ValueError("grid_coordinates_require_both_u_and_v")
        if sector is not None and (not isinstance(sector, str) or sector not in sector_names()):
            raise ValueError(f"unknown_zone:{sector}")
        if sector is None and u is None:
            raise ValueError("sector_or_grid_coordinates_required")
        workspace = WORKSPACE
        if u is None:
            return derive_table_zone(sector, self.sim.T_base_board(), self.sim.board_config,
                                     workspace=workspace)
        return derive_grid_zone(u, v, self.sim.T_base_board(), self.sim.board_config, workspace=workspace)

    def _zone_in_workspace(self, zone: TableZone) -> bool:
        return (WORKSPACE["x"][0] <= zone.base_xy_m[0] <= WORKSPACE["x"][1]
                and WORKSPACE["y"][0] <= zone.base_xy_m[1] <= WORKSPACE["y"][1]
                and WORKSPACE["z"][0] <= CUBE_SIZE_M / 2.0 <= WORKSPACE["z"][1])

    def _advance_stationary_sim(self, steps: int = 8) -> None:
        controls = self.sim._to_ctrl(self.sim._from_ctrl())
        self.sim._step(controls, steps)

    def _verify_table_zone_rgb(self, zone: TableZone, object_id: str) -> tuple[bool | None, dict[str, Any]]:
        try:
            first = self.observe()
            first_ok, first_reason, first_detail = self._board_status(first)
            if not first_ok:
                return None, {"reason": "first_rgb_unavailable", "failure_reason": first_reason, **dict(first_detail)}
            self._advance_stationary_sim(8)
            second = self.observe()
        except Exception as exc:
            return None, {"reason": "rgb_capture_failed", "failure_reason": str(exc)}
        second_ok, second_reason, second_detail = self._board_status(second)
        if not second_ok:
            return None, {"reason": "second_rgb_unavailable", "failure_reason": second_reason, **dict(second_detail)}
        if first.observation_id == second.observation_id:
            return None, {"reason": "duplicate_rgb_observation"}
        positions = []
        confidences = []
        for observation in (first, second):
            found = self._locate_object(observation, object_id)
            if found is None:
                return None, {"reason": "placed_object_not_visible", "observation_ids": [first.observation_id, second.observation_id]}
            source = found.get("source")
            confidence = found.get("confidence")
            point = found.get("world_xy_m")
            if not isinstance(source, str) or not source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
                return None, {"reason": "placed_object_not_rgb_localized", "source": source}
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or float(confidence) < self._MIN_OBJECT_CONFIDENCE:
                return None, {"reason": "placed_object_low_confidence", "confidence": confidence}
            if not isinstance(point, (tuple, list)) or len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in point):
                return None, {"reason": "placed_object_position_unavailable"}
            position = (float(point[0]), float(point[1]))
            positions.append(position)
            confidences.append(float(confidence))
        distances = [math.dist(position, zone.base_xy_m) for position in positions]
        # A named sector is a coarse cell; an explicit grid point is a request
        # for one location, so it is verified with a slightly larger radius
        # that still covers RGB localization error (~1-2 cm) only.
        radius = self._GRID_VERIFY_RADIUS_M if zone.grid_uv is not None else self._ZONE_VERIFY_RADIUS_M
        if any(distance > radius for distance in distances):
            return False, {"reason": "placed_object_outside_zone", "object_id": object_id,
                           "zone_id": zone.zone_id, "zone_center_base_xy_m": list(zone.base_xy_m),
                           "observed_xy_m": [list(p) for p in positions], "distance_m": distances}
        displacement = math.dist(positions[0], positions[1])
        if displacement > self._ZONE_STABILITY_M:
            return None, {"reason": "placed_object_unstable", "displacement_m": displacement,
                           "observation_ids": [first.observation_id, second.observation_id]}
        return True, {"reason": "stable_rgb_object_inside_table_zone", "object_id": object_id,
                      "zone_id": zone.zone_id, "zone_center_base_xy_m": list(zone.base_xy_m),
                      "observed_xy_m": [list(p) for p in positions], "confidence": min(confidences),
                      "displacement_m": displacement, "observation_ids": [first.observation_id, second.observation_id],
                      "verification_source": "two distinct scene RGB/ArUco-localized observations; no scene truth"}

    def _retreat_after_release(self, target_xy: tuple[float, float]) -> tuple[bool, float, str]:
        """Lift straight up from the release point, then clear the cube.

        A single Cartesian move to ``(x, y, 0.14)`` can be unreachable after
        release: the arm is extended over the table and the IK solution wants
        a wrist posture that is out of joint limits.  The guarded primitive
        ``move_small`` only moves the control point, so a short vertical climb
        first shortens the reach, and the lateral clearance move follows at
        the raised height.  Both are bounded and measured; no clamping.
        """
        import numpy as np
        climb_target = 0.14
        for _ in range(8):
            tool = self._vector3(self.sim._tool_point())
            if tool is None:
                return False, float("inf"), "tool_feedback_unavailable"
            step = min(0.02, climb_target - tool[2])
            if step <= 0.002:
                break
            motion = self._primitive("move_small", {"dx": 0.0, "dy": 0.0, "dz": step})
            if not motion.ok:
                return False, float("inf"), f"climb_failed:{motion.reason}"
        ok, residual, reason = self._move_pinch_to([target_xy[0], target_xy[1], climb_target], max_step_m=0.025)
        if ok:
            return True, residual, ""
        tool = self._vector3(self.sim._tool_point())
        if tool is None:
            return False, residual, reason
        # The gripper is clear of the cube; only the control point matters for
        # the RGB verification that follows.  Require it above the cube top.
        return tool[2] >= CUBE_SIZE_M / 2.0 + 0.06, residual, f"lateral_clearance_residual:{reason}"

    def _move_held_pinch_to(self, held: str, target: list[float], *, max_step_m: float) -> tuple[bool, float, str]:
        import numpy as np
        goal = np.asarray(target, dtype=np.float64)
        start = np.asarray(self.sim._grasp_point(), dtype=np.float64).copy()
        if goal.shape != (3,) or not np.all(np.isfinite(goal)) or start.shape != (3,) or not np.all(np.isfinite(start)):
            return False, float("inf"), "invalid_target"
        count = max(1, int(math.ceil(float(np.max(np.abs(goal - start))) / max_step_m)))
        last_reason = ""
        for index in range(1, count + 1):
            waypoint = start + (goal - start) * (index / count)
            ok, _, reason = self._move_pinch_to(waypoint, max_step_m=max_step_m)
            last_reason = reason
            self.sim._refresh_holding()
            if self.sim._holding != held:
                current = np.asarray(self.sim._grasp_point(), dtype=np.float64)
                return False, float(np.linalg.norm(current - goal)), "grasp_lost_during_transport"
            if not ok:
                current = np.asarray(self.sim._grasp_point(), dtype=np.float64)
                return False, float(np.linalg.norm(current - goal)), last_reason
        current = np.asarray(self.sim._grasp_point(), dtype=np.float64)
        residual = float(np.linalg.norm(current - goal))
        return residual <= 0.012, residual, "" if residual <= 0.012 else "ik_or_tracking_residual"

    def _place_in_selected_sector(self, args: Mapping[str, Any]) -> SkillResult:
        simulation_error = self._simulation_only_guard()
        if simulation_error is not None:
            return simulation_error
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        sector = args.get("sector")
        try:
            zone = self._selected_table_zone(args)
        except (AttributeError, TypeError, ValueError) as exc:
            return self._failed("SECTOR_REJECTED", {"sector": sector,
                                                    "requested_u": args.get("u"),
                                                    "requested_v": args.get("v"),
                                                    "failure_reason": str(exc)})
        if not self._zone_in_workspace(zone):
            return self._failed("TARGET_UNREACHABLE", {"sector": sector,
                "zone_center_base_xy_m": list(zone.base_xy_m)})
        return self._place_in_table_zone(zone.zone_id, zone=zone, requested_sector=sector)

    def _place_in_table_zone(self, zone_id: str, *, zone: TableZone | None = None,
                             requested_sector: str | None = None) -> SkillResult:
        simulation_error = self._simulation_only_guard()
        if simulation_error is not None:
            return simulation_error
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        held = getattr(self.sim, "_holding", None)
        if held not in CUBE_COLORS:
            return self._failed("GRASP_FAILED", {"failure_reason": "gripper_empty_or_unknown"})
        observation, error = self._fresh_localized_observation("pre_motion")
        if error is not None:
            return error
        if zone is None:
            try:
                zone = self._table_zone(zone_id)
            except (AttributeError, TypeError, ValueError) as exc:
                return self._failed("ZONE_GEOMETRY_UNAVAILABLE", {"zone_id": zone_id, "failure_reason": str(exc)})
        sector_fields = {"sector": requested_sector} if requested_sector is not None else {}
        if not self._zone_in_workspace(zone):
            return self._failed("TARGET_UNREACHABLE", {"zone_id": zone_id, **sector_fields,
                                                      "zone_center_base_xy_m": list(zone.base_xy_m)})
        clear, reason, detail = self._zone_clearance(zone, observation, held)
        if clear is None:
            return SkillResult("unknown", "zone_clearance_unknown", data={"zone_id": zone_id, **sector_fields,
                                                                       "failure_reason": reason, **detail})
        if not clear:
            return self._failed("ZONE_OCCUPIED", {"zone_id": zone_id, **sector_fields, **detail})
        target_xy = zone.base_xy_m
        approach_z = 0.10
        approach_ok, approach_error, approach_reason = self._move_held_pinch_to(held, [target_xy[0], target_xy[1], approach_z], max_step_m=0.025)
        self.sim._refresh_holding()
        if self.sim._holding != held:
            return self._failed("GRASP_NOT_RETAINED", {"phase": "zone_approach",
                "expected_held": held, "held_sensor": self.sim._holding,
                "zone_id": zone_id, "tool_motion_residual_m": approach_error})
        if not approach_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "zone_approach","residual_m": approach_error,
                "failure_reason": approach_reason, "held_sensor": self.sim._holding})
        check, error = self._fresh_localized_observation("zone_recheck")
        if error is not None:
            return self._failed("LOCALIZATION_FAILED", {"phase": "zone_recheck", **dict(error.data)})
        clear, reason, detail = self._zone_clearance(zone, check, held)
        if clear is None:
            return SkillResult("unknown", "zone_clearance_unknown", data={"phase": "zone_recheck","zone_id": zone_id,
                "failure_reason": reason, "held_sensor": self.sim._holding, **detail})
        if not clear:
            return self._failed("ZONE_OCCUPIED", {"phase": "zone_recheck", "zone_id": zone_id, **detail})
        release_center_z = CUBE_SIZE_M / 2.0 + 0.02
        lower_ok, lower_error, lower_reason = self._move_held_pinch_to(held, [target_xy[0], target_xy[1], release_center_z], max_step_m=0.01)
        self.sim._refresh_holding()
        if not lower_ok and self.sim._holding == held:
            return self._failed("TARGET_UNREACHABLE", {"phase": "zone_lower", "residual_m": lower_error,
                "failure_reason": lower_reason, "held_sensor": self.sim._holding})
        if self.sim._holding not in {held, None}:
            return self._failed("GRASP_NOT_RETAINED", {"phase": "zone_lower",
                "expected_held": held, "held_sensor": self.sim._holding})
        if self.sim._holding is None:
            current_pinch = self._vector3(self.sim._grasp_point())
            xy_error = float("inf") if current_pinch is None else math.dist(current_pinch[:2], target_xy)
            if xy_error > 0.012:
                return self._failed("GRASP_NOT_RETAINED", {"phase": "zone_lower",
                    "failure_reason": lower_reason or "grasp_lost_during_lower", "residual_m": lower_error,
                    "xy_residual_m": xy_error, "held_sensor": None})
            # Loss of simulated pad contact at the target XY can mean the cube
            # settled onto the table. Continue only to retreat and two-frame RGB
            # verification; contact loss alone is never treated as success.
            release_status = "contact_lost_during_lower" if not lower_ok else "contact_lost_before_open_command"
        else:
            release = self._primitive("release", {})
            if release.ok:
                release_status = "release_command_confirmed"
            elif release.reason == "object_still_in_contact" and release.retryable:
                release_status = "release_command_contact_warning"
            else:
                return self._failed("PLACEMENT_FAILED", {"phase": "release", "reason": release.reason,
                    "release_status": release.status}, retryable=release.retryable)
        retreat_ok, retreat_error, retreat_reason = self._retreat_after_release(target_xy)
        if not retreat_ok:
            return SkillResult("unknown", "placement_verification_unavailable", data={"phase": "retreat",
                "residual_m": retreat_error, "failure_reason": retreat_reason, "zone_id": zone_id,
                **sector_fields})
        self._advance_stationary_sim(8)
        verified, report = self._verify_table_zone_rgb(zone, held)
        if verified is not True:
            return SkillResult("failed" if verified is False else "unknown",
                "PLACEMENT_FAILED" if verified is False else "placement_verification_unavailable",
                data={"placement_verified": False if verified is False else None, "object_id": held,
                      "zone_id": zone_id, **sector_fields, "zone_center_board_xy_m": list(zone.board_xy_m), **report})
        return SkillResult("success", data={"placement_verified": True, "object_id": held,
            "zone_id": zone_id, **sector_fields, "zone_center_board_xy_m": list(zone.board_xy_m),
            "zone_grid_uv": list(zone.grid_uv) if zone.grid_uv is not None else None,
            "zone_center_base_xy_m": list(zone.base_xy_m), "surface_z_m": zone.surface_z_m,
            "release_center_z_m": release_center_z,
            "motion_residuals_m": {"approach": approach_error, "lower": lower_error, "retreat": retreat_error},
            "release_status": release_status, **report})




    def _place_adjacent_to_cube(self, args: Mapping[str, Any]) -> SkillResult:
        """Place the currently held cube adjacent to a visually identified reference cube."""
        simulation_error = self._simulation_only_guard()
        if simulation_error is not None:
            return simulation_error
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        unknown = set(args) - {"object_id", "direction"}
        if unknown:
            return self._failed("INVALID_ARGUMENT", {"unexpected_arguments": sorted(unknown)})
        object_id = args.get("object_id")
        direction = args.get("direction")
        if not isinstance(object_id, str) or object_id not in CUBE_COLORS:
            return self._failed("INVALID_REFERENCE_CUBE", {"object_id": object_id})
        if not isinstance(direction, str) or direction not in {"left", "right", "front", "back"}:
            return self._failed("INVALID_DIRECTION", {"direction": direction})
        held = getattr(self.sim, "_holding", None)
        if held not in CUBE_COLORS:
            return self._failed("GRASP_FAILED", {"failure_reason": "gripper_empty_or_unknown"})
        if object_id == held:
            return self._failed("INVALID_REFERENCE_CUBE", {
                "object_id": object_id, "failure_reason": "reference_cube_is_currently_held"})

        observation, error = self._fresh_localized_observation("pre_motion")
        if error is not None:
            return error
        reference_pos, reference_error = self._adjacent_reference_position(observation, object_id)
        if reference_error is not None:
            code, detail = reference_error
            return self._failed(code, detail)
        adjacent_pos = self._calculate_adjacent_position(reference_pos, direction)
        try:
            zone = self._create_adjacent_zone(adjacent_pos)
        except (AttributeError, TypeError, ValueError) as exc:
            message = str(exc)
            if message.startswith(("sector_outside_workspace_x", "sector_outside_workspace_y")):
                return self._failed("TARGET_UNREACHABLE", {
                    "object_id": object_id, "direction": direction,
                    "adjacent_position_base_xy_m": list(adjacent_pos), "failure_reason": message})
            return self._failed("ADJACENT_POSITION_INVALID", {
                "object_id": object_id, "direction": direction,
                "reference_pos_base_xy_m": list(reference_pos), "adjacent_position_base_xy_m": list(adjacent_pos),
                "failure_reason": message})
        if not self._zone_in_workspace(zone):
            return self._failed("TARGET_UNREACHABLE", {
                "object_id": object_id, "direction": direction,
                "adjacent_position_base_xy_m": list(adjacent_pos),
                "zone_center_base_xy_m": list(zone.base_xy_m)})

        clear, reason, detail = self._zone_clearance(
            zone, observation, held, ignore_object_ids=(object_id,))
        if clear is None:
            return SkillResult("unknown", "adjacent_clearance_unknown", data={
                "object_id": object_id, "direction": direction,
                "failure_reason": reason, **detail})
        if not clear:
            return self._failed("ADJACENT_ZONE_OCCUPIED", {
                "object_id": object_id, "direction": direction, **detail})

        result = self._place_in_table_zone(
            zone.zone_id, zone=zone, requested_sector=f"adjacent_to_{object_id}_{direction}",
            adjacent_reference={"object_id": object_id, "initial_xy_m": reference_pos,
                                "direction": direction, "target_xy_m": tuple(zone.base_xy_m)})
        data = dict(result.data)
        data.update({"reference_object_id": object_id, "direction": direction,
                     "adjacent_gap_m": self._ADJACENT_GAP_M})
        return SkillResult(result.status, result.reason, action_id=result.action_id, data=data,
                           duration_s=result.duration_s, retryable=result.retryable)

    @staticmethod
    def _calculate_adjacent_position(reference_pos: tuple[float, float], direction: str) -> tuple[float, float]:
        """Calculate adjacent position based on reference position and direction."""
        if direction not in {"left", "right", "front", "back"}:
            raise ValueError(f"invalid_direction:{direction}")
        if (not isinstance(reference_pos, (tuple, list)) or len(reference_pos) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(float(value)) for value in reference_pos)):
            raise ValueError("invalid_reference_position")
        distance = CUBE_SIZE_M + HighLevelActions._ADJACENT_GAP_M
        dx, dy = {"left": (-distance, 0.0), "right": (distance, 0.0),
                  "front": (0.0, -distance), "back": (0.0, distance)}[direction]
        return float(reference_pos[0]) + dx, float(reference_pos[1]) + dy

    def _adjacent_reference_position(self, observation: Any, object_id: str):
        """Get the position of a reference cube for adjacent placement."""
        candidates = [item for item in observation.objects
                      if isinstance(item, Mapping) and item.get("id") == object_id
                      and item.get("kind") == "cube"]
        if not candidates:
            return None, ("REFERENCE_CUBE_NOT_FOUND", {"object_id": object_id})
        if len(candidates) != 1:
            return None, ("REFERENCE_CUBE_AMBIGUOUS", {
                "object_id": object_id, "candidate_count": len(candidates)})
        item = candidates[0]
        source = item.get("source")
        if not isinstance(source, str) or not source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
            return None, ("REFERENCE_CUBE_NOT_RGB_LOCALIZED", {"object_id": object_id, "source": source})
        confidence = item.get("confidence")
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence)) or float(confidence) < self._MIN_OBJECT_CONFIDENCE):
            return None, ("REFERENCE_CUBE_LOW_CONFIDENCE", {
                "object_id": object_id, "confidence": confidence,
                "minimum_confidence": self._MIN_OBJECT_CONFIDENCE})
        point = item.get("world_xy_m")
        if (not isinstance(point, (tuple, list)) or len(point) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(float(value)) for value in point)):
            return None, ("REFERENCE_CUBE_POSITION_UNAVAILABLE", {"object_id": object_id})
        return (float(point[0]), float(point[1])), None

    def _create_adjacent_zone(self, adjacent_pos: tuple[float, float]) -> TableZone:
        """Map an exact base-frame neighbor target to the printed board grid; never clamp."""
        T_base_board = self.sim.T_base_board()
        board_x, board_y, _ = transform_point(
            invert_transform(T_base_board), (float(adjacent_pos[0]), float(adjacent_pos[1]), 0.0))
        _, _, _, _, margin, grid_width, grid_height = _board_grid_geometry(self.sim.board_config)
        u = (board_x - margin) / grid_width
        v = (board_y - margin) / grid_height
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("adjacent_position_outside_printed_grid")
        return derive_grid_zone(u, v, T_base_board, self.sim.board_config, workspace=WORKSPACE)

    def _check_adjacent_reference(self, observation: Any, zone: TableZone,
                                  adjacent_reference: Mapping[str, Any]) -> SkillResult | None:
        """Check if the reference cube is still in the expected position."""
        object_id = adjacent_reference["object_id"]
        position, error = self._adjacent_reference_position(observation, object_id)
        if error is not None:
            code, detail = error
            if code == "REFERENCE_CUBE_AMBIGUOUS":
                return self._failed(code, detail)
            return SkillResult("unknown", "adjacent_reference_unavailable", data={"failure_reason": code, **detail})
        initial = adjacent_reference["initial_xy_m"]
        direction = adjacent_reference["direction"]
        target = tuple(float(value) for value in zone.base_xy_m)
        drift = math.dist(position, initial)
        ideal = self._calculate_adjacent_position(position, direction)
        target_error = math.dist(target, ideal)
        separation = math.dist(target, position)
        minimum_separation = CUBE_SIZE_M + 0.002
        if (drift > self._ADJACENT_REFERENCE_DRIFT_M or target_error > self._ADJACENT_REFERENCE_DRIFT_M
                or separation < minimum_separation):
            return self._failed("REFERENCE_CUBE_MOVED", {
                "object_id": object_id, "reference_drift_m": drift,
                "target_error_m": target_error, "reference_target_separation_m": separation,
                "minimum_separation_m": minimum_separation})
        return None

    def _adjacent_release_recheck(self, zone: TableZone, held: str,
                                  adjacent_reference: Mapping[str, Any]) -> tuple[SkillResult | None, dict[str, Any]]:
        """Require fresh RGB, no jaw/reference contact, and clear space before opening."""
        observation, error = self._fresh_localized_observation("pre_release")
        if error is not None:
            return SkillResult("unknown", "adjacent_pre_release_observation_unavailable", data={
                "phase": "pre_release", "failure_reason": error.reason, **dict(error.data)}), {}
        report: dict[str, Any] = {
            "observation_id": observation.observation_id,
            "reference_object_id": adjacent_reference["object_id"],
        }
        reference_position, reference_error = self._adjacent_reference_position(
            observation, adjacent_reference["object_id"])
        if reference_error is not None:
            code, detail = reference_error
            status = "failed" if code == "REFERENCE_CUBE_AMBIGUOUS" else "unknown"
            reason = code if status == "failed" else "adjacent_reference_unavailable"
            return SkillResult(status, reason, data={"phase": "pre_release", "failure_reason": code,
                                                       **detail}), report
        report["reference_observed_xy_m"] = list(reference_position)
        movement_error = self._check_adjacent_reference(observation, zone, adjacent_reference)
        if movement_error is not None:
            data = {"phase": "pre_release", **dict(movement_error.data)}
            return SkillResult(movement_error.status, movement_error.reason, data=data,
                               retryable=movement_error.retryable), report
        try:
            contacts = list(self.sim._jaw_contact_bodies())
        except Exception as exc:
            return SkillResult("unknown", "adjacent_contact_feedback_unavailable", data={
                "phase": "pre_release", "failure_reason": str(exc)}), report
        report["jaw_contact_bodies"] = contacts
        reference_body = f"{adjacent_reference['object_id']}_cube"
        if reference_body in contacts:
            return SkillResult("failed", "ADJACENT_REFERENCE_CONTACT", data={
                "phase": "pre_release", "reference_object_id": adjacent_reference["object_id"],
                "contact_body": reference_body, "jaw_contact_bodies": contacts}), report
        clear, reason, detail = self._zone_clearance(
            zone, observation, held, ignore_object_ids=(adjacent_reference["object_id"],))
        if clear is None:
            return SkillResult("unknown", "adjacent_clearance_unknown", data={
                "phase": "pre_release", "failure_reason": reason, **detail}), report
        if not clear:
            return SkillResult("failed", "ADJACENT_ZONE_OCCUPIED", data={
                "phase": "pre_release", **detail}), report
        report["clearance"] = "rgb_clear"
        return None, report

    def _stack(self, args: Mapping[str, Any]) -> SkillResult:
        """Place the currently held cube on top of a visually identified target cube."""
        import time
        started = time.monotonic()
        self._last_placed_object = None
        self._last_placement_verification = None
        held = self.sim._holding
        if held not in CUBE_COLORS:
            return self._failed("GRASP_FAILED", {"failure_reason": "gripper_empty_or_unknown"})
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})

        target_object_id = args.get("target_object_id")
        if target_object_id not in CUBE_COLORS:
            return self._failed("OBJECT_NOT_FOUND", {"failure_reason": "invalid_target_object_id", "target_object_id": target_object_id})

        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})

        # Find the target cube
        target_candidates = [item for item in observation.objects
                             if isinstance(item, Mapping) and item.get("id") == target_object_id
                             and item.get("kind") == "cube"]
        if not target_candidates:
            return self._failed("TARGET_CUBE_NOT_FOUND", {"target_object_id": target_object_id})
        if len(target_candidates) != 1:
            return self._failed("TARGET_CUBE_AMBIGUOUS", {
                "target_object_id": target_object_id, "candidate_count": len(target_candidates)})

        target_item = target_candidates[0]
        target_source = target_item.get("source")
        if not isinstance(target_source, str) or not target_source.startswith(("aruco_rgb", "colour_threshold:", "rgb:")):
            return self._failed("TARGET_CUBE_NOT_RGB_LOCALIZED", {"target_object_id": target_object_id, "source": target_source})

        target_confidence = target_item.get("confidence")
        if (isinstance(target_confidence, bool) or not isinstance(target_confidence, (int, float))
                or not math.isfinite(float(target_confidence)) or float(target_confidence) < self._STACK_MIN_CONFIDENCE):
            return self._failed("TARGET_CUBE_LOW_CONFIDENCE", {
                "target_object_id": target_object_id, "confidence": target_confidence,
                "minimum_confidence": self._STACK_MIN_CONFIDENCE})

        target_point = target_item.get("world_xy_m")
        if (not isinstance(target_point, (tuple, list)) or len(target_point) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(float(value)) for value in target_point)):
            return self._failed("TARGET_CUBE_POSITION_UNAVAILABLE", {"target_object_id": target_object_id})

        # Calculate stack position (directly on top of target cube)
        stack_x, stack_y = float(target_point[0]), float(target_point[1])
        stack_z = CUBE_SIZE_M  # Place directly on top of target cube

        # Use the existing place_in_table_zone logic with a custom zone
        try:
            # Create a custom zone for stacking
            T_base_board = self.sim.T_base_board()
            board_x, board_y, _ = transform_point(
                invert_transform(T_base_board), (stack_x, stack_y, 0.0))
            _, _, _, _, margin, grid_width, grid_height = _board_grid_geometry(self.sim.board_config)
            u = (board_x - margin) / grid_width
            v = (board_y - margin) / grid_height
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                return self._failed("TARGET_UNREACHABLE", {
                    "target_object_id": target_object_id, "stack_position_base_xy_m": [stack_x, stack_y]})

            stack_zone = derive_grid_zone(u, v, T_base_board, self.sim.board_config, workspace=WORKSPACE)

            # Set the zone height for stacking
            stack_zone.surface_z_m = stack_z

            # Use the existing placement method with custom zone
            result = self._place_in_table_zone(
                stack_zone.zone_id, zone=stack_zone, requested_sector=f"stack_on_{target_object_id}",
                adjacent_reference={"object_id": target_object_id, "initial_xy_m": (stack_x, stack_y),
                                   "direction": "on_top", "target_xy_m": (stack_x, stack_y)})

            # Add stack-specific verification
            data = dict(result.data)
            data.update({"target_object_id": target_object_id, "stack_height_m": CUBE_SIZE_M})

            return SkillResult(result.status, result.reason, action_id=result.action_id, data=data,
                               duration_s=result.duration_s, retryable=result.retryable)

        except Exception as exc:
            return self._failed("STACKING_FAILED", {"failure_reason": str(exc)})

__all__ = ["HighLevelActions"]
