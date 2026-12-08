from __future__ import annotations

import math
import time
from typing import Any, Mapping

from .agent_skills import TableZone, derive_table_zone
from .aruco_sim import ArucoSO101SimPlugin
from .contracts import ArgSpec, Capability, ContractError, SkillResult
from .sim_so101 import CUBE_COLORS, CUBE_SIZE_M, WORKSPACE


class HighLevelActions:
    """Mixin implementing bounded high-level skills over guarded sim actions."""

    _ZONE_ACTIONS = {"place_left": "left", "place_center": "center", "place_right": "right"}
    _MIN_TOOL_CLEARANCE_M = 0.04
    _ZONE_ROW_FRACTION = 0.90
    _ZONE_VERIFY_RADIUS_M = 0.03
    _ZONE_STABILITY_M = 0.02
    _MIN_OBJECT_CONFIDENCE = 0.30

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
        return action in {"lower", "rotate", *self._ZONE_ACTIONS}

    def execute_high_level_action(self, action: str, args: Mapping[str, Any]) -> SkillResult:
        if action == "lower":
            return self._lower_tool(args)
        if action == "rotate":
            return self._rotate_wrist(args)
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
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or float(confidence) < self._MIN_OBJECT_CONFIDENCE or not isinstance(point, (tuple, list)) or len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in point):
                return None, "obstacle_localization_uncertain", {"object_id": object_id, "confidence": confidence}
            clearance = math.dist(zone.base_xy_m, (float(point[0]), float(point[1])))
            minimum = 0.085 if kind == "bin" else 0.055
            if clearance < minimum:
                return False, "zone_occupied", {"object_id": object_id, "clearance_m": clearance,
                                                      "minimum_clearance_m": minimum}
        return True, "", {}

    def _table_zone(self, zone_id: str) -> TableZone:
        return derive_table_zone(zone_id, self.sim.T_base_board(), self.sim.board_config,
                                 row_fraction=self._ZONE_ROW_FRACTION)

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
        if any(distance > self._ZONE_VERIFY_RADIUS_M for distance in distances):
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

    def _place_in_table_zone(self, zone_id: str) -> SkillResult:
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
        try:
            zone = self._table_zone(zone_id)
        except (AttributeError, TypeError, ValueError) as exc:
            return self._failed("ZONE_GEOMETRY_UNAVAILABLE", {"zone_id": zone_id, "failure_reason": str(exc)})
        if not self._zone_in_workspace(zone):
            return self._failed("TARGET_UNREACHABLE", {"zone_id": zone_id,"zone_center_base_xy_m": list(zone.base_xy_m)})
        clear, reason, detail = self._zone_clearance(zone, observation, held)
        if clear is None:
            return SkillResult("unknown", "zone_clearance_unknown", data={"zone_id": zone_id, "failure_reason": reason, **detail})
        if not clear:
            return self._failed("ZONE_OCCUPIED", {"zone_id": zone_id, **detail})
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
        retreat_ok, retreat_error, retreat_reason = self._move_pinch_to([target_xy[0], target_xy[1], 0.14], max_step_m=0.025)
        if not retreat_ok:
            return SkillResult("unknown", "placement_verification_unavailable", data={"phase": "retreat",
                "residual_m": retreat_error, "failure_reason": retreat_reason, "zone_id": zone_id})
        self._advance_stationary_sim(8)
        verified, report = self._verify_table_zone_rgb(zone, held)
        if verified is not True:
            return SkillResult("failed" if verified is False else "unknown",
                "PLACEMENT_FAILED" if verified is False else "placement_verification_unavailable",
                data={"placement_verified": False if verified is False else None, "object_id": held,
                      "zone_id": zone_id, "zone_center_board_xy_m": list(zone.board_xy_m), **report})
        return SkillResult("success", data={"placement_verified": True, "object_id": held,
            "zone_id": zone_id, "zone_center_board_xy_m": list(zone.board_xy_m),
            "zone_center_base_xy_m": list(zone.base_xy_m), "surface_z_m": zone.surface_z_m,
            "release_center_z_m": release_center_z,
            "motion_residuals_m": {"approach": approach_error, "lower": lower_error, "retreat": retreat_error},
            "release_status": release_status, **report})


__all__ = ["HighLevelActions"]
