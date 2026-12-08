"""RGB-only ArUco manipulation actions over the SO-101 MuJoCo adapter.

The front camera pose is estimated from GridBoard corners in RGB. The wrist
camera is treated as a calibrated hand-eye sensor and used only to verify that
a released cube appears inside the projected safe region of a bin localized by
the front RGB pipeline. This module does not read object poses or renderer
buffers.
"""
from __future__ import annotations

import math
from dataclasses import replace
import time
from typing import Any, Mapping, Sequence

from .aruco_sim import ArucoSO101SimPlugin
from .aruco_stack import StackGeometryError, support_top_center, verify_stack_rgb
from .contracts import ArgSpec, Capability, Observation, SkillResult
from .sim_so101 import CUBE_COLORS, CUBE_SIZE_M, WORKSPACE, _THRESHOLDS, _blobs


class ArucoManipulationPlugin:
    """Perception and actuator orchestration for the experimental sim plugin.

    Call ``calibrate`` before motion. All target XY values used for motion come
    from fresh RGB observations and ArUco board pose. Ground-truth evaluators
    remain outside this class.
    """

    def __init__(self, *, root: str, seed: int = 0, board_config_path: str | None = None,
                 image_size: tuple[int, int] = (720, 1280), fps: int = 30,
                 sim: ArucoSO101SimPlugin | None = None):
        self.sim = sim or ArucoSO101SimPlugin(
            root=root, seed=seed, board_config_path=board_config_path,
            image_size=image_size, fps=fps,
        )
        self._stopped = False
        self._calibrated = False
        self._last_observation: Observation | None = None
        self._last_placement_verification: dict[str, Any] | None = None
        self._last_placed_object: str | None = None
        # In a physical adapter this matrix must come from a measured hand-eye
        # calibration file. For simulation, the compiled wrist-camera model is
        # used once at startup as the virtual hand-eye calibration result.
        self._T_ee_wrist = self._derive_sim_wrist_handeye()

    @staticmethod
    def _homogeneous(rotation, translation):
        import numpy as np
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = np.asarray(rotation, dtype=np.float64)
        out[:3, 3] = np.asarray(translation, dtype=np.float64)
        return out

    def _derive_sim_wrist_handeye(self):
        import numpy as np
        ee_pos, ee_rot = self.sim._site_pose()
        T_base_ee = self._homogeneous(ee_rot, ee_pos)
        calibration = self.sim._camera_calibration("wrist")
        R_mj = np.asarray(calibration["cam_rot"], dtype=np.float64)
        # MuJoCo camera axes: +X right, +Y up, -Z forward. OpenCV optical axes:
        # +X right, +Y down, +Z forward.
        R_base_camera = R_mj @ np.diag([1.0, -1.0, -1.0])
        T_base_camera = self._homogeneous(R_base_camera, calibration["cam_pos_m"])
        return np.linalg.inv(T_base_ee) @ T_base_camera

    def capabilities(self) -> list[Capability]:
        base = [
            replace(capability, description=(
                "Calibrate the front-camera/base transform from front RGB ArUco PnP "
                "and the known base-board transform."
            )) if capability.name == "calibrate" else capability
            for capability in self.sim.capabilities()
        ]
        return base + [
            Capability("locate", ["object_id"],
                       arg_specs={"object_id": ArgSpec("object_id", "object_id")},
                       description="Locate a named cube or bin from a fresh front RGB/ArUco observation."),
            Capability("pick", ["object_id"],
                       arg_specs={"object_id": ArgSpec("object_id", "enum", choices=tuple(CUBE_COLORS))},
                       description="Bounded pregrasp, fresh re-localization, physical close, encoder/contact confirmation, lift."),
            Capability("place", ["target_id"],
                       arg_specs={"target_id": ArgSpec("target_id", "enum", choices=("box", *CUBE_COLORS))},
                       description=(
                           "Re-localize the RGB destination, transport while holding, release and verify from RGB. "
                           "target_id is the bin ('box') or a named cube currently localized in front RGB, in which "
                           "case the held cube is released onto that cube's known 30 mm top face.")),
            Capability("verify_placement", [],
                       description="Check placement from a fresh observation and wrist RGB; may return unknown if evidence is unavailable."),
        ]

    def observe(self) -> Observation:
        if self._stopped:
            raise RuntimeError("plugin_stopped")
        self._last_observation = self.sim.observe()
        return self._last_observation

    def reset(self, seed: int | None = None) -> None:
        self.sim.reset(seed)
        self._stopped = False
        self._calibrated = False
        self._last_observation = None
        self._last_placement_verification = None
        self._last_placed_object = None

    def stop(self) -> None:
        self._stopped = True
        self.sim.stop()

    def close(self) -> None:
        self.sim.close()

    @staticmethod
    def _failed(reason: str, data: Mapping[str, Any] | None = None, *, retryable: bool = False) -> SkillResult:
        return SkillResult("failed", reason, data={} if data is None else dict(data), retryable=retryable)

    def _board_status(self, observation: Observation) -> tuple[bool, str, Mapping[str, Any]]:
        state = observation.robot_state or {}
        board = state.get("board")
        if not isinstance(board, Mapping):
            return False, "LOCALIZATION_FAILED", {}
        scene = observation.frames.get("scene")
        if scene is None or not scene.is_available or scene.age() > 1.0:
            return False, "LOCALIZATION_FAILED", {"failure_reason": "front_frame_missing_or_stale"}
        if board.get("status") != "ok":
            return False, "LOCALIZATION_FAILED", {"failure_reason": board.get("failure_reason") or "aruco_pose_invalid"}
        ids = board.get("visible_marker_ids") or []
        if len(ids) < 4:
            return False, "LOCALIZATION_FAILED", {"failure_reason": "too_few_markers", "visible_marker_ids": list(ids)}
        reprojection = board.get("reprojection_error_px")
        if not isinstance(reprojection, (int, float)) or not math.isfinite(float(reprojection)) or float(reprojection) > 3.0:
            return False, "LOCALIZATION_FAILED", {"failure_reason": "reprojection_error", "reprojection_error_px": reprojection}
        return True, "", board

    @staticmethod
    def _normalize_object_id(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        name = value.strip().lower()
        for suffix in ("_cube", " cube", "_block", " block"):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
        return name if name in CUBE_COLORS else None

    def _locate_object(self, observation: Observation, object_id: str) -> Mapping[str, Any] | None:
        normalized = self._normalize_object_id(object_id)
        if normalized is None:
            return next((o for o in observation.objects if o.get("id") == object_id and o.get("kind") == "bin"), None)
        return next((o for o in observation.objects if o.get("id") == normalized and o.get("kind") == "cube"), None)

    def _move_pinch_to(self, target: Sequence[float], *, max_step_m: float = 0.025,
                       max_residual_m: float = 0.012, wrist_flex_deg: float = 85.0) -> tuple[bool, float, str]:
        import numpy as np
        goal = np.asarray(target, dtype=np.float64)
        if goal.shape != (3,) or not np.all(np.isfinite(goal)):
            return False, float("inf"), "invalid_target"
        for index, axis in enumerate(("x", "y", "z")):
            low, high = WORKSPACE[axis]
            if not (low <= float(goal[index]) <= high):
                return False, float("inf"), f"target_out_of_bounds:{axis}"
        if not (0.0 < max_step_m <= 0.05):
            return False, float("inf"), "invalid_step_limit"
        q = self.sim._from_ctrl().copy()
        q[3] = float(wrist_flex_deg)
        start = self.sim._grasp_point().copy()
        waypoint_count = max(1, int(math.ceil(float(np.max(np.abs(goal - start))) / max_step_m)))
        for waypoint_index in range(1, waypoint_count + 1):
            if self._stopped:
                return False, float("inf"), "stopped"
            waypoint = start + (goal - start) * (waypoint_index / waypoint_count)
            for _ in range(10):
                pinch = self.sim._grasp_point().copy()
                delta = waypoint - pinch
                distance = float(np.linalg.norm(delta))
                if distance <= 0.002:
                    break
                step = delta * (min(distance, max_step_m) / distance)
                site_goal = self.sim._tool_point().copy() + step
                # Workspace limits apply to the calibrated pinch point above.
                # The MuJoCo gripperframe/site is intentionally offset from it,
                # so applying the same lower-Z bound to site_goal would reject
                # reachable pad contacts near the table.
                q, _ = self.sim._move_towards(site_goal, q, steps=4)
            residual = float(np.linalg.norm(self.sim._grasp_point() - waypoint))
            if residual > max_residual_m:
                return False, residual, "ik_or_tracking_residual"
        residual = float(np.linalg.norm(self.sim._grasp_point() - goal))
        return residual <= max_residual_m, residual, "" if residual <= max_residual_m else "ik_or_tracking_residual"

    def _calibrate(self) -> SkillResult:
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        ok, reason, board = self._board_status(observation)
        if not ok:
            return self._failed(reason, dict(board))
        self._calibrated = True
        self.sim._calibrated = True
        # T_base_front is derived from the RGB ArUco board pose, never from the
        # simulator front-camera extrinsic.
        import numpy as np
        pose_data = board.get("pose") or {}
        R = np.asarray(pose_data.get("rotation"), dtype=np.float64)
        t = np.asarray(pose_data.get("translation"), dtype=np.float64)
        T_camera_board = self._homogeneous(R, t)
        T_base_front = np.asarray(self.sim.T_base_board(), dtype=np.float64) @ np.linalg.inv(T_camera_board)
        return SkillResult("success", data={
            "calibrated": True, "calibration_source": "front_rgb_aruco_pnp + known_T_base_board",
            "T_base_board": np.asarray(self.sim.T_base_board(), dtype=float).tolist(),
            "T_camera_board": T_camera_board.tolist(), "T_base_front_camera": T_base_front.tolist(),
            "visible_marker_ids": list(board.get("visible_marker_ids", [])),
            "reprojection_error_px": float(board.get("reprojection_error_px", 0.0)),
        })

    def _locate(self, args: Mapping[str, Any]) -> SkillResult:
        object_id = args.get("object_id")
        if not isinstance(object_id, str) or not object_id:
            return self._failed("OBJECT_NOT_FOUND", {"failure_reason": "object_id_required"})
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, dict(detail))
        obj = self._locate_object(observation, object_id)
        if obj is None:
            return self._failed("OBJECT_NOT_FOUND", {"object_id": object_id, "observation_id": observation.observation_id}, retryable=True)
        if float(obj.get("confidence", 0.0)) < 0.10:
            return self._failed("POSE_UNCERTAIN", {"object_id": object_id, "confidence": obj.get("confidence")}, retryable=True)
        return SkillResult("success", data={"observation_id": observation.observation_id, "object": dict(obj)})

    def _pick(self, args: Mapping[str, Any]) -> SkillResult:
        started = time.monotonic()
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        color = self._normalize_object_id(args.get("object_id"))
        if color is None:
            return self._failed("OBJECT_NOT_FOUND", {"failure_reason": "unsupported_object_id"})
        if self.sim._holding is not None:
            return self._failed("GRASP_FAILED", {"failure_reason": "gripper_not_empty", "sensor_object": self.sim._holding})
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, dict(detail))
        target = self._locate_object(observation, color)
        if target is None:
            return self._failed("OBJECT_NOT_FOUND", {"object_id": color, "observation_id": observation.observation_id}, retryable=True)
        if float(target.get("confidence", 0.0)) < 0.10:
            return self._failed("POSE_UNCERTAIN", {"object_id": color, "confidence": target.get("confidence")}, retryable=True)
        xy = [float(v) for v in target["world_xy_m"]]
        opened = self.sim.execute("set_gripper", {"opening_pct": 50.0})
        if not opened.ok:
            return self._failed("GRASP_FAILED", {"phase": "open", "reason": opened.reason})
        pre_z = CUBE_SIZE_M / 2.0 + 0.10
        pre_ok, pre_error, pre_reason = self._move_pinch_to([xy[0], xy[1], pre_z], max_step_m=0.025)
        if not pre_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "pregrasp", "residual_m": pre_error, "failure_reason": pre_reason})
        # Reobserve before descending. If the cube moved or is occluded, do not
        # reuse the first estimate.
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"phase": "pregrasp_reobserve", "failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, {"phase": "pregrasp_reobserve", **dict(detail)})
        refreshed = self._locate_object(observation, color)
        if refreshed is None:
            return self._failed("OBJECT_NOT_FOUND", {"phase": "pregrasp_reobserve", "object_id": color}, retryable=True)
        xy = [float(v) for v in refreshed["world_xy_m"]]
        lateral_ok, lateral_error, lateral_reason = self._move_pinch_to([xy[0], xy[1], pre_z], max_step_m=0.02)
        if not lateral_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "final_alignment", "residual_m": lateral_error, "failure_reason": lateral_reason})
        down_ok, down_error, down_reason = self._move_pinch_to([xy[0], xy[1], CUBE_SIZE_M / 2.0], max_step_m=0.008)
        if not down_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "grasp_approach", "residual_m": down_error, "failure_reason": down_reason})
        closed = self.sim.execute("set_gripper", {"opening_pct": 0.0})
        held_width = float(closed.data.get("held_width_mm", 0.0))
        if not closed.ok or self.sim._holding != color or held_width < 18.0:
            self.sim.execute("set_gripper", {"opening_pct": 50.0})
            self._move_pinch_to([xy[0], xy[1], pre_z], max_step_m=0.02)
            return self._failed("GRASP_FAILED", {
                "object_id": color, "held_width_mm": held_width,
                "jaw_contacts": list(closed.data.get("jaw_contacts", [])),
                "sensor_source": "simulated_pad_contact + gripper_encoder",
            }, retryable=True)
        lift_ok, lift_error, lift_reason = self._move_pinch_to([xy[0], xy[1], 0.12], max_step_m=0.02)
        self.sim._refresh_holding()
        if not lift_ok or self.sim._holding != color:
            return self._failed("GRASP_FAILED", {"phase": "lift_check", "held_width_mm": held_width,
                                                   "lift_residual_m": lift_error, "failure_reason": lift_reason,
                                                   "sensor_source": "simulated_pad_contact + gripper_encoder"}, retryable=True)
        return SkillResult("success", data={
            "grasped": True, "object_id": color, "object_xy_m": xy,
            "held_width_mm": held_width, "approach_residual_m": down_error,
            "sensor_source": "simulated_pad_contact + gripper_encoder; no object pose read",
            "observation_id": observation.observation_id,
        }, duration_s=round(time.monotonic() - started, 4))

    def _current_base_wrist(self):
        import numpy as np
        ee_pos, ee_rot = self.sim._site_pose()
        return self._homogeneous(ee_rot, ee_pos) @ self._T_ee_wrist

    def _project_base_points_to_wrist(self, points_base):
        import cv2
        import numpy as np
        T_base_camera = self._current_base_wrist()
        R_camera_base = T_base_camera[:3, :3].T
        t_camera_base = -R_camera_base @ T_base_camera[:3, 3]
        rvec, _ = cv2.Rodrigues(R_camera_base)
        tvec = t_camera_base.reshape(3, 1)
        intr = self.sim.camera_intrinsics("wrist")
        K = np.asarray([[intr["fx"], 0.0, intr["cx"]],
                        [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        distortion = np.asarray(intr.get("distortion", []), dtype=np.float64).reshape(1, -1) if intr.get("distortion") else None
        points = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
        uv, _ = cv2.projectPoints(points, rvec, tvec, K, distortion)
        camera_points = (R_camera_base @ points.T).T + t_camera_base.reshape(1, 3)
        return uv.reshape(-1, 2), camera_points[:, 2]

    def _wrist_color_centers(self, rgb, color: str):
        import numpy as np
        image = np.asarray(rgb, dtype=np.uint8)
        height, width = image.shape[:2]
        scale = (height * width) / float(240 * 320)
        channels = image.astype(np.int16)
        mask = _THRESHOLDS[color](channels[..., 0], channels[..., 1], channels[..., 2])
        blobs = _blobs(mask, max(80, int(45 * scale)), max(100, int(height * width * 0.45)))
        out = []
        for blob in blobs:
            x0, y0, x1, y1 = blob["bbox"]
            if x0 <= 0 or y0 <= 0 or x1 >= width - 1 or y1 >= height - 1:
                continue
            out.append({"uv": [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
                        "bbox": [int(x0), int(y0), int(x1), int(y1)],
                        "area_px": int(blob["area_px"])})
        return out

    def _verify_placement_rgb(self, color: str, box: Mapping[str, Any]) -> tuple[bool | None, dict[str, Any]]:
        import cv2
        import numpy as np
        center = [float(v) for v in box["world_xy_m"]]
        hx, hy = (float(v) for v in box.get("safe_half_extent_m", [0.03, 0.03]))
        z = CUBE_SIZE_M / 2.0
        world_corners = [[center[0] + dx, center[1] + dy, z]
                         for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        projected, depth = self._project_base_points_to_wrist(world_corners)
        height, width = self.sim.image_size
        if np.any(depth <= 0.0) or np.any(projected[:, 0] < 0) or np.any(projected[:, 0] >= width) or np.any(projected[:, 1] < 0) or np.any(projected[:, 1] >= height):
            return None, {"reason": "projected_safe_region_not_visible"}
        polygon = projected.astype(np.float32)
        samples = []
        for capture_index in range(2):
            rgb = self.sim.render("wrist")
            candidates = self._wrist_color_centers(rgb, color)
            scored = []
            for candidate in candidates:
                margin_px = float(cv2.pointPolygonTest(polygon, tuple(candidate["uv"]), True))
                if margin_px >= 4.0:
                    scored.append((margin_px, candidate))
            if not scored:
                return False, {"reason": "target_color_not_inside_projected_safe_region",
                               "color": color, "wrist_candidates": candidates,
                               "safe_polygon_px": np.round(projected, 1).tolist()}
            margin, chosen = max(scored, key=lambda x: (x[0], x[1]["area_px"]))
            samples.append({"uv": chosen["uv"], "bbox": chosen["bbox"], "area_px": chosen["area_px"], "margin_px": round(margin, 2)})
            if capture_index == 0:
                self.sim._step(self.sim._to_ctrl(self.sim._from_ctrl()), 8)
        displacement = float(np.linalg.norm(np.asarray(samples[1]["uv"]) - np.asarray(samples[0]["uv"])))
        stable = displacement <= 12.0
        return stable, {"reason": "stable_inside_safe_region" if stable else "object_not_stable",
                        "color": color, "safe_polygon_px": np.round(projected, 1).tolist(),
                        "samples": samples, "displacement_px": round(displacement, 2),
                        "verification_source": "wrist_rgb_color_blob + FK/hand-eye projection; no scene truth"}

    def _place(self, args: Mapping[str, Any]) -> SkillResult:
        started = time.monotonic()
        self._last_placed_object = None
        self._last_placement_verification = None
        held = self.sim._holding
        if held not in CUBE_COLORS:
            return self._failed("GRASP_FAILED", {"failure_reason": "gripper_empty_or_unknown"})
        if not self._calibrated:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": "calibrate_first"})
        target_id = args.get("target_id", "box")
        if target_id in CUBE_COLORS:
            if target_id == held:
                return self._failed("OBJECT_NOT_FOUND", {"failure_reason": "destination_is_held_cube", "target_id": target_id})
            return self._place_on_cube(held, target_id, started)
        if target_id != "box":
            return self._failed("OBJECT_NOT_FOUND", {"failure_reason": "unsupported_destination", "target_id": target_id})
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, dict(detail))
        box = self._locate_object(observation, "box")
        if box is None or float(box.get("confidence", 0.0)) < 0.10:
            return self._failed("POSE_UNCERTAIN", {"failure_reason": "bin_rgb_fit_unavailable", "observation_id": observation.observation_id}, retryable=True)
        target_xy = [float(v) for v in box["world_xy_m"]]
        # Carry at a bounded clearance and re-localize the bin before descending.
        carry_ok, carry_error, carry_reason = self._move_pinch_to([target_xy[0], target_xy[1], 0.12], max_step_m=0.025)
        self.sim._refresh_holding()
        if not carry_ok or self.sim._holding != held:
            return self._failed("TARGET_UNREACHABLE", {"phase": "transfer", "residual_m": carry_error,
                                                        "failure_reason": carry_reason, "holding_sensor": self.sim._holding})
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"phase": "destination_reobserve", "failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, {"phase": "destination_reobserve", **dict(detail)})
        box = self._locate_object(observation, "box")
        if box is None:
            return self._failed("POSE_UNCERTAIN", {"failure_reason": "bin_lost_after_transfer", "holding_sensor": held}, retryable=True)
        target_xy = [float(v) for v in box["world_xy_m"]]
        align_ok, align_error, align_reason = self._move_pinch_to([target_xy[0], target_xy[1], 0.12], max_step_m=0.02)
        if not align_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "place_alignment", "residual_m": align_error, "failure_reason": align_reason})
        lower_ok, lower_error, lower_reason = self._move_pinch_to([target_xy[0], target_xy[1], 0.06], max_step_m=0.01)
        if not lower_ok:
            return self._failed("TARGET_UNREACHABLE", {"phase": "place_approach", "residual_m": lower_error, "failure_reason": lower_reason})
        release = self.sim.execute("release", {})
        if not release.ok:
            return self._failed("PLACEMENT_FAILED", {"phase": "release", "reason": release.reason, **dict(release.data)}, retryable=release.retryable)
        # Retreat vertically before using the wrist image; this clears the jaws
        # from the opening and makes the camera check independent of contact.
        retreat_ok, retreat_error, retreat_reason = self._move_pinch_to([target_xy[0], target_xy[1], 0.14], max_step_m=0.02)
        if not retreat_ok:
            return self._failed("PLACEMENT_FAILED", {"phase": "retreat", "residual_m": retreat_error, "failure_reason": retreat_reason})
        self.sim._step(self.sim._to_ctrl(self.sim._from_ctrl()), 20)
        try:
            verification_observation = self.observe()
        except Exception as exc:
            return SkillResult("unknown", "placement_verification_unavailable", data={"failure_reason": str(exc)})
        ok, reason, detail = self._board_status(verification_observation)
        if not ok:
            return SkillResult("unknown", "placement_verification_unavailable", data={"failure_reason": reason, **dict(detail)})
        box = self._locate_object(verification_observation, "box")
        if box is None:
            return SkillResult("unknown", "placement_verification_unavailable", data={"failure_reason": "bin_not_visible_after_release"})
        verified, report = self._verify_placement_rgb(held, box)
        self._last_placed_object = held
        self._last_placement_verification = {"verified": verified, **report}
        if verified is not True:
            return SkillResult("failed" if verified is False else "unknown",
                               "PLACEMENT_FAILED" if verified is False else "placement_verification_unavailable",
                               data={"placement_verified": False if verified is False else None,
                                     "object_id": held, "target_id": target_id, **report},
                               retryable=False)
        return SkillResult("success", data={
            "placement_verified": True, "object_id": held, "target_id": target_id,
            "destination_xy_m": list(box["world_xy_m"]), "release": dict(release.data),
            **report,
        }, duration_s=round(time.monotonic() - started, 4))

    def _stack_failed(self, held: str, support_id: str, reason: str,
                      data: Mapping[str, Any] | None = None) -> SkillResult:
        return self._failed(reason, {"failure_reason": reason, "object_id": held,
                                     "target_id": support_id, **dict(data or {})})

    def _place_on_cube(self, held: str, support_id: str, started: float) -> SkillResult:
        """Release the held cube onto a support cube perceived in front RGB.

        The destination comes from a fresh RGB support-cube estimate plus the
        known 30 mm cube edge (see :mod:`robovlm.aruco_stack`); the descent is
        open-loop on that plan and the hold is confirmed by jaw feedback after
        every bounded step.  If the upper cube contacts the support before the
        release height is reached the jaws are opened early - the cube has
        already landed - instead of pushing it.  No MuJoCo object pose or
        contact force is read here.
        """
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, dict(detail))
        try:
            placement = support_top_center(observation, support_id, upper_id=held)
        except StackGeometryError as exc:
            return self._stack_failed(held, support_id, exc.reason, exc.detail)
        # Carry at a bounded clearance above the support top face, then
        # re-localize the support from a fresh frame before descending.
        carry_z = max(0.12, placement.release_z_m + 0.03)
        carry_ok, carry_error, carry_reason = self._move_pinch_to(
            [placement.release_xy_m[0], placement.release_xy_m[1], carry_z], max_step_m=0.025)
        self.sim._refresh_holding()
        if not carry_ok or self.sim._holding != held:
            return self._stack_failed(held, support_id, "TARGET_UNREACHABLE", {"phase": "transfer", "residual_m": carry_error,
                                                        "failure_reason": carry_reason,
                                                        "holding_sensor": self.sim._holding})
        try:
            observation = self.observe()
        except Exception as exc:
            return self._failed("LOCALIZATION_FAILED", {"phase": "destination_reobserve", "failure_reason": str(exc)})
        ok, reason, detail = self._board_status(observation)
        if not ok:
            return self._failed(reason, {"phase": "destination_reobserve", **dict(detail)})
        try:
            placement = support_top_center(observation, support_id, upper_id=held)
        except StackGeometryError as exc:
            return self._stack_failed(held, support_id, exc.reason, {"phase": "destination_reobserve", **exc.detail})
        align_ok, align_error, align_reason = self._move_pinch_to(
            [placement.release_xy_m[0], placement.release_xy_m[1], carry_z], max_step_m=0.02)
        if not align_ok:
            return self._stack_failed(held, support_id, "TARGET_UNREACHABLE", {"phase": "place_alignment", "residual_m": align_error,
                                                        "failure_reason": align_reason})
        pre_contact = False
        lower_ok, lower_error, lower_reason = True, 0.0, ""
        for waypoint_z in (placement.release_z_m + 0.02, placement.release_z_m):
            lower_ok, lower_error, lower_reason = self._move_pinch_to(
                [placement.release_xy_m[0], placement.release_xy_m[1], waypoint_z], max_step_m=0.005)
            self.sim._refresh_holding()
            if self.sim._holding != held:
                pre_contact = True
                break
            if not lower_ok:
                break
        if not pre_contact and not lower_ok:
            return self._stack_failed(held, support_id, "TARGET_UNREACHABLE", {"phase": "place_approach", "residual_m": lower_error,
                                                        "failure_reason": lower_reason})
        if not pre_contact:
            # Measured robot feedback only: the lower cube is touching a jaw
            # geom before the planned release height, i.e. it is already down.
            pre_contact = held in self.sim._jaw_contact_bodies()
        # Physical release: open the jaws.  ``release`` reports a failure when
        # the cube still brushes a jaw after opening, but the cube has already
        # been let go - retreating first is what clears the jaws, so that
        # feedback is recorded and judged after the retreat instead of aborting.
        release = self.sim.execute("release", {})
        retreat_ok, retreat_error, retreat_reason = self._move_pinch_to(
            [placement.release_xy_m[0], placement.release_xy_m[1], carry_z], max_step_m=0.02)
        if not retreat_ok:
            return self._stack_failed(held, support_id, "PLACEMENT_FAILED", {"phase": "retreat", "residual_m": retreat_error,
                                                      "failure_reason": retreat_reason,
                                                      "release": dict(release.data)})
        self.sim._step(self.sim._to_ctrl(self.sim._from_ctrl()), 20)
        verification_frames = []
        for _ in range(3):
            try:
                verification_frames.append(self.observe())
            except Exception as exc:
                return SkillResult("unknown", "placement_verification_unavailable",
                                   data={"failure_reason": str(exc), **placement.as_dict()})
            self.sim._step(self.sim._to_ctrl(self.sim._from_ctrl()), 10)
        verified, report = verify_stack_rgb(verification_frames, upper_id=held,
                                            support_id=support_id, placement=placement)
        self._last_placed_object = held
        self._last_placement_verification = {"verified": verified, "support_id": support_id, **report}
        data = {"placement_verified": verified, "object_id": held, "target_id": support_id,
                "relation": "cube_on_cube", "pre_contact_release": pre_contact,
                "release": dict(release.data), "release_action_ok": bool(release.ok),
                "release_action_reason": release.reason,
                **placement.as_dict(), **report}
        if verified is True:
            return SkillResult("success", data=data, duration_s=round(time.monotonic() - started, 4))
        if verified is False:
            return SkillResult("failed", "PLACEMENT_FAILED", data=data, retryable=False)
        return SkillResult("unknown", "placement_verification_unavailable", data=data)

    def execute(self, action: str, args: Mapping[str, Any] | None = None) -> SkillResult:
        arguments = {} if args is None else dict(args)
        if self._stopped:
            return self._failed("stopped")
        if action == "calibrate":
            return self._calibrate()
        if action == "observe":
            try:
                observation = self.observe()
                return SkillResult("success", data={"observation_id": observation.observation_id,
                                                     "objects": observation.objects,
                                                     "board": (observation.robot_state or {}).get("board")})
            except Exception as exc:
                return self._failed("LOCALIZATION_FAILED", {"failure_reason": str(exc)})
        if action == "locate":
            return self._locate(arguments)
        if action == "pick":
            return self._pick(arguments)
        if action == "place":
            return self._place(arguments)
        if action == "verify_placement":
            object_id = self._last_placed_object
            if object_id not in CUBE_COLORS:
                return self._failed("PLACEMENT_FAILED", {"failure_reason": "no_recent_placement_to_verify"})
            try:
                observation = self.observe()
            except Exception as exc:
                return SkillResult("unknown", "placement_verification_unavailable", data={"failure_reason": str(exc)})
            ok, reason, detail = self._board_status(observation)
            if not ok:
                return SkillResult("unknown", "placement_verification_unavailable",
                                   data={"failure_reason": reason, **dict(detail)})
            box = self._locate_object(observation, "box")
            if box is None:
                return SkillResult("unknown", "placement_verification_unavailable", data={"failure_reason": "bin_not_visible"})
            verified, report = self._verify_placement_rgb(object_id, box)
            self._last_placement_verification = {"verified": verified, **report}
            return SkillResult("success" if verified is True else "failed" if verified is False else "unknown",
                               "" if verified is True else "PLACEMENT_FAILED" if verified is False else "placement_verification_unavailable",
                               data={"placement_verified": verified, "object_id": object_id, **report})
        # Keep the existing granular contract and local limits for primitives.
        return self.sim.execute(action, arguments)


__all__ = ["ArucoManipulationPlugin"]
