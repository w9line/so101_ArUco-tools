from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .aruco_board import BoardConfig, load_board_config, save_board_png
from .sim_so101 import (ARM_DIR, CAMERAS, CUBE_COLORS, CUBE_SIZE_M, SCENE_FILE, SO101SimPlugin, _THRESHOLDS, _blobs, _data_url)

DEFAULT_BOARD_CONFIG = Path(__file__).resolve().parents[1] / "config" / "aruco_board.json"
DEFAULT_TEXTURE = Path(__file__).resolve().parent / "assets" / "aruco_board_texture.png"

def _rgb_blob_score(ratio: float, aspect: float) -> float:
    """Rank RGB cube blobs, preferring cube-like silhouettes over color spill."""
    if not math.isfinite(float(ratio)) or not math.isfinite(float(aspect)) or ratio <= 0.0 or aspect <= 0.0:
        return float("inf")
    return abs(math.log(max(float(ratio), 1e-6))) + 0.5 * abs(math.log(max(float(aspect), 1e-6)))

class ArucoSO101SimPlugin(SO101SimPlugin):
    # The board is visual-only, above the table, and naturally occluded by objects.
    def __init__(self, root=None, *, seed=0, image_size=(480, 640), fps=30,
                 grasp_gap_min_mm=8.0, board_config_path=DEFAULT_BOARD_CONFIG,
                 board_texture_path=DEFAULT_TEXTURE,
                 board_center_base_m=(0.22, 0.0, 0.0002), board_yaw_rad=math.pi / 2.0):
        self.board_config_path = Path(board_config_path)
        self.board_config: BoardConfig = load_board_config(self.board_config_path)
        self.board_texture_path = Path(board_texture_path)
        self.board_center_base_m = tuple(float(v) for v in board_center_base_m)
        if len(self.board_center_base_m) != 3 or not all(math.isfinite(v) for v in self.board_center_base_m):
            raise ValueError("board_center_base_m must contain three finite metres")
        self.board_yaw_rad = float(board_yaw_rad)
        if not math.isfinite(self.board_yaw_rad):
            raise ValueError("board_yaw_rad must be finite")
        self.board_texture_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.board_texture_path.is_file():
            save_board_png(self.board_config, self.board_texture_path, dpi=150)
        super().__init__(root=root, seed=seed, image_size=image_size, fps=fps,
                         grasp_gap_min_mm=grasp_gap_min_mm)
        from .aruco_gridboard import GridBoardConfig
        from .aruco_localization import ArUcoLocalizationProvider
        from .camera_calibration import CameraIntrinsics
        cfg = self.board_config
        self.grid_board_config = GridBoardConfig(
            cfg.dictionary, cfg.grid_size[0], cfg.grid_size[1],
            cfg.marker_size_m * 1000.0, cfg.marker_gap_m * 1000.0,
            cfg.print_margin_m * 1000.0, cfg.marker_ids,
        )
        intr = self.camera_intrinsics("scene")
        self.intrinsics = CameraIntrinsics(
            width=intr["width"], height=intr["height"], fx=intr["fx"], fy=intr["fy"],
            cx=intr["cx"], cy=intr["cy"], distortion=tuple(intr["distortion"]), camera_name="front",
        )
        self.localization_provider = ArUcoLocalizationProvider(
            self.grid_board_config, self.intrinsics, min_markers=4, max_reprojection_error_px=3.0,
        )

    def _build_model(self) -> Any:
        mujoco = self._mujoco
        scene = self.root / SCENE_FILE
        spec = mujoco.MjSpec.from_file(str(scene))
        spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), int(self.image_size[1]))
        spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), int(self.image_size[0]))
        arm = mujoco.MjSpec.from_file(str(self.root / ARM_DIR / "so101.xml"))
        for material in arm.materials:
            if not material.name.startswith("sts3215"):
                material.rgba = [0.30, 0.62, 0.68, 1.0]
        if ET.parse(scene).getroot().find("option") is None:
            for name in dir(arm.option):
                if not name.startswith("_"):
                    setattr(spec.option, name, getattr(arm.option, name))

        cfg = self.board_config
        center = self.board_center_base_m
        yaw = self.board_yaw_rad
        texture = spec.add_texture(name="aruco_board_texture",
                                   type=mujoco.mjtTexture.mjTEXTURE_2D,
                                   file=str(self.board_texture_path.resolve()))
        material = spec.add_material(name="aruco_board_material",
                                     textures=["", texture.name], texrepeat=[1.0, 1.0],
                                     texuniform=False, rgba=[1.0, 1.0, 1.0, 1.0],
                                     emission=0.05, specular=0.0)
        geom = spec.worldbody.add_geom(
            name="aruco_board_surface", type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=center,
            quat=[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)],
            size=[cfg.board_size_m[0] / 2.0, cfg.board_size_m[1] / 2.0, 0.001],
            material=material.name, contype=0, conaffinity=0, group=1, castshadow=0)
        if geom.name != "aruco_board_surface":
            raise RuntimeError("MuJoCo failed to register ArUco board visual geom")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attaching with an empty prefix")
            warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
            if spec.site("so101_mount") is not None:
                spec.attach(arm, site="so101_mount", prefix="")
            else:
                spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
            return spec.compile()

    def T_base_board(self):
        # Column vectors: p_base = T_base_board @ p_board. Board origin is the
        # first marker top-left corner; units are metres, +X across the first
        # row, +Y down the grid, and the right-handed +Z points into this print.
        c, s = math.cos(self.board_yaw_rad), math.sin(self.board_yaw_rad)
        # OpenCV GridBoard image coordinates are +X across, +Y down; the
        # right-handed +Z therefore points into the printed board in this scene.
        r = ((c, s, 0.0), (s, -c, 0.0), (0.0, 0.0, -1.0))
        cfg = self.board_config
        gw = cfg.grid_size[0] * cfg.marker_size_m + (cfg.grid_size[0] - 1) * cfg.marker_gap_m
        gh = cfg.grid_size[1] * cfg.marker_size_m + (cfg.grid_size[1] - 1) * cfg.marker_gap_m
        x, y, z = self.board_center_base_m
        tx = x - (r[0][0] * gw / 2.0 + r[0][1] * gh / 2.0)
        ty = y - (r[1][0] * gw / 2.0 + r[1][1] * gh / 2.0)
        return ((r[0][0], r[0][1], r[0][2], tx),
                (r[1][0], r[1][1], r[1][2], ty),
                (r[2][0], r[2][1], r[2][2], z),
                (0.0, 0.0, 0.0, 1.0))

    def camera_intrinsics(self, role="scene"):
        # Intrinsics are known from the virtual camera model. Camera extrinsics
        # are deliberately not read here; they come from the RGB ArUco PnP pose.
        height, width = self.image_size
        cam = self._cam[role]
        fovy = math.radians(float(self._model.cam_fovy[cam]))
        focal = height / (2.0 * math.tan(fovy / 2.0))
        return {"width": width, "height": height, "fx": focal, "fy": focal,
                "cx": width / 2.0, "cy": height / 2.0, "distortion": []}

    def _pixel_to_base(self, pixel, height_m, pose):
        import cv2
        import numpy as np
        u, v = (float(pixel[0]), float(pixel[1]))
        K = np.asarray(self.intrinsics.camera_matrix, dtype=np.float64)
        distortion = np.asarray(self.intrinsics.distortion, dtype=np.float64).reshape(1, -1) if self.intrinsics.distortion else None
        undistorted = cv2.undistortPoints(
            np.asarray([[[u, v]]], dtype=np.float64), K, distortion
        ).reshape(2)
        ray_camera = np.asarray([undistorted[0], undistorted[1], 1.0], dtype=np.float64)
        R = np.asarray(pose.rotation, dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64)
        origin_board = -R.T @ t
        direction_board = R.T @ ray_camera
        if abs(float(direction_board[2])) < 1e-9:
            return None
        scale = (-float(height_m) - float(origin_board[2])) / float(direction_board[2])
        if not math.isfinite(scale) or scale <= 0.0:
            return None
        point_board = origin_board + scale * direction_board
        grid_w = self.board_config.grid_size[0] * self.board_config.marker_size_m + (self.board_config.grid_size[0] - 1) * self.board_config.marker_gap_m
        grid_h = self.board_config.grid_size[1] * self.board_config.marker_size_m + (self.board_config.grid_size[1] - 1) * self.board_config.marker_gap_m
        if not (-0.02 <= point_board[0] <= grid_w + 0.02 and -0.02 <= point_board[1] <= grid_h + 0.02):
            return None
        T = np.asarray(self.T_base_board(), dtype=np.float64)
        point_base = T @ np.asarray([point_board[0], point_board[1], point_board[2], 1.0])
        return point_board[:2], point_base[:3]

    def _fit_box_center_board(self, bbox, board_pose):
        # Fit the projected silhouette of the known 98 mm square bin to the
        # green RGB bbox. This corrects the large parallax bias of projecting
        # the bin centroid onto the table or rim plane.
        import cv2
        import numpy as np
        x0, y0, x1, y1 = (float(v) for v in bbox)
        observed = np.asarray([x0, y0, x1 + 1.0, y1 + 1.0], dtype=np.float64)
        cfg = self.board_config
        grid_w = cfg.grid_size[0] * cfg.marker_size_m + (cfg.grid_size[0] - 1) * cfg.marker_gap_m
        grid_h = cfg.grid_size[1] * cfg.marker_size_m + (cfg.grid_size[1] - 1) * cfg.marker_gap_m
        R = np.asarray(board_pose.rotation, dtype=np.float64)
        t = np.asarray(board_pose.translation, dtype=np.float64)
        rvec = np.asarray(board_pose.rvec, dtype=np.float64).reshape(3, 1)
        tvec = t.reshape(3, 1)
        half = 0.049
        offsets = np.asarray([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-0.002, -0.035)], dtype=np.float64)
        distortion = np.asarray(self.intrinsics.distortion, dtype=np.float64).reshape(1, -1) if self.intrinsics.distortion else None
        K = np.asarray(self.intrinsics.camera_matrix, dtype=np.float64)

        def score_grid(xs, ys):
            xx, yy = np.meshgrid(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
            centers = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size, dtype=np.float64)])
            points = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
            projected, _ = cv2.projectPoints(points, rvec, tvec, K, distortion)
            uv = projected.reshape(-1, len(offsets), 2)
            pred = np.column_stack([uv[:, :, 0].min(axis=1), uv[:, :, 1].min(axis=1),
                                    uv[:, :, 0].max(axis=1), uv[:, :, 1].max(axis=1)])
            scale = np.asarray([1.0, 1.0, 1.0, 1.0])
            scores = np.mean(((pred - observed[None, :]) / scale[None, :]) ** 2, axis=1)
            idx = int(np.argmin(scores))
            return centers[idx, :2], float(math.sqrt(scores[idx]))

        coarse_x = np.arange(half, grid_w - half + 0.0025, 0.005)
        coarse_y = np.arange(half, grid_h - half + 0.0025, 0.005)
        best, _ = score_grid(coarse_x, coarse_y)
        fine_x = np.arange(max(half, best[0] - 0.006), min(grid_w - half, best[0] + 0.006) + 0.0005, 0.001)
        fine_y = np.arange(max(half, best[1] - 0.006), min(grid_h - half, best[1] + 0.006) + 0.0005, 0.001)
        center, residual_px = score_grid(fine_x, fine_y)
        if residual_px > 12.0:
            return None
        T = np.asarray(self.T_base_board(), dtype=np.float64)
        base = T @ np.asarray([center[0], center[1], 0.0, 1.0])
        return center, base[:3], residual_px

    def _rgb_detections(self, rgb, board_pose):
        import numpy as np
        height, width = rgb.shape[:2]
        scale = (height * width) / float(240 * 320)
        min_px = max(20, int(45 * scale))
        max_px = int(9000 * scale)
        a = rgb.astype(np.int16)
        red, green, blue = a[..., 0], a[..., 1], a[..., 2]
        detections = {}
        for colour in CUBE_COLORS:
            mask = _THRESHOLDS[colour](red, green, blue)
            blobs = _blobs(mask, min_px, max_px)
            choices = []
            for blob in blobs:
                x0, y0, x1, y1 = blob["bbox"]
                bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
                aspect = max(bw, bh) / float(min(bw, bh))
                if aspect > 2.2:
                    continue
                uv = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
                mapped = self._pixel_to_base(uv, CUBE_SIZE_M / 2.0, board_pose)
                if mapped is None:
                    continue
                board_xy, base_xyz = mapped
                R = np.asarray(board_pose.rotation, dtype=np.float64)
                camera_xyz = R @ np.asarray([board_xy[0], board_xy[1], CUBE_SIZE_M / 2.0]) + np.asarray(board_pose.translation)
                if camera_xyz[2] <= 0:
                    continue
                expected = (self.intrinsics.fx * CUBE_SIZE_M / float(camera_xyz[2])) ** 2
                ratio = float(blob["area_px"]) / max(expected, 1.0)
                if not (0.18 <= ratio <= 3.2):
                    continue
                score = _rgb_blob_score(ratio, aspect)
                box_area = float(bw * bh)
                purity = min(1.0, float(blob["area_px"]) / max(box_area, 1.0))
                confidence = max(0.0, min(0.99, purity * min(ratio, 1.0 / ratio)))
                choices.append((score, {
                    "id": colour, "color": colour, "kind": "cube",
                    "pixel": [round(uv[0], 1), round(uv[1], 1)], "bbox": [x0, y0, x1, y1],
                    "area_px": int(blob["area_px"]), "confidence": round(confidence, 3),
                    "world_xy_m": [round(float(base_xyz[0]), 5), round(float(base_xyz[1]), 5)],
                    "board_xy_m": [round(float(board_xy[0]), 5), round(float(board_xy[1]), 5)],
                    "z_m": round(float(base_xyz[2]), 5), "source": "aruco_rgb",
                }))
            if choices:
                detections[colour] = min(choices, key=lambda x: x[0])[1]

        # The green tray is a separate geometric target; its centroid is mapped
        # to the known rim-height plane, not to the tabletop plane.
        green_blobs = _blobs(_THRESHOLDS["green"](red, green, blue), max(500, int(400 * scale)), int(height * width * 0.45))
        if green_blobs:
            blob = max(green_blobs, key=lambda b: b["area_px"])
            x0, y0, x1, y1 = blob["bbox"]
            bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
            uv = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            fitted = self._fit_box_center_board([x0, y0, x1, y1], board_pose)
            if fitted is not None and blob["area_px"] > max(2500, int(1500 * scale)) and max(bw, bh) / float(min(bw, bh)) < 2.5:
                board_xy, base_xyz, residual_px = fitted
                detections["box"] = {
                    "id": "box", "color": "green", "kind": "bin",
                    "pixel": [round(uv[0], 1), round(uv[1], 1)], "bbox": [x0, y0, x1, y1],
                    "area_px": int(blob["area_px"]), "confidence": round(max(0.0, min(0.99, 1.0 - residual_px / 12.0)), 3),
                    "world_xy_m": [round(float(base_xyz[0]), 5), round(float(base_xyz[1]), 5)],
                    "board_xy_m": [round(float(board_xy[0]), 5), round(float(board_xy[1]), 5)],
                    "z_m": round(float(base_xyz[2]), 5), "source": "aruco_rgb_known_bin_geometry",
                    "safe_half_extent_m": [0.030, 0.030], "bbox_fit_residual_px": round(residual_px, 2),
                }
        return list(detections.values())

    def localize_board(self, rgb=None):
        frame = self.render("scene") if rgb is None else rgb
        # Renderer returns RGB; ArUcoLocalizationProvider consumes BGR.
        return self.localization_provider.localize(frame[:, :, ::-1].copy())

    def observe(self):
        import time
        import numpy as np
        from robovlm.contracts import Frame, Observation
        frames = {}
        images = {}
        frame_stamps = {}
        for role in ("scene", "wrist"):
            image = self.render(role)
            frame_stamp = time.time()
            frame_stamps[role] = frame_stamp
            images[role] = image
            intr = self.camera_intrinsics(role)
            frames[role] = Frame(
                role, _data_url(image), frame_stamp, status="ok", format="png",
                width=int(image.shape[1]), height=int(image.shape[0]), calibration=intr,
                meta={"camera": CAMERAS[role], "sim_time_s": round(self._sim_time, 3)},
            )
        localized = self.localize_board(images["scene"])
        objects = self._rgb_detections(images["scene"], localized.pose) if localized.ok else []
        self._seq += 1
        obs_id = f"aruco-sim-{self._episode}-{self._seq:04d}"
        for obj in objects:
            if obj.get("kind") == "cube":
                colour = obj["color"]
                self._estimates[colour] = {"world_xy_m": list(obj["world_xy_m"]),
                                           "confidence": float(obj["confidence"]),
                                           "sim_time": float(self._sim_time), "observation_id": obs_id}
        self._last_objects = {obj["id"]: obj for obj in objects}
        self._refresh_holding()
        board_data = {
            "status": "ok" if localized.ok else "failed",
            "source": "aruco_rgb",
            "timestamp": float(localized.timestamp),
            "visible_marker_ids": list(localized.detected_ids),
            "pose": localized.pose.as_dict() if localized.pose is not None else None,
            "reprojection_error_px": localized.reprojection_error_px,
            "confidence": float(localized.confidence), "failure_reason": localized.reason,
        }
        robot_state = {
            "joints_deg": np.round(self._from_ctrl(), 3).tolist(),
            "gripper_pct": round(float(self._from_ctrl()[5]), 2),
            "tool_point_m": np.round(self._tool_point(), 4).tolist(),
            # The simulated contact list is kept internal to the action
            # verifier; object identity is never serialized into the VLM frame.
            "holding": None, "gripper_aperture_mm": round(1000.0 * float(self._joint_aperture_m()), 1),
            "calibrated": self._calibrated, "board": board_data,
        }
        obs = Observation(
            observation_id=obs_id, frames=frames, objects=objects, zones=[], timestamp=max(frame_stamps.values()),
            robot_state=robot_state,
            meta={"simulator": "mujoco", "seed": self._seed_used,
                  "oracle_used": False, "perception": "front RGB ArUco PnP + color blobs + known object height",
                  "visible_marker_ids": list(localized.detected_ids)},
        )
        self._last_observation = obs
        return obs


__all__ = ["ArucoSO101SimPlugin", "DEFAULT_BOARD_CONFIG", "DEFAULT_TEXTURE"]
