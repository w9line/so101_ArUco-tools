"""MuJoCo SO-101 two-camera simulation plugin for the robovlm contract.

What this is
------------
A *real* physics plugin: an SO-101 arm, four 30 mm cubes and an open box in a
MuJoCo tabletop scene, driven only through the six position actuators.  It
implements the plugin surface the orchestrator needs:

    capabilities() -> list[Capability]
    observe()      -> Observation        (scene + wrist frames, perceived objects)
    execute(action, args) -> SkillResult
        calibrate / observe / home
        move_small(dx,dy,dz?)      relative tool-point step
        move_to(x,y,z)             absolute tool-point step (one bounded move)
        set_gripper(opening_pct)   aperture control, reports the measured gap
        grip(object_id, dx?,dy?)   open, close, and measure the trapped object
        release()
    verify(goal, observation) -> bool | None
    stop()         -> None

Honesty rules encoded here (read before trusting any number this module
returns)
--------------------------------------------------------------------------
* **No teleporting.**  Objects are never moved by writing ``qpos``.  After a
  seeded reset the plugin only ever writes actuator targets (``data.ctrl``);
  every object motion is the result of MuJoCo contacts, gravity and friction.
  ``move_small`` ramps joint targets and steps the integrator; it does not
  assign joint *state*.
* **No ground truth in observations.**  ``observe()`` renders the two MJCF
  cameras, thresholds colours on those pixels, back-projects the blob centroid
  with the calibrated pinhole model and reports *that* estimate, with the
  measured blob area/purity as ``confidence``.  Cube poses from ``data.xpos``
  are never copied into ``Observation.objects``.  The only privileged access is
  the explicitly named ``oracle_*`` methods, which the orchestrator never calls
  and which carry the ``oracle`` marker in their return values.
* **Perception is a baseline, not a claim of competence.**  Detection is colour
  thresholding plus connected components.  It fails on occlusion, on the green
  box (which is also green) and on the wrist view when the target is out of its
  narrow field of view.  ``verify`` returns ``None`` ("cannot confirm") rather
  than ``False`` for absence, because a missing blob is not evidence of a
  missing cube.
* **The jaw is measured, not inferred from a geom proxy.**  The aperture is the
  surface distance between the two fingers' *pad* geoms (``mj_geomDistance``),
  and the obstruction/held width is the gripper *encoder*: how far the joint
  stopped short of its free closed gap.  The ``*_sph_tip*`` markers ride an arc
  and their spacing collapses (4 mm) while a 30 mm cube is still between the
  fingers, so they are only used as a kinematic control point, never as the
  opening measurement.
* **Grasp success is measured, not assumed.**  ``grip`` closes the jaws, then
  reports success only if (a) MuJoCo contacts exist between a jaw geom and the
  cube's geom *and* (b) the jaw joint stops measurably short of its closed
  limit, i.e. something of roughly object size is between the fingers.  A grasp
  can therefore fail, and does: a top-down approach at the arm's default wrist
  posture closes the jaws *above* the cube and reports ``jaw_closed_empty``.
* **Simulation is not hardware.**  Nothing here is safety certified; the
  workspace box and the per-step metre limit are software guards only, and no
  claim is made that these gains, this calibration or this grasp strategy
  transfer to a physical SO-101.

Scene provenance and licences
-----------------------------
The MJCF scene, textures and arm model are **not vendored in this repository**;
they are loaded from an external asset root (``root=`` argument, else
``$ROBOVLM_SO101_ROOT``, else the known local checkout):

* ``env/so101_tabletop.xml``, ``env/textures/wood.png`` - the LeRobot EnvHub
  environment ``lerobot/so101-tabletop-mujoco``, Apache-2.0.
* ``env/robotstudio_so101/`` - MuJoCo Menagerie's SO-101 model (Menagerie commit
  ``0059d4335f8156206f63a35662313385f7ad6d74``), derived from TheRobotStudio's
  SO-ARM100, Apache-2.0.
* This module is original work under the repository's own licence and adds no
  third-party code.  It depends at runtime on ``mujoco`` (Apache-2.0) and
  ``numpy`` (BSD-3-Clause); neither is a dependency of the stdlib-only core, so
  importing ``robovlm`` never imports them.  ``import robovlm.sim_so101`` is
  safe without MuJoCo; constructing :class:`SO101SimPlugin` is not.

Units: positions in metres, arm joints in degrees, gripper 0 (closed) - 100
(open), matching LeRobot's ``so101_follower`` with ``use_degrees=True``.
"""

from __future__ import annotations

import base64
import math
import os
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from robovlm.contracts import (
    ArgSpec,
    Capability,
    ContractError,
    Frame,
    Observation,
    SkillResult,
)

__all__ = [
    "CUBE_COLORS",
    "JOINTS",
    "SCENE_LICENSE",
    "SO101SimPlugin",
    "available",
    "find_asset_root",
]

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
#: Arm folded above the table with a half-open gripper (LeRobot's HOME).
HOME = (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
CUBE_COLORS = ("red", "green", "blue", "yellow")
CUBE_BODY = {colour: f"{colour}_cube" for colour in CUBE_COLORS}
CUBE_SIZE_M = 0.030
BOX_BODY = "box"

#: Camera role -> MJCF camera name.  ``scene`` is the fixed front camera,
#: ``wrist`` the gripper-mounted camera.
CAMERAS = {"scene": "front", "wrist": "wrist_cam"}

#: Where the scene lives when it is not passed explicitly.  The first existing
#: path wins; it is also reported in ``provenance()`` so a caller can audit it.
DEFAULT_ROOTS = (
    "/opt/lerobot/so101-tabletop-mujoco",
)
ENV_VAR = "ROBOVLM_SO101_ROOT"
SCENE_FILE = "so101_tabletop.xml"
ARM_DIR = "robotstudio_so101"

SCENE_LICENSE = {
    "scene": "lerobot/so101-tabletop-mujoco (so101_tabletop.xml, textures/wood.png)",
    "scene_license": "Apache-2.0",
    "arm": "MuJoCo Menagerie robotstudio_so101 @0059d4335f8156206f63a35662313385f7ad6d74",
    "arm_license": "Apache-2.0 (derived from TheRobotStudio SO-ARM100)",
    "physics": "MuJoCo (Apache-2.0), numpy (BSD-3-Clause)",
    "plugin": "original work in this repository; no vendored third-party code",
}

#: Workspace box the tool point may be commanded into, metres.  A software
#: guard only: it keeps the jaws above the table and inside the arm's reach.
WORKSPACE = {"x": (0.06, 0.38), "y": (-0.22, 0.22), "z": (0.008, 0.34)}

#: Per-invocation motion limit for ``move_small``/``move_to`` (metres, each axis).
MAX_STEP_M = 0.05

#: Largest lateral nudge ``grip`` accepts relative to the perceived cube centre
#: (metres).  It exists so a caller can compensate a known perception bias
#: without inventing a coordinate, and stays well inside the reach guard.
GRIP_OFFSET_M = 0.02

#: Default jaw opening (percent) used while approaching a cube: a closed jaw
#: cannot take a 30 mm cube, and the widest opening tilts the finger tips.
PRE_GRIP_PCT = 30.0

#: A remembered cube estimate older than this (simulator seconds) is refused:
#: perception from before a long excursion is not evidence about where the cube
#: is now.
PERCEPTION_MAX_AGE_S = 30.0

#: A new detection further than this from the remembered estimate, with no
#: confidence gain, is treated as a different blob (occlusion makes the colour
#: threshold latch onto a neighbouring cube) and does not overwrite it.
ESTIMATE_JUMP_M = 0.05

#: Jaw geoms whose mutual distance is the real aperture: the inside faces of the
#: two fingers.  The ``*_jaw_box1``/``box2`` blocks overlap across the hinge and
#: the ``*_sph_tip*`` markers ride an arc, so neither spacing is the opening.
PAD_GEOMS = {
    "fixed": ("fixed_jaw_box3", "fixed_jaw_box4"),
    "moving": ("moving_jaw_box2", "moving_jaw_box3"),
}

#: Colour thresholds on 8-bit RGB, tuned on this scene's painted cubes.  These
#: are deliberately simple and are the documented failure mode: the green box
#: also matches ``green``, the wooden table is close to ``yellow``.
_THRESHOLDS = {
    "red": lambda r, g, b: (r > 70) & (r - g > 40) & (r - b > 40),
    "green": lambda r, g, b: (g > 70) & (g - r > 30) & (g - b > 30),
    "blue": lambda r, g, b: (b > 70) & (b - r > 40) & (b - g > 30),
    "yellow": lambda r, g, b: (r > 60) & (g > 50) & (b < 60) & (r - b > 35) & (g - b > 25),
}


def available() -> bool:
    """True when MuJoCo and NumPy can be imported (the scene need not exist)."""
    try:  # pragma: no cover - trivial import probe
        import mujoco  # noqa: F401
        import numpy  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def find_asset_root(root: str | Path | None = None) -> Path:
    """Resolve the directory holding ``so101_tabletop.xml`` and ``robotstudio_so101/``.

    Order: explicit ``root`` -> ``$ROBOVLM_SO101_ROOT`` -> :data:`DEFAULT_ROOTS`.
    Raises :class:`FileNotFoundError` naming every path tried, because a plugin
    that silently falls back to a different scene would invalidate every
    measurement made with it.
    """
    if root is not None:
        # An explicit path is authoritative: silently falling back to a
        # different checkout would invalidate every measurement taken with it.
        candidate = Path(root)
        if (candidate / SCENE_FILE).is_file() and (candidate / ARM_DIR / "so101.xml").is_file():
            return candidate.resolve()
        raise FileNotFoundError(
            f"SO-101 MJCF assets not found at explicit root {candidate}: expected "
            f"{SCENE_FILE} and {ARM_DIR}/so101.xml"
        )
    candidates: list[Path] = []
    env_root = os.environ.get(ENV_VAR)
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(Path(item) for item in DEFAULT_ROOTS)
    tried: list[str] = []
    for candidate in candidates:
        tried.append(str(candidate))
        if (candidate / SCENE_FILE).is_file() and (candidate / ARM_DIR / "so101.xml").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "SO-101 MJCF assets not found; tried: " + ", ".join(tried)
        + f". Pass root=..., set ${ENV_VAR}, or point it at the directory holding "
        f"{SCENE_FILE} and {ARM_DIR}/."
    )


# ---------------------------------------------------------------------------
# tiny PNG encoder (stdlib) so frames need no imaging dependency
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _encode_png(rgb: "Any") -> bytes:
    """Encode a uint8 (H, W, 3) array as PNG using only zlib/struct."""
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    raw = bytearray()
    for row in range(height):
        raw.append(0)  # filter: none
        raw += rgb[row].tobytes()
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )


def _data_url(rgb: "Any") -> str:
    return "data:image/png;base64," + base64.b64encode(_encode_png(rgb)).decode("ascii")


# ---------------------------------------------------------------------------
# connected components (no SciPy)
# ---------------------------------------------------------------------------


def _blobs(mask: "Any", min_px: int, max_px: int) -> list[dict[str, Any]]:
    """Largest few 4-connected components of ``mask`` with their statistics.

    Returns centroids, bounding boxes and pixel counts.  Pure NumPy + a Python
    stack: a 320x240 frame is small enough that clarity beats speed here.
    """
    import numpy as np

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    found: list[dict[str, Any]] = []
    current = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        current += 1
        stack = [(y0, x0)]
        labels[y0, x0] = current
        pixels: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = current
                    stack.append((ny, nx))
        area = len(pixels)
        if area < min_px or area > max_px:
            continue
        py = [p[0] for p in pixels]
        px = [p[1] for p in pixels]
        found.append(
            {
                "u": float(sum(px) / area),
                "v": float(sum(py) / area),
                "area_px": area,
                "bbox": [min(px), min(py), max(px), max(py)],
            }
        )
    found.sort(key=lambda item: item["area_px"], reverse=True)
    return found[:3]


# ---------------------------------------------------------------------------
# plugin
# ---------------------------------------------------------------------------


class SO101SimPlugin:
    """Two-camera SO-101 MuJoCo plugin implementing the robovlm contract.

    Parameters
    ----------
    root:
        Directory holding ``so101_tabletop.xml`` and ``robotstudio_so101/``.
        Defaults to :func:`find_asset_root`.
    seed:
        Seed for the deterministic reset used by :meth:`reset` when no seed is
        passed.  Reset is the *only* place object poses are written, and it is
        scene construction, not task motion.
    image_size:
        ``(height, width)`` of the rendered frames.  Intrinsics follow the
        resolution; 320x240 is fast, 480x640 is what the upstream env ships.
    fps:
        Control rate; physics substeps are derived from it.
    grasp_gap_min_mm:
        A close is only counted as a grasp when the jaws stop this many
        millimetres short of fully closed (i.e. something holds them apart).

    Rendering needs a GL backend before import: set ``MUJOCO_GL=egl`` (or
    ``osmesa``) in the process environment, as MuJoCo requires.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        seed: int = 0,
        image_size: tuple[int, int] = (240, 320),
        fps: int = 30,
        grasp_gap_min_mm: float = 8.0,
    ) -> None:
        self._require_deps()
        import mujoco

        self._mujoco = mujoco
        self.root = find_asset_root(root)
        self.fps = int(fps)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.grasp_gap_min_mm = float(grasp_gap_min_mm)
        self.seed = int(seed)

        self._model = self._build_model()
        self._data = mujoco.MjData(self._model)
        self._ik_data = mujoco.MjData(self._model)
        self._renderer = None

        model = self._model
        self._qadr = [model.joint(name).qposadr[0] for name in JOINTS]
        self._dof = [model.joint(name).dofadr[0] for name in ("shoulder_pan", "shoulder_lift", "elbow_flex")]
        self._actuators = [model.actuator(name).id for name in JOINTS]
        self._lo = model.actuator_ctrlrange[self._actuators, 0].copy()
        self._hi = model.actuator_ctrlrange[self._actuators, 1].copy()
        self._site = model.site("gripperframe").id
        self._site_body = int(model.site_bodyid[self._site])
        self._cam = {role: model.camera(name).id for role, name in CAMERAS.items()}
        self._cube_body = {colour: model.body(body).id for colour, body in CUBE_BODY.items()}
        self._box_body = model.body(BOX_BODY).id
        self._jaw_geoms = self._find_jaw_geoms()
        self._pad_geoms = self._find_pad_geoms()
        self._substeps = max(1, round(1.0 / (self.fps * model.opt.timestep)))

        # scratch for the Jacobian (3 x nv) of the tool point
        import numpy as np

        self._np = np
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

        self._calibrated = False
        self._calibration: dict[str, dict[str, Any]] = {}
        self._holding: str | None = None
        self._stopped = False
        self._episode = 0
        self._seq = 0
        self._sim_time = 0.0
        self._last_objects: dict[str, dict[str, Any]] = {}
        self._last_observation: Observation | None = None
        self._tool_offset_local: "Any" | None = None
        # Last credible estimate per colour, with its simulator timestamp.  Kept
        # across observations so a frame that loses a cube to occlusion does not
        # erase what was measured a moment ago (the age is always reported).
        self._estimates: dict[str, dict[str, Any]] = {}
        self._duplicates: dict[str, str] = {}

        # Measured gripper-joint -> pad-gap curve, on a scratch MjData.  This is
        # self-calibration of the tool, not task motion: no live state is written.
        self._aperture_curve = self._measure_gripper_curve()

        self.reset(seed=self.seed)

    # -- construction -----------------------------------------------------

    @staticmethod
    def _require_deps() -> None:
        try:
            import mujoco  # noqa: F401
            import numpy  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "SO101SimPlugin needs mujoco and numpy (not core dependencies). "
                "Use an environment that has them, e.g. the so101 sim venv."
            ) from exc

    def _build_model(self) -> "Any":
        """Compile the tabletop scene with the Menagerie arm attached.

        Mirrors the upstream EnvHub loader (``env.py:build_model``): attach the
        arm at the ``so101_mount`` site, recolour its printed parts turquoise,
        and keep the arm's tuned physics options because the scene sets none.
        Kept here instead of importing ``env.py`` so the plugin does not pull in
        gymnasium/lerobot.
        """
        mujoco = self._mujoco
        import xml.etree.ElementTree as ET

        scene = str(self.root / SCENE_FILE)
        spec = mujoco.MjSpec.from_file(scene)
        arm = mujoco.MjSpec.from_file(str(self.root / ARM_DIR / "so101.xml"))
        for material in arm.materials:
            if not material.name.startswith("sts3215"):
                material.rgba = [0.30, 0.62, 0.68, 1.0]
        if ET.parse(scene).getroot().find("option") is None:  # nosec B314 - local asset
            for name in dir(arm.option):
                if not name.startswith("_"):
                    setattr(spec.option, name, getattr(arm.option, name))
        import warnings

        with warnings.catch_warnings():
            # MuJoCo warns that attaching with an empty prefix may break save();
            # we never save the spec, and the upstream EnvHub loader does the
            # same attach, so the warning is noise here.
            warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
            if spec.site("so101_mount") is not None:
                spec.attach(arm, site="so101_mount", prefix="")
            else:  # pragma: no cover - the shipped scene always has the mount
                spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
            return spec.compile()

    def _find_pad_geoms(self) -> tuple[list[int], list[int]]:
        """Geom ids of the two fingers' inside faces (the pad pair)."""
        model = self._model
        fixed = [model.geom(name).id for name in PAD_GEOMS["fixed"]]
        moving = [model.geom(name).id for name in PAD_GEOMS["moving"]]
        return fixed, moving

    def _find_jaw_geoms(self) -> tuple[list[int], list[int]]:
        """Geom ids of the fixed and the moving finger contact tips.

        The tips are the small ``*_jaw_sph_tip*`` spheres in the Menagerie model;
        their midpoint is the pinch point used for grasp alignment.
        """
        model = self._model
        fixed, moving = [], []
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if "fixed_jaw_sph_tip" in name:
                fixed.append(geom)
            elif "moving_jaw_sph_tip" in name:
                moving.append(geom)
        if not fixed or not moving:  # pragma: no cover - model layout changed
            raise RuntimeError("jaw tip geoms not found in the SO-101 model")
        return fixed, moving

    # -- small helpers ----------------------------------------------------

    @property
    def model(self) -> "Any":
        return self._model

    @property
    def data(self) -> "Any":
        return self._data

    def provenance(self) -> dict[str, Any]:
        """Where the scene came from and under which licence (for reports)."""
        return {
            "asset_root": str(self.root),
            "scene_file": str(self.root / SCENE_FILE),
            "licences": dict(SCENE_LICENSE),
            "mujoco_version": getattr(self._mujoco, "__version__", "unknown"),
            "numpy_version": getattr(self._np, "__version__", "unknown"),
            "physics": "MJCF scene + MuJoCo contacts; objects moved only by actuation",
        }

    def _to_ctrl(self, values: Sequence[float]) -> "Any":
        """Degrees + 0-100 gripper -> actuator targets, clipped to their ranges."""
        np = self._np
        ctrl = np.deg2rad(np.asarray(values, dtype=np.float64))
        ctrl[5] = self._lo[5] + values[5] / 100.0 * (self._hi[5] - self._lo[5])
        return np.clip(ctrl, self._lo, self._hi)

    def _from_ctrl(self) -> "Any":
        """Current joint positions in (degrees..., gripper 0-100)."""
        np = self._np
        q = self._data.qpos[self._qadr].copy()
        state = np.rad2deg(q)
        state[5] = (q[5] - self._lo[5]) / (self._hi[5] - self._lo[5]) * 100.0
        return state

    def _step(self, ctrl: "Any", n: int = 1) -> None:
        mujoco = self._mujoco
        self._data.ctrl[self._actuators] = ctrl
        mujoco.mj_step(self._model, self._data, nstep=max(1, int(n)) * self._substeps)
        self._sim_time += max(1, int(n)) / self.fps

    def _ramp(self, target: Sequence[float], steps: int) -> None:
        """Interpolate joint targets from the current pose and step physics.

        This writes ``data.ctrl`` only: the arm follows its position actuators,
        with whatever tracking error, contacts and collisions the physics
        produces.  Nothing here assigns ``qpos``.
        """
        np = self._np
        start = self._from_ctrl().copy()
        goal = np.asarray(target, dtype=np.float64)
        for index in range(1, steps + 1):
            alpha = index / float(steps)
            self._step(self._to_ctrl(start + (goal - start) * alpha), 1)

    def _jaw_state(self) -> tuple["Any", "Any", float]:
        """(pinch midpoint, jaw axis unit vector, gap metres) in world frame."""
        np = self._np
        data = self._data
        fixed = np.mean([data.geom_xpos[g] for g in self._jaw_geoms[0]], axis=0)
        moving = np.mean([data.geom_xpos[g] for g in self._jaw_geoms[1]], axis=0)
        delta = moving - fixed
        gap = float(np.linalg.norm(delta))
        axis = delta / gap if gap > 1e-9 else np.array([0.0, 0.0, 1.0])
        return (fixed + moving) / 2.0, axis, gap

    def _tool_point(self) -> "Any":
        """World position of the jaw-tip midpoint.

        This is the *control point*: ``move_small``/``move_to`` command it and
        its history is what the caller's coordinates refer to.  It is measured
        from the jaw-tip markers, which sit ~2-9 mm outboard of the real pad
        midpoint depending on opening (see :meth:`_grasp_point`), so grasp
        alignment uses the pad midpoint instead of trusting this point blindly.
        """
        return self._jaw_state()[0]

    # -- measured jaw geometry (aperture / pinch point / obstruction) ------

    def _pad_distance_in(self, data: "Any") -> float:
        """Closest surface distance between the two fingers' pad geoms (m)."""
        mujoco = self._mujoco
        best = float("inf")
        for g1 in self._pad_geoms[0]:
            for g2 in self._pad_geoms[1]:
                fromto = self._np.zeros(6)
                distance = float(mujoco.mj_geomDistance(self._model, data, g1, g2, 1.0, fromto))
                if distance < best:
                    best = distance
        return best

    def _pad_pair(self) -> tuple[float, "Any", "Any"]:
        """(aperture_m, closest point on the fixed pad, ... on the moving pad)."""
        mujoco = self._mujoco
        best = (float("inf"), None, None)
        for g1 in self._pad_geoms[0]:
            for g2 in self._pad_geoms[1]:
                fromto = self._np.zeros(6)
                distance = float(mujoco.mj_geomDistance(self._model, self._data, g1, g2, 1.0, fromto))
                if distance < best[0]:
                    best = (distance, fromto[:3].copy(), fromto[3:].copy())
        if best[1] is None:  # pragma: no cover - model always has the pads
            raise RuntimeError("jaw pad geoms not resolvable")
        return best

    def _aperture_m(self) -> float:
        """Measured jaw opening between the pad faces (m, >= 0)."""
        return max(0.0, self._pad_pair()[0])

    def _grasp_point(self) -> "Any":
        """Midpoint between the measured closest pad points (the pinch point)."""
        _, fixed_point, moving_point = self._pad_pair()
        return (fixed_point + moving_point) / 2.0

    def _jaw_axis(self) -> "Any":
        """Unit vector of the measured closing direction (pad 1 -> pad 2)."""
        np = self._np
        _, fixed_point, moving_point = self._pad_pair()
        delta = moving_point - fixed_point
        norm = float(np.linalg.norm(delta))
        return delta / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])

    def _measure_gripper_curve(self) -> list[tuple[float, float]]:
        """Sweep the gripper joint on scratch data and record pad gap vs opening.

        A ``MjData`` copy is used, so the live arm and every task object are
        untouched.  The resulting curve turns the gripper encoder reading into a
        physical aperture, which is how an obstruction is distinguished from a
        jaw that simply reached its closed limit.
        """
        mujoco, np = self._mujoco, self._np
        scratch = mujoco.MjData(self._model)
        low, high = float(self._lo[5]), float(self._hi[5])
        curve: list[tuple[float, float]] = []
        for index in range(21):
            pct = 5.0 * index
            scratch.qpos[:] = self._data.qpos
            scratch.qvel[:] = 0.0
            scratch.qpos[self._qadr[5]] = low + pct / 100.0 * (high - low)
            mujoco.mj_forward(self._model, scratch)
            curve.append((pct, max(0.0, self._pad_distance_in(scratch))))
        return curve

    def _joint_aperture_m(self) -> float:
        """Aperture implied by the gripper *encoder* (interpolated, m)."""
        np = self._np
        curve = self._aperture_curve
        return float(np.interp(float(self._from_ctrl()[5]), [c[0] for c in curve], [c[1] for c in curve]))

    def _blocked_m(self) -> float:
        """How far the jaw is held open beyond its free closed gap (m).

        This is the object-width estimate: the gripper joint is commanded shut
        and the encoder says how far it actually travelled.  Unlike a spacing
        between two geoms it cannot go negative or collapse while a cube is
        still between the fingers.
        """
        return max(0.0, self._joint_aperture_m() - self._aperture_curve[0][1])

    def _jaw_contact_bodies(self) -> list[str]:
        """Names of bodies currently touched by a jaw geom (deduplicated)."""
        model, data = self._model, self._data
        jaw_bodies = {int(model.geom_bodyid[g]) for g in self._jaw_geoms[0] + self._jaw_geoms[1]}
        names: set[str] = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            b1 = int(model.geom_bodyid[contact.geom1])
            b2 = int(model.geom_bodyid[contact.geom2])
            if b1 in jaw_bodies and b2 not in jaw_bodies:
                names.add(model.body(b2).name)
            elif b2 in jaw_bodies and b1 not in jaw_bodies:
                names.add(model.body(b1).name)
        return sorted(names)

    def _site_pose(self) -> tuple["Any", "Any"]:
        np = self._np
        pos = self._data.site_xpos[self._site].copy()
        rot = self._data.site_xmat[self._site].reshape(3, 3).copy()
        return pos, rot

    def _contacts_with(self, body: int) -> list[dict[str, Any]]:
        """Active MuJoCo contacts involving ``body`` (the plugin's own sensor)."""
        data, model = self._data, self._model
        out = []
        for index in range(data.ncon):
            contact = data.contact[index]
            body1 = int(model.geom_bodyid[contact.geom1])
            body2 = int(model.geom_bodyid[contact.geom2])
            if body not in (body1, body2):
                continue
            other = body2 if body1 == body else body1
            out.append(
                {
                    "other_body": model.body(other).name,
                    "geom1": model.geom(contact.geom1).name or int(contact.geom1),
                    "geom2": model.geom(contact.geom2).name or int(contact.geom2),
                    "dist_m": round(float(contact.dist), 5),
                }
            )
        return out

    def _refresh_holding(self) -> None:
        """Drop a stale ``holding`` claim when the jaws no longer hold anything.

        Jaw/cube contact and jaw-joint travel are the plugin's own sensors, so
        this keeps ``robot_state["holding"]`` (and therefore ``verify``) honest
        after a slip, without consulting any object pose.
        """
        if self._holding is None:
            return
        body = self._cube_body.get(self._holding)
        if body is None:
            self._holding = None
            return
        aperture = self._aperture_m()
        # The held object is one of this scene's 30 mm cubes, so an aperture
        # outside that band cannot be a grip on it - an open jaw that still
        # brushes a cube must not keep the claim alive.
        plausible = 0.008 <= aperture <= 0.055
        if not plausible or not self._jaw_contact(body):
            self._holding = None

    def _jaw_contact(self, body: int) -> bool:
        """True when a jaw geom touches ``body``."""
        model, data = self._model, self._data
        jaw_bodies = {int(model.geom_bodyid[g]) for g in self._jaw_geoms[0] + self._jaw_geoms[1]}
        for index in range(data.ncon):
            contact = data.contact[index]
            b1 = int(model.geom_bodyid[contact.geom1])
            b2 = int(model.geom_bodyid[contact.geom2])
            if body in (b1, b2) and ((b1 in jaw_bodies) or (b2 in jaw_bodies)):
                return True
        return False

    # -- lifecycle --------------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Rebuild the seeded scene: cubes, box, arm pose, cameras.

        Object poses are written **here only**, as scene initialisation.  The
        arm is placed at HOME through ``qpos`` + ``ctrl`` (a fresh episode has
        no motion history); all later motion goes through actuators.
        """
        np = self._np
        mujoco = self._mujoco
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        model, data = self._model, self._data
        self._episode += 1
        self._seq = 0
        self._sim_time = 0.0
        self._holding = None
        self._stopped = False
        self._last_objects = {}
        self._estimates = {}
        self._duplicates = {}

        mujoco.mj_resetData(model, data)
        data.qpos[self._qadr] = np.deg2rad(HOME)
        data.ctrl[self._actuators] = data.qpos[self._qadr]

        slots = [(0.175, -0.050), (0.245, -0.050), (0.175, 0.035), (0.245, 0.035)]
        for colour, (sx, sy) in zip(CUBE_COLORS, slots):
            jitter = rng.uniform(-0.008, 0.008, 2)
            yaw = rng.uniform(-math.pi, math.pi)
            body = self._cube_body[colour]
            joint = model.body_jntadr[body]
            adr = int(model.jnt_qposadr[joint])
            data.qpos[adr : adr + 3] = [sx + jitter[0], sy + jitter[1], CUBE_SIZE_M / 2]
            data.qpos[adr + 3 : adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]

        box_jitter = rng.uniform(-0.006, 0.006, 2)
        model.body_pos[self._box_body] = [0.225 + box_jitter[0], 0.130 + box_jitter[1], 0.0]
        mujoco.mj_forward(model, data)
        # Let the cubes settle onto the table under gravity before any capture.
        self._ramp(HOME, 30)
        mujoco.mj_forward(model, data)
        self._calibrated = False
        self._calibration = {}
        self._seed_used = int(self.seed if seed is None else int(seed))

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def stop(self) -> None:
        """Hold the current pose and refuse further skill execution."""
        self._stopped = True
        self._holding = None
        try:
            self._step(self._data.qpos[self._qadr].copy(), 2)
        except Exception:  # noqa: BLE001 - stopping must never raise
            pass

    # -- calibration ------------------------------------------------------

    def _camera_calibration(self, role: str) -> dict[str, Any]:
        """Pinhole intrinsics + extrinsics for one camera, from the MJCF model.

        On hardware this comes from a checkerboard / hand-eye procedure; here it
        is read from the compiled model, which is legitimate (it is the camera's
        true geometry, not object state) and is verified in :meth:`_do_calibrate`
        by projecting a known robot point into the rendered frame.
        """
        np = self._np
        height, width = self.image_size
        cam = self._cam[role]
        fovy = math.radians(float(self._model.cam_fovy[cam]))
        focal = height / (2.0 * math.tan(fovy / 2.0))
        return {
            "role": role,
            "camera": CAMERAS[role],
            "model": "pinhole",
            "width": width,
            "height": height,
            "fovy_deg": round(math.degrees(fovy), 3),
            "fx": round(focal, 3),
            "fy": round(focal, 3),
            "cx": width / 2.0,
            "cy": height / 2.0,
            "distortion": [],
            "cam_pos_m": np.round(self._data.cam_xpos[cam], 5).tolist(),
            "cam_rot": np.round(self._data.cam_xmat[cam].reshape(3, 3), 5).tolist(),
            "source": "mjcf_cam_fovy + forward kinematics",
        }

    @staticmethod
    def _project(calib: Mapping[str, Any], point: Sequence[float]) -> tuple[float, float, float] | None:
        """World point -> (u, v, depth). ``None`` when behind the camera."""
        np = __import__("numpy")
        rot = np.asarray(calib["cam_rot"], dtype=float)
        pos = np.asarray(calib["cam_pos_m"], dtype=float)
        local = rot.T @ (np.asarray(point, dtype=float) - pos)
        depth = -float(local[2])
        if depth <= 1e-4:
            return None
        u = calib["fx"] * float(local[0]) / depth + calib["cx"]
        v = -calib["fy"] * float(local[1]) / depth + calib["cy"]
        return u, v, depth

    @staticmethod
    def _unproject(calib: Mapping[str, Any], u: float, v: float, plane_z: float) -> "Any" | None:
        """Pixel -> world XY on a horizontal plane, from intrinsics + pose."""
        np = __import__("numpy")
        rot = np.asarray(calib["cam_rot"], dtype=float)
        pos = np.asarray(calib["cam_pos_m"], dtype=float)
        x = (u - calib["cx"]) / calib["fx"]
        y = -(v - calib["cy"]) / calib["fy"]
        ray = rot @ np.array([x, y, -1.0])
        if abs(ray[2]) < 1e-6:
            return None
        scale = (plane_z - pos[2]) / ray[2]
        if scale <= 0:
            return None
        return (pos + scale * ray)[:2]

    # -- rendering + perception ------------------------------------------

    def _ensure_renderer(self) -> "Any":
        if self._renderer is None:
            height, width = self.image_size
            self._renderer = self._mujoco.Renderer(self._model, height, width)
        return self._renderer

    def render(self, role: str) -> "Any":
        """Render one camera as a uint8 (H, W, 3) RGB array."""
        renderer = self._ensure_renderer()
        renderer.update_scene(self._data, camera=self._cam[role])
        return renderer.render().copy()

    @staticmethod
    def _drop_duplicate_detections(
        detections: Mapping[str, Mapping[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        """Drop a colour whose blob is mostly another colour's blob.

        The red and yellow thresholds overlap on warm-lit faces, so one cube can
        satisfy both: with the red cube occluded, the red rule reports the *top
        of the yellow cube* 80 mm away.  One blob is one object, so the
        lower-confidence reading is discarded and named in the observation meta
        instead of being handed to the planner as a second cube.
        """
        kept: dict[str, dict[str, Any]] = {}
        dropped: dict[str, str] = {}
        for colour in sorted(detections, key=lambda c: float(detections[c]["confidence"]), reverse=True):
            entry = dict(detections[colour])
            x0, y0, x1, y1 = entry["bbox"]
            duplicate_of = None
            for other, other_entry in kept.items():
                a0, b0, a1, b1 = other_entry["bbox"]
                overlap_x = max(0, min(x1, a1) - max(x0, a0))
                overlap_y = max(0, min(y1, b1) - max(y0, b0))
                area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
                if (overlap_x * overlap_y) / area >= 0.7:
                    duplicate_of = other
                    break
            if duplicate_of is None:
                kept[colour] = entry
            else:
                dropped[colour] = duplicate_of
        return kept, dropped

    def _detect(self, rgb: "Any", role: str, calib: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        """Colour blobs -> object estimates, without touching object state."""
        np = self._np
        height, width = rgb.shape[0], rgb.shape[1]
        scale = (height * width) / (240.0 * 320.0)
        min_px = max(12, int(45 * scale))
        max_px = int(9000 * scale)
        calib = calib or self._calibration.get(role) or self._camera_calibration(role)
        array = rgb.astype(np.int16)
        red, green, blue = array[..., 0], array[..., 1], array[..., 2]
        detections: dict[str, dict[str, Any]] = {}
        for colour, rule in _THRESHOLDS.items():
            mask = rule(red, green, blue)
            blobs = _blobs(mask, min_px, max_px)
            if not blobs:
                continue
            # A cube is ~30 mm, so its silhouette area at the measured depth is
            # predictable.  Reject blobs that are the wrong size for a cube:
            # this is what keeps the 9 cm green box out of the "green cube"
            # detection, and it is a documented failure mode of this baseline.
            best = None
            for blob in blobs:
                x0, y0, x1, y1 = blob["bbox"]
                centre_u, centre_v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                world = self._unproject(calib, centre_u, centre_v, CUBE_SIZE_M / 2)
                if world is None:
                    continue
                depth = self._depth_of(calib, world)
                expected = (calib["fx"] * CUBE_SIZE_M / max(depth, 1e-3)) ** 2
                ratio = blob["area_px"] / max(expected, 1.0)
                width = max(1, x1 - x0 + 1)
                height = max(1, y1 - y0 + 1)
                aspect = max(width, height) / float(min(width, height))
                if not (0.25 <= ratio <= 2.5) or aspect > 2.2:
                    continue
                score = abs(math.log(max(ratio, 1e-6)))
                if best is None or score < best[0]:
                    best = (score, blob, world, expected, ratio, aspect, centre_u, centre_v)
            if best is None:
                continue
            _, blob, world, expected, ratio, aspect, centre_u, centre_v = best
            x0, y0, x1, y1 = blob["bbox"]
            box_area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
            purity = float(blob["area_px"]) / float(box_area)
            entry: dict[str, Any] = {
                "id": colour,
                "label": f"{colour} cube",
                "color": colour,
                # Bounding-box centre, not the pixel centroid: thresholding
                # clips shaded faces asymmetrically, which biases a centroid.
                "pixel": [round(centre_u, 1), round(centre_v, 1)],
                "centroid_px": [round(blob["u"], 1), round(blob["v"], 1)],
                "bbox": blob["bbox"],
                "area_px": int(blob["area_px"]),
                "expected_area_px": round(float(expected), 1),
                "purity": round(purity, 3),
                # Heuristic saliency (colour purity x size agreement), NOT a
                # calibrated probability.
                "confidence": round(purity * min(1.0, min(ratio, 1.0 / ratio)), 3),
                "source": f"colour_threshold:{role}",
                "world_xy_m": np.round(world, 4).tolist(),
            }
            detections[colour] = entry
        kept, dropped = self._drop_duplicate_detections(detections)
        if role == "scene":
            self._duplicates = dropped
        return kept

    # -- perception memory ------------------------------------------------

    def _remember(self, detections: Mapping[str, Mapping[str, Any]]) -> None:
        """Store the latest *credible* estimate per colour, with its timestamp.

        A detection that jumps further than :data:`ESTIMATE_JUMP_M` without a
        confidence gain is treated as a different blob and does not overwrite
        the remembered position; the rejection is counted on the old record so
        the history stays auditable.
        """
        for colour, entry in detections.items():
            estimate = {
                "world_xy_m": [float(v) for v in entry["world_xy_m"]],
                "confidence": float(entry["confidence"]),
                "sim_time": float(self._sim_time),
                "observation_id": f"sim-{self._episode}-{self._seq:04d}",
            }
            previous = self._estimates.get(colour)
            if previous is not None:
                jump = math.dist(estimate["world_xy_m"], previous["world_xy_m"])
                if jump > ESTIMATE_JUMP_M and estimate["confidence"] <= previous["confidence"] + 0.1:
                    previous["rejected_jumps"] = int(previous.get("rejected_jumps", 0)) + 1
                    previous["last_rejected_jump_m"] = round(jump, 3)
                    continue
            self._estimates[colour] = estimate

    def _object_estimate(self, colour: str) -> dict[str, Any] | None:
        estimate = self._estimates.get(colour)
        if estimate is None:
            return None
        return {**estimate, "age_s": float(self._sim_time) - float(estimate["sim_time"])}

    def _depth_of(self, calib: Mapping[str, Any], world_xy: "Any") -> float:
        """Optical depth of a table-plane point, used to scale expected blob area."""
        np = self._np
        rot = np.asarray(calib["cam_rot"], dtype=float)
        pos = np.asarray(calib["cam_pos_m"], dtype=float)
        point = np.array([float(world_xy[0]), float(world_xy[1]), CUBE_SIZE_M / 2])
        return float(-(rot.T @ (point - pos))[2])

    # -- contract: capabilities ------------------------------------------

    def capabilities(self) -> list[Capability]:
        """Declare the granular primitives with typed, bounded arguments."""
        return [
            Capability(
                "calibrate",
                [],
                description="Measure both cameras' intrinsics/extrinsics and verify them by reprojection.",
            ),
            Capability(
                "observe",
                [],
                description="Capture a fresh, timestamped scene+wrist frame pair with perceived objects.",
            ),
            Capability(
                "move_small",
                ["dx", "dy"],
                optional_args=["dz", "wrist_flex_deg", "wrist_roll_deg"],
                arg_specs={
                    "dx": ArgSpec("dx", "number", minimum=-MAX_STEP_M, maximum=MAX_STEP_M, unit="m"),
                    "dy": ArgSpec("dy", "number", minimum=-MAX_STEP_M, maximum=MAX_STEP_M, unit="m"),
                    "dz": ArgSpec("dz", "number", minimum=-MAX_STEP_M, maximum=MAX_STEP_M, unit="m"),
                    "wrist_flex_deg": ArgSpec(
                        "wrist_flex_deg", "number", minimum=-94.0, maximum=94.0, unit="deg"
                    ),
                    "wrist_roll_deg": ArgSpec(
                        "wrist_roll_deg", "number", minimum=-157.0, maximum=163.0, unit="deg"
                    ),
                },
                description="Relative tool-point step (m) with optional wrist posture; refused before calibration.",
            ),
            Capability(
                "move_to",
                ["x", "y", "z"],
                optional_args=["wrist_flex_deg", "wrist_roll_deg", "gripper_pct"],
                arg_specs={
                    "x": ArgSpec("x", "number", minimum=WORKSPACE["x"][0], maximum=WORKSPACE["x"][1], unit="m"),
                    "y": ArgSpec("y", "number", minimum=WORKSPACE["y"][0], maximum=WORKSPACE["y"][1], unit="m"),
                    "z": ArgSpec("z", "number", minimum=WORKSPACE["z"][0], maximum=WORKSPACE["z"][1], unit="m"),
                    "wrist_flex_deg": ArgSpec(
                        "wrist_flex_deg", "number", minimum=-94.0, maximum=94.0, unit="deg"
                    ),
                    "wrist_roll_deg": ArgSpec(
                        "wrist_roll_deg", "number", minimum=-157.0, maximum=163.0, unit="deg"
                    ),
                    "gripper_pct": ArgSpec(
                        "gripper_pct", "number", minimum=0.0, maximum=100.0, unit="pct"
                    ),
                },
                description="Absolute tool-point target (m) in the workspace, one bounded step; refused before calibration.",
            ),
            Capability(
                "set_gripper",
                ["opening_pct"],
                arg_specs={
                    "opening_pct": ArgSpec("opening_pct", "number", minimum=0.0, maximum=100.0, unit="pct")
                },
                description="Drive the jaws to a commanded opening and report the measured pad gap and obstruction.",
            ),
            Capability(
                "grip",
                ["object_id"],
                optional_args=["dx", "dy", "pre_grip_pct"],
                arg_specs={
                    "object_id": ArgSpec("object_id", "object_id"),
                    "dx": ArgSpec("dx", "number", minimum=-GRIP_OFFSET_M, maximum=GRIP_OFFSET_M, unit="m"),
                    "dy": ArgSpec("dy", "number", minimum=-GRIP_OFFSET_M, maximum=GRIP_OFFSET_M, unit="m"),
                    "pre_grip_pct": ArgSpec(
                        "pre_grip_pct", "number", minimum=0.0, maximum=60.0, unit="pct"
                    ),
                },
                description="Open, align on the perceived object, close; success only when the jaws measurably stop on it.",
            ),
            Capability(
                "release",
                [],
                description="Open the jaws and report the measured jaw width.",
            ),
            Capability(
                "home",
                [],
                description="Return to the folded HOME pose through a bounded joint ramp.",
            ),
        ]

    # -- contract: observe ------------------------------------------------

    def observe(self) -> Observation:
        if self._stopped:
            raise RuntimeError("plugin stopped; no observation available")
        np = self._np
        self._refresh_holding()
        now = time.time()
        frames: dict[str, Frame] = {}
        detections: dict[str, dict[str, Any]] = {}
        wrist_detections: dict[str, dict[str, Any]] = {}
        for role in CAMERAS:
            try:
                rgb = self.render(role)
            except Exception as exc:  # pragma: no cover - platform GL failure
                frames[role] = Frame(role, "", now, status="unavailable", meta={"error": str(exc)})
                continue
            height, width = rgb.shape[0], rgb.shape[1]
            # Extrinsics are read from the current kinematics on every frame:
            # the wrist camera rides the gripper, so a snapshot taken at the
            # calibrate pose would silently mis-project every later frame.
            calib = self._camera_calibration(role)
            frames[role] = Frame(
                role,
                _data_url(rgb),
                now,
                status="ok",
                format="png",
                width=width,
                height=height,
                calibration=calib,
                meta={"camera": CAMERAS[role], "sim_time_s": round(self._sim_time, 3)},
            )
            if role == "scene":
                detections = self._detect(rgb, role, calib)
            else:
                wrist_detections = self._detect(rgb, role, calib)

        self._seq += 1
        joints = self._from_ctrl()
        tool = self._tool_point()
        objects = [detections[colour] for colour in CUBE_COLORS if colour in detections]
        self._remember(detections)
        observation = Observation(
            observation_id=f"sim-{self._episode}-{self._seq:04d}",
            frames=frames,
            objects=objects,
            zones=[],
            timestamp=now,
            robot_state={
                "joints_deg": np.round(joints, 3).tolist(),
                "gripper_pct": round(float(joints[5]), 2),
                "tool_point_m": np.round(tool, 4).tolist(),
                "holding": self._holding,
                "calibrated": self._calibrated,
                # Measured jaw state: the aperture is the pad-face gap, the
                # pinch point is where a cube would actually be gripped, and
                # contacts names whatever a jaw geom is touching right now.
                # None of this reads an object pose.
                "jaw": {
                    "aperture_mm": round(1000.0 * self._aperture_m(), 1),
                    "joint_aperture_mm": round(1000.0 * self._joint_aperture_m(), 1),
                    "closed_gap_mm": round(1000.0 * self._aperture_curve[0][1], 1),
                    "axis_world": np.round(self._jaw_axis(), 3).tolist(),
                    "pinch_point_m": np.round(self._grasp_point(), 4).tolist(),
                    "contacts": self._jaw_contact_bodies(),
                },
                "estimate_age_s": {
                    colour: round(self._sim_time - estimate["sim_time"], 2)
                    for colour, estimate in self._estimates.items()
                },
            },
            meta={
                "simulator": "mujoco",
                "scene": SCENE_FILE,
                "fps": self.fps,
                "seed": getattr(self, "_seed_used", self.seed),
                "oracle_used": False,
                "perception": "colour_threshold blobs on rendered pixels; positions back-projected",
                "detected_colors": sorted(detections),
                "wrist_detected_colors": sorted(wrist_detections),
                "duplicate_detections_rejected": dict(self._duplicates),
            },
        )
        self._last_objects = {obj["id"]: obj for obj in objects}
        self._last_observation = observation
        return observation

    # -- contract: execute ------------------------------------------------

    def execute(self, action: str, args: Mapping[str, Any] | None = None) -> SkillResult:
        args = {} if args is None else dict(args)
        if self._stopped:
            return SkillResult("failed", "stopped")
        handlers = {
            "calibrate": self._do_calibrate,
            "observe": self._do_observe,
            "move_small": self._do_move_small,
            "move_to": self._do_move_to,
            "set_gripper": self._do_set_gripper,
            "grip": self._do_grip,
            "release": self._do_release,
            "home": self._do_home,
        }
        handler = handlers.get(action)
        if handler is None:
            return SkillResult("failed", f"unknown_action:{action}")
        started = time.monotonic()
        try:
            result = handler(args)
        except ContractError as exc:  # a handler produced contract-invalid data
            return SkillResult("failed", f"result_contract_error:{exc}")
        except (KeyError, TypeError, ValueError) as exc:
            return SkillResult("failed", f"invalid_args:{exc}")
        return SkillResult(
            status=result.status,
            reason=result.reason,
            data=result.data,
            duration_s=round(time.monotonic() - started, 4),
            retryable=result.retryable,
        )

    def _require_calibrated(self) -> SkillResult | None:
        if not self._calibrated:
            return SkillResult("failed", "not_calibrated", retryable=True)
        return None

    def _do_calibrate(self, args: Mapping[str, Any]) -> SkillResult:
        np = self._np
        report: dict[str, Any] = {}
        ok = True
        tool = self._tool_point()
        for role in CAMERAS:
            calib = self._camera_calibration(role)
            self._calibration[role] = calib
            projected = self._project(calib, tool)
            entry: dict[str, Any] = {"fx": calib["fx"], "fy": calib["fy"]}
            if projected is None:
                entry["error"] = "tool point behind camera"
                ok = False
            else:
                u, v, depth = projected
                entry["tool_pixel"] = [round(u, 1), round(v, 1)]
                entry["depth_m"] = round(depth, 4)
                if role == "scene":
                    # Verify against the rendered image: the projected point must
                    # land on arm-coloured pixels (the arm is turquoise).
                    rgb = self.render(role).astype(np.int16)
                    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
                    mask = (b > r + 25) & (g > r + 25) & (g > 60)
                    ys, xs = np.nonzero(mask)
                    if len(xs) == 0:
                        entry["reprojection_px"] = None
                        entry["error"] = "no arm pixels rendered"
                        ok = False
                    else:
                        distance = float(np.min(np.hypot(xs - u, ys - v)))
                        entry["reprojection_px"] = round(distance, 2)
                        if distance > 10.0:
                            entry["error"] = f"reprojection {distance:.1f}px > 10px"
                            ok = False
                else:
                    width, height = calib["width"], calib["height"]
                    inside = 0 <= u < width and 0 <= v < height
                    entry["inside_image"] = bool(inside)
                    entry["offset_from_center_px"] = round(
                        float(math.hypot(u - calib["cx"], v - calib["cy"])), 2
                    )
                    if not inside:
                        entry["error"] = "tool point outside wrist image"
                        ok = False
            report[role] = entry

        self._calibrated = bool(ok)
        data = {"cameras": report, "calibrated": self._calibrated}
        if not ok:
            return SkillResult("failed", "calibration_verification_failed", data=data, retryable=True)
        return SkillResult("success", data=data)

    def _do_observe(self, args: Mapping[str, Any]) -> SkillResult:
        observation = self.observe()
        return SkillResult(
            "success",
            data={
                "observation_id": observation.observation_id,
                "roles": sorted(observation.frames),
                "detected_colors": sorted(self._last_objects),
            },
        )

    def _do_home(self, args: Mapping[str, Any]) -> SkillResult:
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        self._holding = None
        self._ramp(HOME, 40)
        error = float(self._np.linalg.norm(self._from_ctrl()[:5] - self._np.asarray(HOME[:5])))
        if error > 4.0:
            return SkillResult("failed", f"home_error_deg={error:.1f}", retryable=True)
        return SkillResult("success", data={"max_deg_error": round(error, 2)})

    def _ik(self, target: Sequence[float], start: Sequence[float], preserve_orientation: bool = False) -> tuple["Any", float]:
        """Damped-least-squares position IK on a scratch MjData.

        Only the three proximal joints move; wrist flex/roll are held at the
        given start values so the caller controls the tool orientation.  The
        live ``data`` is never written here - solving on a copy is what keeps
        the arm from snapping into an object.
        """
        np = self._np
        mujoco = self._mujoco
        model, data, scratch = self._model, self._data, self._ik_data
        q = np.asarray(start, dtype=float).copy()

        # Store initial wrist orientation for compensation
        if preserve_orientation:
            scratch.qpos[:] = data.qpos
            scratch.qpos[self._qadr[:5]] = np.deg2rad(q[:5])
            scratch.qvel[:] = 0.0
            mujoco.mj_forward(model, scratch)
            initial_wrist_roll = q[4]

        error = float("inf")
        for _ in range(220):
            scratch.qpos[:] = data.qpos
            scratch.qpos[self._qadr[:5]] = np.deg2rad(q[:5])
            scratch.qvel[:] = 0.0
            mujoco.mj_forward(model, scratch)
            point = scratch.site_xpos[self._site]
            error = float(np.linalg.norm(np.asarray(target) - point))
            if error < 5e-4:
                break
            mujoco.mj_jac(model, scratch, self._jacp, self._jacr, point, self._site_body)
            jac = self._jacp[:, self._dof]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.003 * np.eye(3), np.asarray(target) - point)
            q[:3] = np.clip(q[:3] + np.rad2deg(np.clip(delta, -0.02, 0.02)), [-110.0, -100.0, -96.8], [110.0, 100.0, 96.8])

            # Simple orientation compensation: adjust wrist roll to counter elbow/shoulder movements
            if preserve_orientation:
                # Recalculate current orientation after joint movement
                scratch.qpos[:] = data.qpos
                scratch.qpos[self._qadr[:5]] = np.deg2rad(q[:5])
                scratch.qvel[:] = 0.0
                mujoco.mj_forward(model, scratch)

                # Simple heuristic: compensate for orientation drift with wrist roll
                orientation_drift_compensation = (q[0] - start[0]) * 0.1 + (q[1] - start[1]) * 0.1
                q[4] = initial_wrist_roll - orientation_drift_compensation
                q[4] = np.clip(q[4], -45.0, 45.0)  # Wrist roll limits
        return q, error

    def _move_towards(self, goal: "Any", q: "Any", steps: int = 4, preserve_orientation: bool = False) -> tuple["Any", float]:
        """Closed-loop: command joint targets, re-measure the tool, correct, repeat.

        Returns the last commanded joint vector and the final measured distance
        to ``goal``.  Position servos lag and gravity sags the arm, so the
        servo command is corrected from the *measured* tool point each round
        instead of trusting the IK solution once.
        """
        np = self._np
        best = float("inf")
        for _ in range(steps):
            tool = self._tool_point()
            site = self._data.site_xpos[self._site].copy()
            q, _ = self._ik(site + (goal - tool), q, preserve_orientation=preserve_orientation)
            self._ramp(q, 8)
            # Hold the final target briefly so the reading is not servo lag.
            self._step(self._to_ctrl(q), 4)
            best = float(np.linalg.norm(goal - self._tool_point()))
            if best < 0.002:
                break
        return q, best

    def _do_move_small(self, args: Mapping[str, Any]) -> SkillResult:
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        np = self._np
        try:
            dx = float(args["dx"])
            dy = float(args["dy"])
        except (KeyError, TypeError, ValueError):
            return SkillResult("failed", "invalid_args:dx,dy")
        dz = float(args.get("dz", 0.0) or 0.0)
        if any(not math.isfinite(v) for v in (dx, dy, dz)):
            return SkillResult("failed", "invalid_args:non_finite")
        if max(abs(dx), abs(dy), abs(dz)) > MAX_STEP_M + 1e-9:
            return SkillResult("failed", f"step_too_large:max={MAX_STEP_M}m")

        goal = self._tool_point() + np.array([dx, dy, dz])
        for axis, (low, high) in WORKSPACE.items():
            value = float(goal["xyz".index(axis)])
            if not (low <= value <= high):
                return SkillResult("failed", f"out_of_bounds:{axis}={value:.3f} not in [{low},{high}]")

        requested_flex = args.get("wrist_flex_deg")
        requested_roll = args.get("wrist_roll_deg")
        q = self._from_ctrl().copy()
        if requested_roll is not None:
            q[4] = float(requested_roll)
        if requested_flex is not None:
            candidates = [float(requested_flex)]
        else:
            # The arm cannot reach every point from every wrist posture (joint
            # limits), so pick the posture that actually converges.  Reported
            # back as ``wrist_flex_deg``; the caller's request is never silently
            # overridden when it is explicit.
            candidates = [float(q[3])] + [f for f in (85.0, 70.0, 50.0, 20.0) if abs(f - float(q[3])) > 1.0]

        attempts: list[dict[str, Any]] = []
        best_remaining = float("inf")
        chosen: dict[str, Any] | None = None
        for flex in candidates:
            q[3] = flex
            q, remaining = self._move_towards(goal, q)
            attempts.append({"wrist_flex_deg": flex, "remaining_mm": round(1000 * remaining, 2)})
            if remaining < best_remaining:
                best_remaining = remaining
                chosen = {"wrist_flex_deg": flex, "remaining_mm": round(1000 * remaining, 2)}
            if remaining < 0.002:
                break

        final = self._tool_point()
        remaining = float(np.linalg.norm(goal - final))
        data = {
            "goal_tool_m": np.round(goal, 4).tolist(),
            "tool_m": np.round(final, 4).tolist(),
            "remaining_mm": round(1000 * remaining, 2),
            "posture_attempts": attempts,
            "posture_used": chosen,
            "joints_deg": np.round(self._from_ctrl(), 2).tolist(),
        }
        if remaining > 0.008:
            reason = "unreachable" if min(a["remaining_mm"] for a in attempts) > 20.0 else (
                f"positioning_error_mm={1000 * remaining:.1f}"
            )
            return SkillResult("failed", reason, data=data, retryable=True)
        return SkillResult("success", data=data)

    def _servo_pinch(self, target_xy: "Any", *, max_step_m: float = 0.02, rounds: int = 2) -> dict[str, Any]:
        """Drive the measured pinch point to ``target_xy``, keeping its height.

        A Cartesian step on the tool point also rotates the wrist chain, which
        moves the pad midpoint vertically by a few millimetres (measured: 8 mm
        for a 3 mm lateral step).  Re-measuring after each bounded step and
        correcting again removes that coupling instead of pretending it is not
        there.
        """
        np = self._np
        before = self._grasp_point().copy()
        height = float(before[2])
        applied = 0.0
        budget = float(max_step_m)
        for _ in range(max(1, int(rounds))):
            pinch = self._grasp_point()
            delta = np.array([float(target_xy[0]) - pinch[0], float(target_xy[1]) - pinch[1], 0.0])
            if float(np.linalg.norm(delta[:2])) <= 0.0015 or budget <= 1e-4:
                break
            norm = float(np.linalg.norm(delta))
            step = delta * (min(norm, budget) / norm)
            step[2] = float(np.clip(height - float(pinch[2]), -budget, budget))
            self._move_towards(pinch + step, self._from_ctrl())
            applied += float(np.linalg.norm(step))
            budget -= min(norm, budget)
        after = self._grasp_point()
        return {
            "applied_mm": round(1000 * applied, 1),
            "before_mm": round(1000 * float(np.linalg.norm(before[:2] - np.asarray(target_xy)[:2])), 1),
            "after_mm": round(1000 * float(np.linalg.norm(after[:2] - np.asarray(target_xy)[:2])), 1),
        }

    def _do_move_to(self, args: Mapping[str, Any]) -> SkillResult:
        """Absolute tool-point step: the caller names a point, not a delta."""
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        np = self._np
        try:
            target = np.array([float(args["x"]), float(args["y"]), float(args["z"])], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return SkillResult("failed", "invalid_args:x,y,z")
        if not np.all(np.isfinite(target)):
            return SkillResult("failed", "invalid_args:non_finite")
        for axis, (low, high) in WORKSPACE.items():
            value = float(target["xyz".index(axis)])
            if not (low <= value <= high):
                return SkillResult("failed", f"out_of_bounds:{axis}={value:.3f} not in [{low},{high}]")
        current = self._tool_point()
        delta = target - current
        if float(np.max(np.abs(delta))) > MAX_STEP_M + 1e-9:
            return SkillResult(
                "failed",
                f"step_too_large:{float(np.max(np.abs(delta))):.3f}m>max={MAX_STEP_M}m",
                data={"target_m": np.round(target, 4).tolist(), "tool_m": np.round(current, 4).tolist()},
            )

        q = self._from_ctrl().copy()
        try:
            if args.get("wrist_roll_deg") is not None:
                q[4] = float(args["wrist_roll_deg"])
            if args.get("wrist_flex_deg") is not None:
                q[3] = float(args["wrist_flex_deg"])
            if args.get("gripper_pct") is not None:
                q[5] = float(args["gripper_pct"])
        except (TypeError, ValueError):
            return SkillResult("failed", "invalid_args:wrist/gripper")
        if not np.all(np.isfinite(q)):
            return SkillResult("failed", "invalid_args:non_finite")

        q, _ = self._move_towards(target, q)
        final = self._tool_point()
        remaining = float(np.linalg.norm(target - final))
        data = {
            "target_m": np.round(target, 4).tolist(),
            "tool_m": np.round(final, 4).tolist(),
            "remaining_mm": round(1000 * remaining, 2),
            "joints_deg": np.round(self._from_ctrl(), 2).tolist(),
            "aperture_mm": round(1000 * self._aperture_m(), 1),
        }
        if remaining > 0.008:
            reason = "unreachable" if remaining > 0.02 else f"positioning_error_mm={1000 * remaining:.1f}"
            return SkillResult("failed", reason, data=data, retryable=True)
        return SkillResult("success", data=data)

    def _do_set_gripper(self, args: Mapping[str, Any]) -> SkillResult:
        """Aperture control: command an opening and report what the jaw measured.

        Success means the motion was executed, not that the jaw reached the
        command: a cube between the fingers legitimately stops it short, and
        that obstruction is reported as ``blocked_mm`` instead of being hidden
        in a success flag.
        """
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        try:
            pct = float(args["opening_pct"])
        except (KeyError, TypeError, ValueError):
            return SkillResult("failed", "invalid_args:opening_pct")
        if not math.isfinite(pct) or not (0.0 <= pct <= 100.0):
            return SkillResult("failed", "invalid_args:opening_pct")

        self._ramp([*self._from_ctrl()[:5], pct], 30)
        reached = float(self._from_ctrl()[5])
        commanded_aperture = float(
            self._np.interp(pct, [c[0] for c in self._aperture_curve], [c[1] for c in self._aperture_curve])
        )
        # How much further open the jaw is than commanded: zero in free air,
        # the object's width when something is pinched.
        obstruction_m = max(0.0, self._joint_aperture_m() - commanded_aperture)
        data = {
            "commanded_pct": round(pct, 2),
            "reached_pct": round(reached, 2),
            "aperture_mm": round(1000 * self._aperture_m(), 1),
            "joint_aperture_mm": round(1000 * self._joint_aperture_m(), 1),
            "commanded_aperture_mm": round(1000 * commanded_aperture, 1),
            "blocked_mm": round(1000 * obstruction_m, 1),
            "held_width_mm": round(1000 * self._blocked_m(), 1),
            "blocked": bool(obstruction_m > 0.003),
            "jaw_contacts": self._jaw_contact_bodies(),
            "measurement": "pad-face gap (geom distance) + gripper encoder, no object pose used",
        }
        # A close that measurably traps a cube is a hold, even without the
        # ``grip`` skill: encoder obstruction + jaw/cube contact are sensors,
        # not an assumption.  Anything else re-checks the previous claim.
        held = [colour for colour, body in CUBE_BODY.items() if body in data["jaw_contacts"]]
        if obstruction_m > 0.004 and len(held) == 1:
            self._holding = held[0]
        else:
            self._refresh_holding()
        data["holding"] = self._holding
        return SkillResult("success", data=data)

    def _do_grip(self, args: Mapping[str, Any]) -> SkillResult:
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        np = self._np
        object_id = str(args.get("object_id", "")).strip()
        if object_id not in CUBE_COLORS:
            return SkillResult("failed", f"unknown_object:{object_id}")
        if self._holding is not None:
            return SkillResult("failed", f"already_holding:{self._holding}")
        perception = self._object_estimate(object_id)
        if perception is None:
            return SkillResult("failed", f"not_perceived:{object_id}", retryable=True)
        age_s = float(perception["age_s"])
        if age_s > PERCEPTION_MAX_AGE_S:
            return SkillResult(
                "failed",
                f"stale_perception:{object_id} age_s={age_s:.1f}",
                data={"estimate_age_s": round(age_s, 2)},
                retryable=True,
            )
        try:
            dx = float(args.get("dx", 0.0) or 0.0)
            dy = float(args.get("dy", 0.0) or 0.0)
            pre_grip = float(args.get("pre_grip_pct", PRE_GRIP_PCT) or PRE_GRIP_PCT)
        except (TypeError, ValueError):
            return SkillResult("failed", "invalid_args:dx,dy,pre_grip_pct")
        if any(not math.isfinite(v) for v in (dx, dy, pre_grip)):
            return SkillResult("failed", "invalid_args:non_finite")
        if max(abs(dx), abs(dy)) > GRIP_OFFSET_M + 1e-9:
            return SkillResult("failed", f"offset_too_large:max={GRIP_OFFSET_M}m")
        pre_grip = min(60.0, max(0.0, pre_grip))

        # The perceived cube centre is the aim point; dx/dy let the caller
        # correct a known perception bias without inventing coordinates.
        target = np.array(
            [perception["world_xy_m"][0] + dx, perception["world_xy_m"][1] + dy, CUBE_SIZE_M / 2.0]
        )
        pinch = self._grasp_point()
        planar_before = float(np.linalg.norm(target[:2] - pinch[:2]))
        dz = float(target[2] - pinch[2])
        # Reach guard: how far the perceived cube centre is from the measured
        # pinch point, before any jaw motion.
        if planar_before > 0.045 or abs(dz) > 0.05:
            return SkillResult(
                "failed",
                f"out_of_reach:{object_id} planar_mm={1000 * planar_before:.1f} dz_mm={1000 * dz:.1f}",
                data={"estimate_age_s": round(age_s, 2), "pinch_point_m": np.round(pinch, 4).tolist()},
                retryable=True,
            )

        # A closed jaw cannot enter a 30 mm cube: open to the approach aperture
        # first.  The arm does *not* move on its own: an unrequested correction
        # near the cube is motion the caller did not ask for.  When the caller
        # does ask for a lateral offset it is servoed closed-loop on the
        # measured pinch point, not on the jaw-tip control point.
        if self._aperture_m() < 0.040:
            # Only move the jaws if they could not admit the cube; an unnecessary
            # open/close next to the target is free to knock it over.
            self._ramp([*self._from_ctrl()[:5], pre_grip], 25)
        alignment = {"before_mm": round(1000 * planar_before, 1), "applied_mm": 0.0,
                     "after_mm": round(1000 * planar_before, 1)}
        if max(abs(dx), abs(dy)) > 5e-4:
            alignment = self._servo_pinch(target[:2])

        aperture_before = self._aperture_m()
        self._ramp([*self._from_ctrl()[:5], 0.0], 40)
        aperture_after = self._aperture_m()
        body = self._cube_body[object_id]
        touching = self._jaw_contact(body)
        contacts = self._contacts_with(body)
        # Object-width estimate from the encoder: how far the joint stopped
        # short of the free closed gap.  It cannot collapse while a cube is
        # still between the fingers, unlike a spacing between geom proxies.
        held_width_m = self._blocked_m()
        grasped = bool(touching and held_width_m >= 0.004)
        data = {
            "object_id": object_id,
            "estimate_world_xy_m": [round(float(v), 4) for v in perception["world_xy_m"]],
            "estimate_age_s": round(age_s, 2),
            "offset_m": [round(dx, 4), round(dy, 4)],
            "alignment": alignment,
            "pre_grip_pct": round(pre_grip, 1),
            # ``gap_before_mm``/``gap_after_mm`` are kept as aliases for older
            # callers; they are now the measured pad-face gap, not a tip-spacing
            # proxy that could shrink below the real opening.
            "gap_before_mm": round(1000 * aperture_before, 1),
            "gap_after_mm": round(1000 * aperture_after, 1),
            "aperture_before_mm": round(1000 * aperture_before, 1),
            "aperture_after_mm": round(1000 * aperture_after, 1),
            "joint_aperture_mm": round(1000 * self._joint_aperture_m(), 1),
            "held_width_mm": round(1000 * held_width_m, 1),
            "jaw_travel_pct": round(float(self._from_ctrl()[5]), 1),
            "jaw_axis_world": np.round(self._jaw_axis(), 3).tolist(),
            "contacts": contacts[:6],
            "contact_count": len(contacts),
            "jaw_contacts": self._jaw_contact_bodies(),
            "grasped": grasped,
            "measurement": "gripper encoder (held width) + jaw/cube MuJoCo contacts; no object pose used",
        }
        if grasped:
            self._holding = object_id
            return SkillResult("success", data=data)
        if not touching:
            # Nothing is between the fingers: the arm is stationary and the jaws
            # are at their limit, so a corrected retry is safe (and pointless
            # without one, which is why the reason names the pose problem).
            return SkillResult("failed", "jaw_closed_empty", data=data, retryable=True)
        # The cube was touched but the jaw still reached its closed limit: it
        # slipped out of the grip.  Repeating the same close would push a cube
        # that is already moving; that needs a new approach, not a retry.
        return SkillResult("failed", "jaw_closed_through_contact", data=data, retryable=False)

    def _do_release(self, args: Mapping[str, Any]) -> SkillResult:
        blocked = self._require_calibrated()
        if blocked:
            return blocked
        if self._holding is None:
            return SkillResult("failed", "nothing_held")
        held = self._holding
        aperture_before = self._aperture_m()
        held_width_m = self._blocked_m()
        self._ramp([*self._from_ctrl()[:5], 100.0], 35)
        aperture_after = self._aperture_m()
        body = self._cube_body[held]
        touching = self._jaw_contact(body)
        self._holding = None
        data = {
            "released": held,
            "gap_before_mm": round(1000 * aperture_before, 1),
            "gap_after_mm": round(1000 * aperture_after, 1),
            "aperture_before_mm": round(1000 * aperture_before, 1),
            "aperture_after_mm": round(1000 * aperture_after, 1),
            "held_width_mm": round(1000 * held_width_m, 1),
            "jaw_contacts": self._jaw_contact_bodies(),
            "still_in_contact": touching,
        }
        if touching:
            # Opening further is safe (force-limited, nothing is squeezed), so a
            # retry after the object settles is allowed.
            return SkillResult("failed", "object_still_in_contact", data=data, retryable=True)
        return SkillResult("success", data=data)

    # -- contract: verify -------------------------------------------------

    def verify(self, goal: Any, observation: Observation | None) -> bool | None:
        """Check a goal against *observation data only* (never simulator truth).

        Supported goals::

            {"kind": "holding", "object_id": "red"}       # gripper holds it now
            {"kind": "calibrated"}                        # cameras calibrated
            {"kind": "object_visible", "object_id": "red"}

        Strings ``"holding:red"``, ``"calibrated"`` and ``"visible:red"`` are
        accepted too.  ``None`` means "cannot confirm or refute" - e.g. the
        cube is not detected, which may be occlusion rather than absence.
        """
        spec = self._normalize_goal(goal)
        if spec is None or observation is None:
            return None
        state = observation.robot_state
        if not isinstance(state, Mapping):
            return None
        if spec == ("calibrated",):
            value = state.get("calibrated")
            return bool(value) if isinstance(value, bool) else None
        if spec[0] == "holding":
            held = state.get("holding")
            if held is None:
                return False
            return held == spec[1]
        if spec[0] == "visible":
            frames_ok = all(
                isinstance(observation.frames.get(role), Frame) and observation.frames[role].is_available
                for role in CAMERAS
            )
            if not frames_ok:
                return None
            if spec[1] in observation.object_ids():
                return True
            return None  # not seen is not proof of absence
        return None

    @staticmethod
    def _normalize_goal(goal: Any) -> tuple[Any, ...] | None:
        if isinstance(goal, str):
            text = goal.strip().lower()
            if text == "calibrated":
                return ("calibrated",)
            for prefix, kind in (("holding:", "holding"), ("visible:", "visible")):
                if text.startswith(prefix):
                    value = text[len(prefix) :].strip()
                    return (kind, value) if value else None
            return None
        if isinstance(goal, Mapping):
            kind = goal.get("kind")
            if kind == "calibrated":
                return ("calibrated",)
            if kind in ("holding", "object_visible"):
                object_id = goal.get("object_id")
                if not isinstance(object_id, str) or not object_id:
                    return None
                return ("holding" if kind == "holding" else "visible", object_id)
        return None

    # -- evaluator oracle (privileged; never used by observe/execute) ------

    def oracle_object_pose(self, colour: str) -> dict[str, Any]:
        """Privileged cube pose from ``data.xpos``.  **Evaluation only.**

        The orchestrator never calls this; tests use it to score perception and
        grasp outcomes against simulator truth, which must stay separate from
        what the plugin reports as observation.
        """
        np = self._np
        body = self._cube_body[colour]
        return {
            "oracle": True,
            "body": CUBE_BODY[colour],
            "xpos_m": np.round(self._data.xpos[body], 5).tolist(),
            "quat": np.round(self._data.xquat[body], 5).tolist(),
        }

    def oracle_cubes_in_box(self) -> int:
        """Privileged count of cubes resting inside the box.  **Evaluation only.**"""
        np = self._np
        centre = self._data.xpos[self._box_body]
        rotation = self._data.xmat[self._box_body].reshape(3, 3)
        local = (self._data.xpos[[self._cube_body[c] for c in CUBE_COLORS]] - centre) @ rotation
        inside = np.all(np.abs(local[:, :2]) < 0.045, axis=1) & (local[:, 2] < 0.06)
        return int(inside.sum())

    def oracle_contacts(self) -> list[dict[str, Any]]:
        """Privileged contact list summary.  **Evaluation only.**"""
        model = self._model
        names = []
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            names.append(
                [
                    model.body(int(model.geom_bodyid[contact.geom1])).name,
                    model.body(int(model.geom_bodyid[contact.geom2])).name,
                    round(float(contact.dist), 4),
                ]
            )
        return names
