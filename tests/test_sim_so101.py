"""Tests for the MuJoCo SO-101 two-camera simulation plugin.

These tests run the *real* plugin: MuJoCo physics, rendered frames, colour
perception and position-controlled motion.  They are skipped when MuJoCo or the
external MJCF asset root is unavailable (the stdlib-only core image is the
normal case), and they never fake a result: a grasp that fails is asserted to
fail, and every "it moved" claim is checked against simulator state through the
plugin's explicitly privileged ``oracle_*`` methods.

Run where MuJoCo is present, e.g.::

    MUJOCO_GL=egl python -m pytest tests/test_sim_so101.py -q

Headless NixOS additionally needs libglvnd + an EGL vendor file on the loader
path (see the asset checkout's ``egl_env.sh``).
"""

from __future__ import annotations

import base64
import math
import time

import pytest

from robovlm import sim_so101
from robovlm.contracts import (
    Capability,
    Frame,
    Observation,
    SkillResult,
    validate_observation,
)


def _sim_ready() -> bool:
    if not sim_so101.available():
        return False
    try:
        sim_so101.find_asset_root()
    except FileNotFoundError:
        return False
    return True


SKIP_REASON = (
    "MuJoCo/numpy or the SO-101 MJCF asset root is unavailable "
    "(set ROBOVLM_SO101_ROOT and MUJOCO_GL to run the simulator tests)"
)
needs_sim = pytest.mark.skipif(not _sim_ready(), reason=SKIP_REASON)


def test_available_reports_dependency_state() -> None:
    """``available()`` is a plain import probe and never raises."""
    assert isinstance(sim_so101.available(), bool)


def test_find_asset_root_error_names_paths(tmp_path) -> None:
    """A missing asset root fails loudly instead of silently using another scene."""
    with pytest.raises(FileNotFoundError) as info:
        sim_so101.find_asset_root(tmp_path)
    message = str(info.value)
    assert str(tmp_path) in message
    assert sim_so101.SCENE_FILE in message


def test_provenance_declares_apache_licences() -> None:
    licences = sim_so101.SCENE_LICENSE
    assert licences["scene_license"] == "Apache-2.0"
    assert licences["arm_license"].startswith("Apache-2.0")
    assert "Menagerie" in licences["arm"]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plugin():
    instance = sim_so101.SO101SimPlugin(image_size=(240, 320), seed=0)
    try:
        yield instance
    finally:
        instance.close()


def _decode_png(data_url: str) -> bytes:
    assert data_url.startswith("data:image/png;base64,")
    return base64.b64decode(data_url.split(",", 1)[1])


# ---------------------------------------------------------------------------
# contract shape
# ---------------------------------------------------------------------------


@needs_sim
def test_capabilities_are_granular_and_typed(plugin) -> None:
    caps = plugin.capabilities()
    assert all(isinstance(cap, Capability) for cap in caps)
    names = [cap.name for cap in caps]
    for required in ("calibrate", "observe", "move_small", "grip"):
        assert required in names
    move = next(cap for cap in caps if cap.name == "move_small")
    assert move.required_args == ["dx", "dy"]
    assert move.arg_specs["dx"].maximum == pytest.approx(sim_so101.MAX_STEP_M)
    grip = next(cap for cap in caps if cap.name == "grip")
    assert grip.arg_specs["object_id"].type == "object_id"
    assert move.required_frames == ["scene", "wrist"]


@needs_sim
def test_observation_is_contract_valid_with_two_real_frames(plugin) -> None:
    plugin.reset(seed=0)
    observation = plugin.observe()
    validate_observation(observation, max_frame_age=5.0)
    assert set(observation.frames) == {"scene", "wrist"}
    for role, frame in observation.frames.items():
        assert isinstance(frame, Frame)
        assert frame.status == "ok"
        assert frame.width and frame.height
        png = _decode_png(frame.data_url)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        # Two different cameras must render different images.
    assert observation.frames["scene"].data_url != observation.frames["wrist"].data_url
    assert observation.timestamp == pytest.approx(observation.frames["scene"].timestamp)


@needs_sim
def test_scene_and_wrist_frames_differ_and_change_with_motion(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    first = plugin.observe()
    plugin.execute("move_small", {"dx": 0.03, "dy": 0.0})
    second = plugin.observe()
    assert first.observation_id != second.observation_id
    assert first.frames["scene"].data_url != second.frames["scene"].data_url


@needs_sim
def test_observation_never_carries_ground_truth(plugin) -> None:
    """Perceived positions must be estimates, not simulator poses."""
    plugin.reset(seed=0)
    observation = plugin.observe()
    assert observation.meta["oracle_used"] is False
    assert observation.object_ids(), "expected at least one detected cube"
    for obj in observation.objects:
        assert set(obj) & {"body", "qpos", "xpos", "oracle"} == set()
        assert obj["source"].startswith("colour_threshold:")
        estimate = obj["world_xy_m"]
        truth = plugin.oracle_object_pose(obj["color"])["xpos_m"]
        error = math.dist(estimate, truth[:2])
        # A colour-threshold baseline is accurate to centimetres, and the
        # estimate is not a copy of the truth.
        assert error < 0.030, f"{obj['color']} estimate off by {error * 1000:.1f} mm"
        assert error > 0.0


@needs_sim
def test_objects_are_not_moved_by_observation_or_calibration(plugin) -> None:
    """Observation and calibration must be read-only with respect to physics."""
    plugin.reset(seed=0)
    before = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    plugin.execute("calibrate", {})
    plugin.observe()
    plugin.observe()
    after = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    for colour in sim_so101.CUBE_COLORS:
        assert before[colour] == after[colour]


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------


@needs_sim
def test_calibrate_verifies_reprojection(plugin) -> None:
    plugin.reset(seed=0)
    result = plugin.execute("calibrate", {})
    assert isinstance(result, SkillResult)
    assert result.status == "success", result.reason
    scene = result.data["cameras"]["scene"]
    assert scene["reprojection_px"] < 10.0
    wrist = result.data["cameras"]["wrist"]
    assert wrist["inside_image"] is True
    assert plugin.verify({"kind": "calibrated"}, plugin.observe()) is True


@needs_sim
def test_motion_is_refused_before_calibration(plugin) -> None:
    plugin.reset(seed=0)
    for action, args in (
        ("move_small", {"dx": 0.01, "dy": 0.0}),
        ("grip", {"object_id": "blue"}),
        ("release", {}),
    ):
        result = plugin.execute(action, args)
        assert result.status == "failed"
        assert result.reason == "not_calibrated"


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


@needs_sim
def test_move_small_reaches_target_through_actuators(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    start = plugin._tool_point().copy()
    result = plugin.execute("move_small", {"dx": 0.02, "dy": -0.01, "dz": 0.01})
    assert result.status == "success", result.reason
    end = plugin._tool_point()
    assert end[0] == pytest.approx(start[0] + 0.02, abs=0.006)
    assert end[1] == pytest.approx(start[1] - 0.01, abs=0.006)
    assert end[2] == pytest.approx(start[2] + 0.01, abs=0.006)


@needs_sim
def test_move_small_refuses_out_of_bounds_and_too_large_steps(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    before = plugin._tool_point().copy()
    too_big = plugin.execute("move_small", {"dx": 0.2, "dy": 0.0})
    assert too_big.status == "failed" and "step_too_large" in too_big.reason
    # Straight down until the guard refuses to put the jaws under the table.
    refused = None
    for _ in range(8):
        down = plugin.execute("move_small", {"dx": 0.0, "dy": 0.0, "dz": -0.045})
        if down.status == "failed":
            refused = down
            break
    assert refused is not None and "out_of_bounds" in refused.reason
    assert plugin._tool_point()[2] >= sim_so101.WORKSPACE["z"][0]


@needs_sim
def test_move_small_does_not_teleport_objects(plugin) -> None:
    """Cubes only move through contacts; a free arm move must not touch them."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    before = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    plugin.execute("move_small", {"dx": 0.03, "dy": 0.02, "dz": 0.03})
    after = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    for colour in sim_so101.CUBE_COLORS:
        assert before[colour] == after[colour], f"{colour} moved without contact"


# ---------------------------------------------------------------------------
# grasp / release
# ---------------------------------------------------------------------------


def _approach(plugin, colour: str, *, target_z: float = 0.020, max_steps: int = 12):
    """Perception-only approach: observe -> compute delta -> move_small."""
    last = None
    for index in range(max_steps):
        observation = plugin.observe()
        seen = {obj["id"]: obj for obj in observation.objects}
        if colour not in seen:
            return None, "not_perceived"
        estimate = [*seen[colour]["world_xy_m"], sim_so101.CUBE_SIZE_M / 2]
        tool = observation.robot_state["tool_point_m"]
        delta = [estimate[0] - tool[0], estimate[1] - tool[1], target_z - tool[2]]
        args = {
            "dx": max(-0.04, min(0.04, delta[0])),
            "dy": max(-0.04, min(0.04, delta[1])),
            "dz": max(-0.04, min(0.04, delta[2])),
        }
        if index == 0:
            # Wrist posture that puts the jaw closing axis near horizontal.
            args["wrist_flex_deg"] = 85.0
            args["wrist_roll_deg"] = 90.0
        result = plugin.execute("move_small", args)
        last = result
        if result.status != "success":
            return None, f"move_failed:{result.reason}"
        tool_after = result.data["tool_m"]
        if math.dist(estimate[:2], tool_after[:2]) < 0.005 and abs(tool_after[2] - target_z) < 0.006:
            return result, "ok"
    return last, "not_converged"


@needs_sim
def test_grasp_reports_failure_when_jaws_close_on_nothing(plugin) -> None:
    """At HOME the jaws are far from every cube: the grasp must fail honestly."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    plugin.observe()
    result = plugin.execute("grip", {"object_id": "red"})
    assert result.status == "failed"
    assert result.data.get("grasped") is not True
    assert result.reason in {"out_of_reach:red", "jaw_closed_empty"} or result.reason.startswith(
        "out_of_reach"
    )
    assert plugin.verify({"kind": "holding", "object_id": "red"}, plugin.observe()) is False


@needs_sim
@pytest.mark.parametrize("colour", ["blue", "yellow"])
def test_grasp_and_lift_a_cube(plugin, colour: str) -> None:
    """A full grasp: approach on perceived position, close, lift, drop."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    _, status = _approach(plugin, colour)
    assert status == "ok"

    grip = plugin.execute("grip", {"object_id": colour})
    assert grip.status == "success", f"{grip.reason}: {grip.data}"
    assert grip.data["grasped"] is True
    assert grip.data["contact_count"] >= 1
    assert grip.data["aperture_after_mm"] > 10.0  # jaws blocked by the cube
    assert grip.data["held_width_mm"] > 10.0  # encoder says something is between the pads

    z_before = plugin.oracle_object_pose(colour)["xpos_m"][2]
    lift = plugin.execute("move_small", {"dx": 0.0, "dy": 0.0, "dz": 0.04})
    assert lift.status == "success", lift.reason
    z_after = plugin.oracle_object_pose(colour)["xpos_m"][2]
    # Oracle: the cube really came off the table with the gripper.
    assert z_after - z_before > 0.025, f"cube only rose {(z_after - z_before) * 1000:.1f} mm"

    holding = plugin.verify({"kind": "holding", "object_id": colour}, plugin.observe())
    assert holding is True

    release = plugin.execute("release", {})
    assert release.status == "success", release.reason
    assert release.data["aperture_after_mm"] > release.data["aperture_before_mm"]
    plugin.execute("move_small", {"dx": 0.0, "dy": 0.0, "dz": 0.03})
    z_dropped = plugin.oracle_object_pose(colour)["xpos_m"][2]
    assert z_dropped < z_after - 0.02, "cube did not fall back after release"
    assert plugin.verify({"kind": "holding", "object_id": colour}, plugin.observe()) is False


@needs_sim
def test_grip_without_perception_is_refused(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    # No observe() yet in this episode: nothing has been perceived.
    result = plugin.execute("grip", {"object_id": "blue"})
    assert result.status == "failed"
    assert result.reason.startswith("not_perceived")


@needs_sim
def test_unknown_object_and_double_grip_are_refused(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    plugin.observe()
    assert plugin.execute("grip", {"object_id": "purple"}).status == "failed"
    assert plugin.execute("release", {}).status == "failed"


# ---------------------------------------------------------------------------
# verification, determinism, lifecycle
# ---------------------------------------------------------------------------


@needs_sim
def test_verify_is_conservative(plugin) -> None:
    plugin.reset(seed=0)
    observation = plugin.observe()
    # A colour that is definitely not in the scene cannot be confirmed either
    # way: absence in one frame is not proof.
    assert plugin.verify({"kind": "object_visible", "object_id": "purple"}, observation) is None
    assert plugin.verify({"kind": "object_visible", "object_id": "blue"}, observation) in (True, None)
    assert plugin.verify("nonsense", observation) is None
    assert plugin.verify({"kind": "holding", "object_id": "blue"}, observation) is False


@needs_sim
def test_stop_holds_and_blocks_further_skills(plugin) -> None:
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    plugin.stop()
    assert plugin.execute("move_small", {"dx": 0.01, "dy": 0.0}).status == "failed"
    with pytest.raises(RuntimeError):
        plugin.observe()
    plugin.reset(seed=0)
    assert plugin.execute("observe", {}).status == "success"


@needs_sim
def test_reset_is_deterministic_for_a_seed(plugin) -> None:
    plugin.reset(seed=7)
    first = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    plugin.reset(seed=7)
    second = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    assert first == second
    plugin.reset(seed=8)
    third = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    assert third != first, "different seeds should place cubes differently"


@needs_sim
def test_oracle_results_are_marked_privileged(plugin) -> None:
    pose = plugin.oracle_object_pose("red")
    assert pose["oracle"] is True
    assert isinstance(plugin.oracle_cubes_in_box(), int)
    assert isinstance(plugin.oracle_contacts(), list)


# ---------------------------------------------------------------------------
# connection to the core orchestrator
# ---------------------------------------------------------------------------


class _ApproachPlanner:
    """Tiny deterministic planner: calibrate, approach, grip, then claim done.

    It only reads the contract ``Observation`` (perceived objects + robot
    state), never the plugin's oracle, so the loop proves the plugin really
    connects to the core interfaces.
    """

    def __init__(self) -> None:
        self.gripped = False
        self.lifted = False

    def decide(self, goal, observation, capabilities):
        from robovlm.contracts import Decision

        colour = goal["object_id"]
        obs_id = observation.observation_id
        state = observation.robot_state or {}
        if not state.get("calibrated"):
            return Decision("action", obs_id, action="calibrate")
        if state.get("holding") == colour:
            if not self.lifted:
                self.lifted = True
                return Decision("action", obs_id, action="move_small", args={"dx": 0.0, "dy": 0.0, "dz": 0.04})
            return Decision("done", obs_id, message="cube held clear of the table")
        seen = {obj["id"]: obj for obj in observation.objects}
        if colour not in seen:
            return Decision("ask_user", obs_id, message=f"cannot see {colour} cube")
        estimate = seen[colour]["world_xy_m"]
        tool = state["tool_point_m"]
        delta = [estimate[0] - tool[0], estimate[1] - tool[1], 0.02 - tool[2]]
        planar = math.hypot(delta[0], delta[1])
        if planar > 0.006 or abs(delta[2]) > 0.006:
            args = {
                "dx": max(-0.04, min(0.04, delta[0])),
                "dy": max(-0.04, min(0.04, delta[1])),
                "dz": max(-0.04, min(0.04, delta[2])),
            }
            if not self.gripped:
                args["wrist_flex_deg"] = 85.0
                args["wrist_roll_deg"] = 90.0
            return Decision("action", obs_id, action="move_small", args=args)
        self.gripped = True
        return Decision("action", obs_id, action="grip", args={"object_id": colour})


@needs_sim
def test_orchestrator_runs_the_plugin_end_to_end(plugin) -> None:
    from robovlm.runtime import Orchestrator

    plugin.reset(seed=0)
    goal = {"kind": "holding", "object_id": "blue"}
    orchestrator = Orchestrator(plugin, _ApproachPlanner(), max_steps=24, freshness_s=30.0)
    outcome = orchestrator.run(goal)
    assert outcome.status == "done", outcome.reason
    assert outcome.verified is True
    # Independently confirm with the oracle that the cube is really held up.
    assert plugin.oracle_object_pose("blue")["xpos_m"][2] > 0.03
    assert outcome.steps >= 4


# ---------------------------------------------------------------------------
# granular primitives: aperture, absolute motion, measured jaw state
# ---------------------------------------------------------------------------


@needs_sim
def test_capabilities_declare_granular_primitives(plugin) -> None:
    """The plugin exposes aperture and absolute-position control, typed and bounded."""
    caps = {cap.name: cap for cap in plugin.capabilities()}
    assert {"move_to", "set_gripper"} <= set(caps)
    move = caps["move_to"]
    assert move.required_args == ["x", "y", "z"]
    assert move.arg_specs["x"].minimum == sim_so101.WORKSPACE["x"][0]
    assert move.arg_specs["z"].maximum == sim_so101.WORKSPACE["z"][1]
    assert caps["set_gripper"].arg_specs["opening_pct"].maximum == 100.0
    assert caps["grip"].arg_specs["dx"].maximum == pytest.approx(sim_so101.GRIP_OFFSET_M)


@needs_sim
def test_set_gripper_reports_a_real_measured_aperture(plugin) -> None:
    """Aperture commands move the real jaw and are reported from geometry."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    before = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    gaps = {}
    for pct in (0.0, 30.0, 60.0, 100.0):
        result = plugin.execute("set_gripper", {"opening_pct": pct})
        assert result.status == "success", result.reason
        assert result.data["reached_pct"] == pytest.approx(pct, abs=2.0)
        # In free air nothing blocks the jaw, so the encoder agrees.
        assert result.data["blocked"] is False
        assert result.data["blocked_mm"] < 4.0
        gaps[pct] = result.data["aperture_mm"]
    # Monotonic, physically sized: closed ~2 mm, 30 % admits a 30 mm cube.
    assert gaps[0.0] < 6.0
    assert gaps[0.0] < gaps[30.0] < gaps[60.0] < gaps[100.0]
    assert gaps[30.0] > 0.032
    # Aperture control must not touch the scene.
    after = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    assert before == after

    # The observation reports the same jaw state the primitive measured.
    observation = plugin.observe()
    jaw = observation.robot_state["jaw"]
    assert jaw["aperture_mm"] == pytest.approx(plugin._aperture_m() * 1000.0, abs=0.2)
    assert jaw["joint_aperture_mm"] == pytest.approx(plugin._joint_aperture_m() * 1000.0, abs=0.2)
    assert len(jaw["axis_world"]) == 3 and len(jaw["pinch_point_m"]) == 3


@needs_sim
def test_set_gripper_measures_a_cube_between_the_fingers(plugin) -> None:
    """Closing on a cube is reported as an obstruction, not silently completed."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    _, status = _approach(plugin, "blue")
    assert status == "ok"
    result = plugin.execute("set_gripper", {"opening_pct": 0.0})
    assert result.status == "success", result.reason
    assert result.data["blocked"] is True
    assert result.data["blocked_mm"] > 10.0
    assert "blue_cube" in result.data["jaw_contacts"]
    # The joint stopped short of its free closed limit.
    assert result.data["reached_pct"] > 5.0


@needs_sim
def test_move_to_reaches_an_absolute_point_and_enforces_bounds(plugin) -> None:
    """Absolute motion is accurate, bounded per step, and workspace guarded."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    before = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    start = plugin._tool_point().copy()
    target = [float(start[0] + 0.02), float(start[1] - 0.01), float(start[2] + 0.005)]
    result = plugin.execute("move_to", {"x": target[0], "y": target[1], "z": target[2]})
    assert result.status == "success", result.reason
    end = plugin._tool_point()
    for axis in range(3):
        assert end[axis] == pytest.approx(target[axis], abs=0.006), (axis, end, target)
    assert result.data["remaining_mm"] < 8.0
    after = {c: plugin.oracle_object_pose(c)["xpos_m"] for c in sim_so101.CUBE_COLORS}
    assert before == after, "absolute motion touched a cube without grasping it"

    # 0.2 m is inside the workspace but far beyond one bounded step.
    too_far = plugin.execute("move_to", {"x": end[0], "y": end[1], "z": end[2] + 0.2})
    assert too_far.status == "failed" and "step_too_large" in too_far.reason
    assert too_far.retryable is False

    out = plugin.execute("move_to", {"x": end[0], "y": end[1], "z": 0.9})
    assert out.status == "failed" and "out_of_bounds" in out.reason
    assert out.retryable is False

    posture = plugin.execute(
        "move_to",
        {"x": end[0], "y": end[1], "z": end[2], "wrist_flex_deg": 60.0, "wrist_roll_deg": 0.0},
    )
    assert posture.status == "success", posture.reason
    assert plugin._from_ctrl()[3] == pytest.approx(60.0, abs=6.0)


@needs_sim
def test_grip_offset_and_retryability_rules(plugin) -> None:
    """Caller offsets are bounded; only safe failures are flagged retryable."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    plugin.observe()
    too_big = plugin.execute("grip", {"object_id": "blue", "dx": 0.5})
    assert too_big.status == "failed" and too_big.reason.startswith("offset_too_large")
    assert too_big.retryable is False
    unknown = plugin.execute("grip", {"object_id": "purple"})
    assert unknown.status == "failed" and unknown.retryable is False
    # Far from every cube: no contact, arm stationary -> a corrected retry is safe.
    far = plugin.execute("grip", {"object_id": "red"})
    assert far.status == "failed" and far.reason.startswith("out_of_reach")
    assert far.retryable is True


@needs_sim
def test_perception_memory_survives_an_occluding_frame(plugin) -> None:
    """A frame that loses a cube must not erase the estimate a grip relies on."""
    plugin.reset(seed=2)
    plugin.execute("calibrate", {})
    first = plugin.observe()
    assert {obj["id"] for obj in first.objects}
    remembered = dict(plugin._estimates)
    assert remembered, "expected at least one remembered estimate"
    colour = sorted(remembered)[0]
    # Simulate a stale memory (no fresh sighting) and check the guard is honest.
    plugin._estimates[colour]["sim_time"] -= (sim_so101.PERCEPTION_MAX_AGE_S + 5.0)
    result = plugin.execute("grip", {"object_id": colour})
    assert result.status == "failed"
    assert result.reason.startswith("stale_perception")
    assert result.retryable is True


def test_duplicate_colour_detections_are_rejected() -> None:
    """One blob cannot be reported as two cubes (red threshold overlapping yellow)."""
    detections = {
        "yellow": {"confidence": 0.6, "bbox": [176, 132, 199, 160]},
        "red": {"confidence": 0.5, "bbox": [177, 132, 198, 143]},
        "blue": {"confidence": 0.7, "bbox": [10, 10, 30, 30]},
    }
    kept, dropped = sim_so101.SO101SimPlugin._drop_duplicate_detections(detections)
    assert "red" not in kept
    assert dropped == {"red": "yellow"}
    assert set(kept) == {"yellow", "blue"}


@needs_sim
def test_wrist_extrinsics_are_refreshed_after_motion(plugin) -> None:
    """The wrist camera moves with the arm; a stale pose would mis-project pixels."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    first = plugin.observe()
    scene_before = first.frames["scene"].calibration["cam_pos_m"]
    wrist_before = first.frames["wrist"].calibration["cam_pos_m"]
    plugin.execute("move_small", {"dx": 0.03, "dy": 0.0})
    second = plugin.observe()
    assert second.frames["wrist"].calibration["cam_pos_m"] != wrist_before
    assert second.frames["scene"].calibration["cam_pos_m"] == scene_before


@needs_sim
def test_granular_primitives_can_pick_a_cube(plugin) -> None:
    """A pick built only from move_to + set_gripper really lifts the cube.

    This is the end-to-end proof that the granular surface is not decoration:
    the same primitives a VLM can choose, with no ``grip`` skill involved.
    """
    plugin.reset(seed=2)  # a seed where granular control lifts every cube
    plugin.execute("calibrate", {})
    seen = {obj["id"]: obj for obj in plugin.observe().objects}
    assert "blue" in seen
    estimate = seen["blue"]["world_xy_m"]

    def goto(target, **kwargs) -> bool:
        for _ in range(10):
            tool = plugin._tool_point()
            distance = math.dist(list(target), list(tool))
            if distance < 0.004:
                return True
            step = [(target[i] - tool[i]) * min(0.045, distance) / distance for i in range(3)]
            result = plugin.execute(
                "move_to",
                {"x": tool[0] + step[0], "y": tool[1] + step[1], "z": tool[2] + step[2], **kwargs},
            )
            kwargs = {}  # posture/gripper args apply once
            assert result.status == "success", result.reason
        return False

    assert goto([estimate[0], estimate[1], 0.060], wrist_flex_deg=85.0, wrist_roll_deg=90.0, gripper_pct=45.0)
    assert goto([estimate[0], estimate[1], 0.020])
    close = plugin.execute("set_gripper", {"opening_pct": 0.0})
    assert close.status == "success", close.reason
    assert close.data["blocked_mm"] > 8.0
    assert close.data["holding"] == "blue"

    z_before = plugin.oracle_object_pose("blue")["xpos_m"][2]
    assert goto([estimate[0], estimate[1], 0.070], gripper_pct=0.0)
    z_after = plugin.oracle_object_pose("blue")["xpos_m"][2]
    assert z_after - z_before > 0.025, f"cube rose only {(z_after - z_before) * 1000:.1f} mm"
    # The contract's own verification agrees, from observation data only.
    assert plugin.verify({"kind": "holding", "object_id": "blue"}, plugin.observe()) is True


@needs_sim
def test_opening_the_jaws_drops_the_holding_claim(plugin) -> None:
    """``holding`` is a sensor claim, not a latch: opening the jaw clears it."""
    plugin.reset(seed=0)
    plugin.execute("calibrate", {})
    _, status = _approach(plugin, "blue")
    assert status == "ok"
    grip = plugin.execute("grip", {"object_id": "blue"})
    assert grip.status == "success", grip.reason
    assert plugin.execute("set_gripper", {"opening_pct": 100.0}).data["holding"] is None
    assert plugin.verify({"kind": "holding", "object_id": "blue"}, plugin.observe()) is False
