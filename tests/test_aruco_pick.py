from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from robovlm.contracts import SkillResult
from robovlm.aruco_pick import MAX_CARTESIAN_STEP_M, PickTarget, pick


class FakeSim:
    def __init__(self, *, grasp=True, verify=True, fail_move_at=None):
        self.tool = [0.20, 0.0, 0.12]
        self.pinch = list(self.tool)
        self.grasp = grasp
        self.verify_result = verify
        self.fail_move_at = fail_move_at
        self.calls = []
        self.move_steps = []
        self.observations = []
        self.verify_calls = []
        self.holding = None
        self.aperture = 2.2
        self.contacts = []
        self.held_width = 0.0

    def observe(self):
        state = {
            "calibrated": True,
            "tool_point_m": list(self.tool),
            "holding": self.holding,
            "jaw": {
                "pinch_point_m": list(self.pinch),
                "aperture_mm": self.aperture,
                "closed_gap_mm": 2.2,
                "contacts": list(self.contacts),
            },
        }
        observation = SimpleNamespace(robot_state=state, observation_id=f"fake-{len(self.observations)}")
        self.observations.append(observation)
        return observation

    def execute(self, action, args=None):
        args = {} if args is None else dict(args)
        self.calls.append((action, args))
        if action == "move_to":
            target = [float(args[k]) for k in ("x", "y", "z")]
            self.move_steps.append((list(self.tool), target))
            if any(abs(a - b) > 0.05 + 1e-8 for a, b in zip(self.tool, target)):
                return SkillResult("failed", "step_too_large", retryable=True)
            move_count = sum(name == "move_to" for name, _ in self.calls)
            if self.fail_move_at == move_count:
                return SkillResult("failed", "unreachable", retryable=True)
            self.tool = target
            self.pinch = list(target)
            return SkillResult("success", data={"tool_m": target})
        if action == "set_gripper":
            if float(args["opening_pct"]) == 0.0:
                if self.grasp:
                    self.holding = "red"
                    self.contacts = ["red_cube"]
                    self.aperture = 29.0
                    self.held_width = 26.8
                else:
                    self.holding = None
                    self.contacts = []
                    self.aperture = 2.2
                    self.held_width = 0.0
            return SkillResult(
                "success",
                data={
                    "jaw_contacts": list(self.contacts),
                    "held_width_mm": self.held_width,
                    "aperture_mm": self.aperture,
                },
            )
        return SkillResult("failed", f"unexpected_action:{action}")

    def verify(self, goal, observation):
        self.verify_calls.append((goal, observation))
        return self.verify_result and observation.robot_state["holding"] == goal["object_id"]


def target(**overrides):
    values = {
        "object_id": "red",
        "position_m": (0.20, 0.0, 0.015),
        "age_s": 0.0,
        "frame": "robot_base",
        "source": "rgb",
    }
    values.update(overrides)
    return PickTarget(**values)


def test_pick_runs_bounded_motion_close_lift_and_fresh_independent_verification():
    sim = FakeSim()

    result = pick(sim, target())

    assert result.ok, result.reason
    assert result.data["stage"] == "verified"
    actions = [name for name, _ in sim.calls]
    close_at = actions.index("set_gripper", 1)
    assert actions[0] == "set_gripper"  # open before approach
    assert all(name == "move_to" for name in actions[1:close_at])
    assert all(name == "move_to" for name in actions[close_at + 1 :])
    assert "grip" not in actions  # grip() is not an arm-motion primitive
    assert len(sim.verify_calls) == 1
    goal, verification_observation = sim.verify_calls[0]
    assert goal == {"kind": "holding", "object_id": "red"}
    assert verification_observation is sim.observations[-1]
    assert result.data["verification"]["jaw_contacts"] == ["red_cube"]
    assert result.data["verification"]["lift_m"] >= 0.05
    assert sim.move_steps
    for before, after in sim.move_steps:
        assert all(math.isfinite(value) for value in after)
        assert max(abs(a - b) for a, b in zip(before, after)) <= MAX_CARTESIAN_STEP_M + 1e-8


def test_pick_rejects_stale_wrong_frame_and_unsupported_id_before_actuation():
    for invalid in (target(age_s=3.0), target(frame="camera"), target(object_id="unknown")):
        sim = FakeSim()

        result = pick(sim, invalid)

        assert not result.ok
        assert result.data["stage"] == "validate_target"
        assert sim.calls == []


def test_pick_does_not_lift_when_close_has_no_physical_grasp_evidence():
    sim = FakeSim(grasp=False)

    result = pick(sim, target())

    assert not result.ok
    assert result.data["stage"] == "close"
    assert result.reason == "grasp_not_established"
    actions = [name for name, _ in sim.calls]
    close_index = max(i for i, action in enumerate(actions) if action == "set_gripper")
    assert "move_to" not in actions[close_index + 1 :]
    assert sim.verify_calls == []


def test_pick_rejects_failed_post_lift_verification_even_after_contact():
    sim = FakeSim(verify=False)

    result = pick(sim, target())

    assert not result.ok
    assert result.data["stage"] == "verify"
    assert result.reason.startswith("grasp_verification_failed")
    assert any(name == "move_to" for name, _ in sim.calls[2:])
    assert len(sim.verify_calls) == 1


def test_pick_stops_on_pregrasp_motion_failure_without_closing():
    sim = FakeSim(fail_move_at=1)

    result = pick(sim, target())

    assert not result.ok
    assert result.data["stage"] == "pregrasp"
    assert all(name != "set_gripper" or args.get("opening_pct") != 0.0 for name, args in sim.calls)


def test_pick_refuses_to_open_if_the_plugin_already_reports_a_held_object():
    sim = FakeSim()
    sim.holding = "blue"

    result = pick(sim, target())

    assert not result.ok
    assert result.reason == "already_holding"
    assert sim.calls == []


def test_pick_requires_an_independent_verification_api_before_actuation():
    sim = FakeSim()
    sim.verify = None

    result = pick(sim, target())

    assert not result.ok
    assert result.data["stage"] == "validate_plugin"
    assert sim.calls == []


def _sim_available():
    from robovlm import sim_so101

    if not sim_so101.available():
        return False
    try:
        sim_so101.find_asset_root()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _sim_available(), reason="MuJoCo/numpy or SO-101 assets are unavailable")
def test_real_sim_rgb_target_is_picked_and_lifted_without_grip_composite():
    from robovlm.sim_so101 import SO101SimPlugin

    plugin = SO101SimPlugin(image_size=(240, 320), seed=0)
    try:
        assert plugin.execute("calibrate").ok
        observation = plugin.observe()
        red = next(item for item in observation.objects if item["id"] == "red")
        before_z = plugin.oracle_object_pose("red")["xpos_m"][2]  # evaluator-only baseline
        result = pick(
            plugin,
            PickTarget(
                object_id="red",
                position_m=(red["world_xy_m"][0], red["world_xy_m"][1], 0.015),
                age_s=0.0,
                frame="robot_base",
                source="rgb",
            ),
        )
        after_z = plugin.oracle_object_pose("red")["xpos_m"][2]  # evaluator-only score
        assert result.ok, result.reason
        assert result.data["verification"]["holding"] == "red"
        assert after_z >= before_z + 0.04
    finally:
        plugin.close()
