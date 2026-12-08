from __future__ import annotations

import math

import pytest

from robovlm import sim_so101

from robovlm.aruco_transfer import (
    HeldObjectState, SO101TransferController, TransferConfig, choose_clearance_height, transfer_cube,
)
from robovlm.contracts import SkillResult


class FakeController:
    def __init__(self, tool=(0.20, 0.0, 0.05), holding="blue"):
        self.tool = list(tool)
        self.holding = holding
        self.actions = []
        self.stopped = False

    def read_state(self):
        return {
            "tool_point_m": list(self.tool),
            "joints_deg": [0.0, -60.0, 60.0, 35.0, 0.0, 0.0],
            "holding": self.holding,
        }

    def solve_ik(self, target_m, joints_deg):
        return list(joints_deg), 0.0

    def move_to(self, target_m):
        self.actions.append(("move_to", tuple(target_m)))
        self.tool = list(target_m)
        return SkillResult("success")

    def stop(self):
        self.stopped = True


def test_transfer_uses_clearance_bounded_motion_and_never_releases() -> None:
    controller = FakeController()
    result = transfer_cube(
        controller,
        HeldObjectState("blue", dimensions_m=(0.03, 0.03, 0.03)),
        (0.25, 0.10, 0.04),
        config=TransferConfig(max_step_m=0.04),
    )

    assert result.status == "success", result.reason
    points = [point for action, point in controller.actions if action == "move_to"]
    assert points and points[-1] == (0.25, 0.10, 0.04)
    assert max(point[2] for point in points) > 0.055
    assert all(max(abs(b - a) for a, b in zip(previous, point)) <= 0.040001
               for previous, point in zip([(0.20, 0.0, 0.05), *points[:-1]], points))
    assert all(action == "move_to" for action, _ in controller.actions)
    assert not controller.stopped
    assert result.data["holding"] == "blue"


class FaultingController(FakeController):
    def __init__(self, *, failure=None, **kwargs):
        super().__init__(**kwargs)
        self.failure = failure

    def solve_ik(self, target_m, joints_deg):
        if self.failure == "ik":
            return list(joints_deg), 0.02
        return super().solve_ik(target_m, joints_deg)

    def move_to(self, target_m):
        if self.failure == "move":
            self.actions.append(("move_to", tuple(target_m)))
            return SkillResult("failed", "injected actuator fault")
        result = super().move_to(target_m)
        if self.failure == "lost_holding":
            self.holding = None
        return result


def test_unconfirmed_held_object_is_rejected_without_motion() -> None:
    controller = FakeController(holding=None)
    result = transfer_cube(controller, HeldObjectState("blue"), (0.25, 0.10, 0.04))
    assert result.status == "failed"
    assert result.reason == "held_object_not_confirmed"
    assert controller.actions == []
    assert not controller.stopped


def test_workspace_and_ik_fail_before_any_actuator_command() -> None:
    outside = FakeController()
    result = transfer_cube(outside, HeldObjectState("blue"), (0.50, 0.10, 0.04))
    assert result.status == "failed"
    assert "out_of_bounds:x" in result.reason
    assert outside.actions == []

    unreachable = FaultingController(failure="ik")
    result = transfer_cube(unreachable, HeldObjectState("blue"), (0.25, 0.10, 0.04))
    assert result.status == "failed"
    assert result.reason.startswith("ik_unreachable:")
    assert unreachable.actions == []


def test_uncertain_actuator_failure_stops_and_fails_closed() -> None:
    controller = FaultingController(failure="move")
    result = transfer_cube(controller, HeldObjectState("blue"), (0.25, 0.10, 0.04))
    assert result.status == "failed"
    assert result.reason.startswith("move_failed:")
    assert controller.stopped
    assert result.data["stopped"] is True


def test_loss_of_holding_during_transfer_stops_and_fails_closed() -> None:
    controller = FaultingController(failure="lost_holding")
    result = transfer_cube(controller, HeldObjectState("blue"), (0.25, 0.10, 0.04))
    assert result.status == "failed"
    assert result.reason.startswith("held_object_lost:")
    assert controller.stopped


def test_destination_and_geometry_reject_non_finite_or_invalid_values() -> None:
    controller = FakeController()
    result = transfer_cube(controller, HeldObjectState("blue"), (0.25, float("nan"), 0.04))
    assert result.status == "failed"
    assert result.reason.startswith("transfer_preflight_failed:")
    assert controller.actions == []
    with pytest.raises(ValueError):
        HeldObjectState("blue", dimensions_m=(0.03, 0.03, 0.0))
    with pytest.raises(ValueError):
        TransferConfig(max_step_m=0.051)


def _sim_ready() -> bool:
    if not sim_so101.available():
        return False
    try:
        sim_so101.find_asset_root()
    except FileNotFoundError:
        return False
    return True


def _goto(plugin, target, **kwargs):
    for _ in range(10):
        tool = plugin.observe().robot_state["tool_point_m"]
        delta = [target[i] - tool[i] for i in range(3)]
        distance = math.dist(target, tool)
        if distance < 0.004:
            return True
        step = [tool[i] + delta[i] * min(0.045, distance) / distance for i in range(3)]
        result = plugin.execute("move_to", {"x": step[0], "y": step[1], "z": step[2], **kwargs})
        kwargs = {}
        if result.status != "success":
            return False
    return False


@pytest.mark.skipif(not _sim_ready(), reason="MuJoCo or SO-101 assets unavailable")
def test_real_simulator_transfer_uses_actuators_and_keeps_cube_held() -> None:
    plugin = sim_so101.SO101SimPlugin(seed=2, image_size=(120, 160))
    try:
        assert plugin.execute("calibrate", {}).status == "success"
        seen = {obj["id"]: obj for obj in plugin.observe().objects}
        assert "blue" in seen
        estimate = seen["blue"]["world_xy_m"]
        assert _goto(plugin, [estimate[0], estimate[1], 0.060],
                     wrist_flex_deg=85.0, wrist_roll_deg=90.0, gripper_pct=45.0)
        assert _goto(plugin, [estimate[0], estimate[1], 0.020])
        grip = plugin.execute("set_gripper", {"opening_pct": 0.0})
        assert grip.status == "success" and grip.data["holding"] == "blue"
        assert _goto(plugin, [estimate[0], estimate[1], 0.070], gripper_pct=0.0)

        actions = []
        original_execute = plugin.execute
        def record_execute(action, args=None):
            actions.append(action)
            return original_execute(action, args)
        plugin.execute = record_execute
        def forbidden_oracle(*args, **kwargs):
            raise AssertionError("transfer must not use object-pose oracle")
        plugin.oracle_object_pose = forbidden_oracle

        result = transfer_cube(
            SO101TransferController(plugin), HeldObjectState("blue"), (0.22, 0.125, 0.070)
        )
        assert result.status == "success", result.reason
        assert result.data["completed_waypoints"] == result.data["waypoint_count"]
        assert result.data["release_performed"] is False
        assert actions and set(actions) == {"move_to"}
        final_state = plugin.observe().robot_state
        assert final_state["holding"] == "blue"
        assert math.dist(final_state["tool_point_m"], (0.22, 0.125, 0.070)) < 0.010
    finally:
        plugin.close()


def test_clearance_includes_held_geometry_offset_and_margin() -> None:
    held = HeldObjectState("blue", center_offset_tool_m=(0.0, 0.0, 0.01))
    clearance = choose_clearance_height((0.20, 0.0, 0.05), (0.25, 0.10, 0.04), held)
    assert clearance >= 0.035 + held.conservative_radius_m + 0.020


def test_waypoint_limit_fails_before_actuation() -> None:
    controller = FakeController()
    result = transfer_cube(
        controller, HeldObjectState("blue"), (0.25, 0.10, 0.04),
        config=TransferConfig(max_waypoints=1),
    )
    assert result.status == "failed"
    assert "max_waypoints" in result.reason
    assert controller.actions == []


class ArrayLike:
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


def test_transfer_accepts_simple_array_like_geometry_and_destination() -> None:
    controller = FakeController()
    held = HeldObjectState("blue", dimensions_m=ArrayLike([0.03, 0.03, 0.03]))
    result = transfer_cube(controller, held, ArrayLike([0.25, 0.10, 0.04]))
    assert result.status == "success", result.reason
    assert result.data["destination_robot_base_m"] == [0.25, 0.10, 0.04]
