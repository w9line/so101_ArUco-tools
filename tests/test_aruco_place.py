"""Safety and interface tests for the isolated RGB-only place primitive."""

from __future__ import annotations

import time

import pytest

from robovlm.aruco_place import (
    PlacementEvidence,
    PlacementTarget,
    RGBRegionEstimate,
    verify_rgb_placement,
    place_and_release,
)
from robovlm.contracts import Frame, Observation, SkillResult


def _observation(
    observation_id: str,
    tool: tuple[float, float, float],
    *,
    objects: list[dict] | None = None,
    timestamp: float | None = None,
    calibrated: bool = True,
    holding: str | None = "red",
) -> Observation:
    stamp = time.time() if timestamp is None else timestamp
    return Observation(
        observation_id=observation_id,
        frames={"scene": Frame("scene", "data:image/png;base64,eA==", stamp, width=320, height=240)},
        objects=objects or [],
        timestamp=stamp,
        robot_state={"calibrated": calibrated, "tool_point_m": list(tool), "holding": holding},
    )


def _target(**changes) -> PlacementTarget:
    values = {
        "T_world_board": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        "center_board_m": (0.25, 0.10, 0.0),
        "half_extents_m": (0.05, 0.05),
        "release_height_m": 0.08,
        "calibration_id": "public-board-cal-1",
        "calibration_timestamp": time.time(),
        "calibration_confidence": 0.98,
        "calibration_error_m": 0.002,
    }
    values.update(changes)
    return PlacementTarget.from_board_region(**values)


class FakeController:
    """Tiny deterministic execute/observe adapter; motion is explicit."""

    def __init__(self, *, object_visible_after_open: bool = True, fail_action: str | None = None):
        self.tool = [0.20, 0.10, 0.15]
        self.open = False
        self.object_visible_after_open = object_visible_after_open
        self.fail_action = fail_action
        self.commands: list[tuple[str, dict]] = []
        self.capture = 0
        self.move_deltas: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

    def execute(self, action: str, args: dict) -> SkillResult:
        self.commands.append((action, dict(args)))
        if action == self.fail_action:
            return SkillResult("failed", f"injected_{action}_failure")
        if action == "move_to":
            before = tuple(self.tool)
            target = [float(args[k]) for k in ("x", "y", "z")]
            self.tool = target
            self.move_deltas.append((before, tuple(target)))
            return SkillResult("success", data={"tool_m": self.tool.copy(), "actuation": "position_actuator"})
        if action == "set_gripper":
            self.open = float(args["opening_pct"]) >= 90
            return SkillResult(
                "success",
                data={"reached_pct": 100.0 if self.open else 30.0, "aperture_mm": 48.0 if self.open else 20.0},
            )
        return SkillResult("failed", f"unexpected_action:{action}")

    def observe(self) -> Observation:
        self.capture += 1
        stamp = time.time()
        objects = []
        if self.open and self.object_visible_after_open:
            objects = [{
                "id": "red",
                "world_xy_m": [0.25, 0.10],
                "confidence": 0.95,
                "source": "colour_threshold:scene",
            }]
        return _observation(f"obs-{self.capture}", tuple(self.tool), objects=objects, timestamp=stamp)


def test_board_target_uses_only_the_supplied_public_transform() -> None:
    target = _target(
        T_world_board=((0, -1, 0, 0.3), (1, 0, 0, -0.1), (0, 0, 1, 0.02), (0, 0, 0, 1)),
        center_board_m=(0.10, 0.20, 0.0),
        release_height_m=0.05,
    )

    assert target.release_position_world_m == pytest.approx((0.10, 0.0, 0.07))
    assert target.source == "board_geometry"
    assert target.calibration_id == "public-board-cal-1"
    assert target.release_position_robot_base_m == pytest.approx(target.release_position_world_m)


def test_rgb_target_requires_fresh_scene_localization_and_confidence() -> None:
    observation = _observation("loc-1", (0.2, 0.0, 0.1))
    frame = observation.frames["scene"]
    estimate = RGBRegionEstimate(
        center_world_xy_m=(0.24, 0.11),
        surface_z_m=0.0,
        half_extents_m=(0.05, 0.05),
        confidence=0.94,
        localization_error_m=0.003,
        observation_id=observation.observation_id,
        frame_timestamp=frame.timestamp,
        frame_role="scene",
    )
    target = PlacementTarget.from_rgb_localization(estimate, observation, release_height_m=0.04)
    assert target.source == "rgb_localization"
    assert target.release_position_world_m == pytest.approx((0.24, 0.11, 0.04))

    stale = RGBRegionEstimate(**{**estimate.__dict__, "frame_timestamp": frame.timestamp - 30.0})
    with pytest.raises(ValueError, match="target_uncertain:stale_rgb_localization"):
        PlacementTarget.from_rgb_localization(stale, observation, release_height_m=0.04)


def test_place_moves_in_bounded_actuator_steps_opens_and_requires_two_fresh_rgb_frames() -> None:
    controller = FakeController()

    result = place_and_release(controller, _target(), "red")

    assert result.status == "success", result.reason
    assert result.reason == "placement_verified_rgb"
    actions = [action for action, _ in controller.commands]
    assert actions[-1] == "set_gripper"
    assert actions.count("move_to") >= 1
    assert controller.open is True
    assert result.verification is not None
    assert len(result.verification.observation_ids) == 2
    for before, after in controller.move_deltas:
        assert max(abs(a - b) for a, b in zip(before, after)) <= 0.04 + 1e-9


def test_uncertain_target_fails_before_any_motion() -> None:
    controller = FakeController()
    target = _target(calibration_confidence=0.4)

    result = place_and_release(controller, target, "red")

    assert result.status == "failed"
    assert result.reason == "target_uncertain:calibration_confidence"
    assert controller.commands == []


def test_motion_failure_never_opens_gripper() -> None:
    controller = FakeController(fail_action="move_to")

    result = place_and_release(controller, _target(), "red")

    assert result.status == "failed"
    assert result.reason == "motion_failed:injected_move_to_failure"
    assert all(action != "set_gripper" for action, _ in controller.commands)


def test_placement_uncertain_when_rgb_does_not_show_object_in_region() -> None:
    controller = FakeController(object_visible_after_open=False)

    result = place_and_release(controller, _target(), "red")

    assert result.status == "failed"
    assert result.reason == "verification_unknown:object_not_visible"
    assert controller.open is True
    assert result.verification is not None
    assert result.verification.confirmed is None


def test_target_localization_cannot_use_tilted_or_invalid_board_transform() -> None:
    tilted = ((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))
    with pytest.raises(ValueError, match="target_uncertain:board_not_level"):
        _target(T_world_board=tilted)


def test_missing_calibration_or_tool_feedback_fails_closed() -> None:
    class Uncalibrated(FakeController):
        def observe(self) -> Observation:
            self.capture += 1
            return _observation(f"obs-{self.capture}", tuple(self.tool), calibrated=False)

    controller = Uncalibrated()
    result = place_and_release(controller, _target(), "red")
    assert result.status == "failed"
    assert result.reason == "precondition_failed:not_calibrated"
    assert controller.commands == []


def test_verifier_is_given_rgb_only_observations_not_robot_oracle_metadata() -> None:
    controller = FakeController()
    seen: list[Observation] = []

    def rgb_only_verifier(observations, target, object_id):
        seen.extend(observations)
        ids = tuple(obs.observation_id for obs in observations)
        return PlacementEvidence(True, "custom_rgb_confirmed", "rgb", ids, (0.25, 0.10), 0.9)

    result = place_and_release(controller, _target(), "red", verifier=rgb_only_verifier)

    assert result.status == "success"
    assert len(seen) == 2
    assert all(obs.robot_state is None for obs in seen)
    assert all(obs.meta == {"placement_verification": "RGB-only"} for obs in seen)
    assert all(set(item) <= {"id", "world_xy_m", "confidence", "source"} for obs in seen for item in obs.objects)


def test_open_command_without_encoder_evidence_fails_closed() -> None:
    class UnmeasuredGripper(FakeController):
        def execute(self, action: str, args: dict) -> SkillResult:
            if action == "set_gripper":
                self.commands.append((action, dict(args)))
                return SkillResult("success", data={"commanded_pct": 100.0})
            return super().execute(action, args)

    controller = UnmeasuredGripper()
    result = place_and_release(controller, _target(), "red")

    assert result.status == "failed"
    assert result.reason == "gripper_open_unconfirmed:missing_or_insufficient_encoder_feedback"
    assert result.verification is None


def test_unconfirmed_held_object_fails_before_motion_or_release() -> None:
    class EmptyGripper(FakeController):
        def observe(self) -> Observation:
            self.capture += 1
            return _observation(f"obs-{self.capture}", tuple(self.tool), timestamp=time.time(), holding=None)

    controller = EmptyGripper()
    result = place_and_release(controller, _target(), "red")

    assert result.status == "failed"
    assert result.reason == "precondition_failed:object_not_confirmed_held"
    assert controller.commands == []


def test_rgb_verifier_returns_unknown_for_unstable_object_and_false_outside_region() -> None:
    target = _target()
    first = _observation("rgb-1", (0.2, 0.0, 0.1), objects=[{
        "id": "red", "world_xy_m": [0.25, 0.10], "confidence": 0.9,
        "source": "colour_threshold:scene",
    }])
    unstable = _observation("rgb-2", (0.2, 0.0, 0.1), objects=[{
        "id": "red", "world_xy_m": [0.28, 0.10], "confidence": 0.9,
        "source": "colour_threshold:scene",
    }])
    outside = _observation("rgb-3", (0.2, 0.0, 0.1), objects=[{
        "id": "red", "world_xy_m": [0.40, 0.10], "confidence": 0.9,
        "source": "colour_threshold:scene",
    }])

    assert verify_rgb_placement((first, unstable), target, "red").confirmed is None
    outside_result = verify_rgb_placement((first, outside), target, "red")
    assert outside_result.confirmed is False
    assert outside_result.reason == "object_outside_target_region"


def test_target_constructor_rejects_inconsistent_release_pose() -> None:
    with pytest.raises(ValueError, match="target_uncertain:release_pose_inconsistent"):
        PlacementTarget(
            release_position_world_m=(0.25, 0.10, 0.10),
            region_center_world_m=(0.25, 0.10, 0.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            normal_world=(0.0, 0.0, 1.0),
            half_extents_m=(0.05, 0.05),
            release_height_m=0.08,
            confidence=0.98,
            localization_error_m=0.002,
            localized_at=time.time(),
            source="board_geometry",
            calibration_id="cal-1",
        )


def test_contradictory_gripper_encoder_and_aperture_do_not_count_as_open() -> None:
    class ContradictoryGripper(FakeController):
        def execute(self, action: str, args: dict) -> SkillResult:
            if action == "set_gripper":
                self.commands.append((action, dict(args)))
                return SkillResult("success", data={"reached_pct": 100.0, "aperture_mm": 3.0})
            return super().execute(action, args)

    result = place_and_release(ContradictoryGripper(), _target(), "red")

    assert result.status == "failed"
    assert result.reason == "gripper_open_unconfirmed:missing_or_insufficient_encoder_feedback"
    assert result.verification is None


def test_action_report_does_not_forward_contact_or_evaluator_fields() -> None:
    class PrivilegedResultController(FakeController):
        def execute(self, action: str, args: dict) -> SkillResult:
            if action == "set_gripper":
                self.commands.append((action, dict(args)))
                self.open = True
                return SkillResult("success", data={
                    "reached_pct": 100.0,
                    "aperture_mm": 48.0,
                    "holding": "red",
                    "jaw_contacts": ["red_cube"],
                    "oracle_used": True,
                    "xpos": [0.25, 0.10, 0.015],
                })
            return super().execute(action, args)

    result = place_and_release(PrivilegedResultController(), _target(), "red")

    assert result.status == "success"
    gripper = next(record for record in result.commands if record.action == "set_gripper")
    assert gripper.data["reached_pct"] == 100.0
    assert gripper.data["aperture_mm"] == 48.0
    assert not ({"holding", "jaw_contacts", "oracle_used", "xpos"} & set(gripper.data))


def test_aruco_rgb_detection_source_is_accepted_for_placement_evidence() -> None:
    target = _target()
    observations = tuple(_observation(f"aruco-{index}", (0.2, 0.0, 0.1), objects=[{
        "id": "blue",
        "world_xy_m": [0.25, 0.10],
        "confidence": 0.85,
        "source": "aruco_rgb_known_rim_height",
    }]) for index in (1, 2))

    evidence = verify_rgb_placement(observations, target, "blue")

    assert evidence.confirmed is True
    assert evidence.reason == "placement_verified_rgb"


def test_rgb_localization_can_represent_a_rotated_bin_region() -> None:
    observation = _observation("loc-rot", (0.2, 0.0, 0.1))
    frame = observation.frames["scene"]
    estimate = RGBRegionEstimate(
        center_world_xy_m=(0.24, 0.11),
        surface_z_m=0.01,
        half_extents_m=(0.06, 0.04),
        confidence=0.92,
        localization_error_m=0.003,
        observation_id=observation.observation_id,
        frame_timestamp=frame.timestamp,
        axis_u_world=(0.0, 1.0, 0.0),
        axis_v_world=(-1.0, 0.0, 0.0),
    )

    target = PlacementTarget.from_rgb_localization(estimate, observation, release_height_m=0.04)

    assert target.axis_u_world == pytest.approx((0.0, 1.0, 0.0))
    assert target.axis_v_world == pytest.approx((-1.0, 0.0, 0.0))
    assert target.release_position_world_m == pytest.approx((0.24, 0.11, 0.05))
