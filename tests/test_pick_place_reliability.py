"""Regression tests for the measured pick/box-place reliability failures.

Each test pins one root cause found in ``runs/action_tools_50_each_validated``:

* ``pick`` TARGET_UNREACHABLE at ``grasp_approach``: the descent waypoint
  residual was measured against the *pinch* point while the commanded goal was
  the *tool* point, so a 10-18 mm kinematic offset was reported as an IK
  failure even though the pinch point was within 0.5 mm of the waypoint.
* ``place`` POSE_UNCERTAIN: the bin was rejected whenever the front-camera
  bbox fit residual exceeded 12 px, although the fitted centre was still
  accurate to millimetres.
* ``place`` TARGET_UNREACHABLE at ``transfer``: the cube slipped out of the
  jaws during the carry, but the plugin's ``holding`` claim was only refreshed
  *after* the failure was declared.
* ``calibrate`` LOCALIZATION_FAILED ``front_frame_missing_or_stale``: the
  first observation after a reset exceeds the 1.0 s frame-age limit because
  the renderer is cold, so calibration failed for no perception reason.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import pytest

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.contracts import Frame, Observation, SkillResult


class _FakeArm:
    """Minimal arm double: the pinch point lags the tool point by a fixed offset."""

    OFFSET = (0.012, -0.018, 0.0)

    def __init__(self):
        self.tool = [0.20, 0.0, 0.12]
        self.moves = []

    def _pinch(self):
        return [self.tool[i] + self.OFFSET[i] for i in range(3)]

    def _grasp_point(self):
        import numpy as np

        return np.asarray(self._pinch(), dtype=float)

    def _tool_point(self):
        import numpy as np

        return np.asarray(self.tool, dtype=float)

    def _from_ctrl(self):
        import numpy as np

        return np.zeros(6)

    def _move_towards(self, site_goal, q, steps=4):
        # The servo lands the *tool* point on the commanded site goal.
        self.tool = [float(v) for v in site_goal]
        return q, 0.0


def _plugin_with_fake_arm():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin._stopped = False
    plugin.sim = _FakeArm()
    return plugin


def test_descent_waypoint_residual_is_measured_at_the_pinch_point():
    plugin = _plugin_with_fake_arm()
    # The waypoint is reachable for the pinch point; a tool-point residual
    # would be the 21.6 mm offset and fail the 12 mm gate.
    goal = [0.20, 0.0, 0.05]
    ok, residual, reason = plugin._move_pinch_to(goal, max_step_m=0.008)
    assert ok, (residual, reason)
    assert residual <= 0.002
    assert reason == ""


def test_descent_waypoint_still_fails_when_the_pinch_point_cannot_reach():
    plugin = _plugin_with_fake_arm()

    class _Stuck(_FakeArm):
        def _move_towards(self, site_goal, q, steps=4):
            return q, 0.0  # arm never moves

    plugin.sim = _Stuck()
    ok, residual, reason = plugin._move_pinch_to([0.20, 0.0, 0.02], max_step_m=0.008)
    assert not ok
    assert reason == "ik_or_tracking_residual"
    assert residual > 0.012


def _bin(confidence: float, residual_px: float | None = None) -> dict:
    box = {
        "id": "box", "color": "green", "kind": "bin",
        "world_xy_m": [0.23, 0.126], "confidence": confidence,
        "safe_half_extent_m": [0.03, 0.03],
        "source": "aruco_rgb_known_bin_geometry",
    }
    if residual_px is not None:
        box["bbox_fit_residual_px"] = residual_px
    return box


def _observation(objects: list[dict], *, age_s: float = 0.0, holding=None) -> Observation:
    stamp = time.time() - age_s
    return Observation(
        observation_id="obs-1",
        frames={"scene": Frame("scene", "data:image/png;base64,eA==", stamp, width=320, height=240)},
        objects=objects,
        timestamp=stamp,
        robot_state={"calibrated": True, "holding": holding,
                     "board": {"status": "ok", "visible_marker_ids": [1, 2, 3, 4],
                               "reprojection_error_px": 0.9}},
    )


@pytest.mark.parametrize("residual_px", [8.0, 11.67, 13.5])
def test_bin_pose_is_accepted_when_the_bbox_fit_residual_is_moderate(residual_px):
    plugin = _plugin_with_fake_arm()
    observation = _observation([_bin(0.028, residual_px)])
    box = plugin._locate_object(observation, "box")
    assert box is not None
    # A fitted bin whose residual is only a few pixels off is still a usable
    # destination; the old 0.10-raw-confidence gate rejected it.
    assert plugin._pose_is_usable(box) is True


def test_bin_pose_is_rejected_when_the_bbox_fit_residual_is_implausible():
    plugin = _plugin_with_fake_arm()
    observation = _observation([_bin(0.5, 24.0)])
    box = plugin._locate_object(observation, "box")
    assert plugin._pose_is_usable(box) is False


def test_cube_pose_keeps_the_strict_confidence_gate():
    plugin = _plugin_with_fake_arm()
    observation = _observation([{"id": "red", "kind": "cube", "world_xy_m": [0.17, -0.05],
                                 "confidence": 0.09}])
    cube = plugin._locate_object(observation, "red")
    assert plugin._pose_is_usable(cube) is False


def test_calibration_accepts_a_frame_older_than_one_second():
    plugin = _plugin_with_fake_arm()
    observation = _observation([], age_s=2.0)
    ok, reason, _board = plugin._board_status(observation)
    assert ok, reason


def test_calibration_still_rejects_an_unavailable_front_frame():
    plugin = _plugin_with_fake_arm()
    observation = _observation([], age_s=0.0)
    observation.frames["scene"] = Frame("scene", "", time.time(), status="unavailable")
    ok, reason, detail = plugin._board_status(observation)
    assert not ok
    assert detail.get("failure_reason") == "front_frame_missing_or_stale"


class _SlippingArm:
    """Reports a hold, then drops the cube during the carry move."""

    def __init__(self):
        self.holding = "red"
        self._holding = "red"
        self.tool = [0.17, -0.05, 0.12]
        self.refresh_calls = 0

    def _grasp_point(self):
        import numpy as np

        return np.asarray(self.tool, dtype=float)

    def _tool_point(self):
        import numpy as np

        return np.asarray(self.tool, dtype=float)

    def _from_ctrl(self):
        import numpy as np

        return np.zeros(6)

    def _move_towards(self, site_goal, q, steps=4):
        self.tool = [float(v) for v in site_goal]
        return q, 0.0

    def _refresh_holding(self):
        self.refresh_calls += 1
        self.holding = None
        self._holding = None


def test_transfer_failure_reports_the_refreshed_holding_state():
    plugin = ArucoManipulationPlugin.__new__(ArucoManipulationPlugin)
    plugin._stopped = False
    plugin._calibrated = True
    plugin._last_placed_object = None
    plugin._last_placement_verification = None
    plugin.sim = _SlippingArm()

    def _observe():
        return _observation([_bin(0.2, 9.0)], holding=plugin.sim.holding)

    plugin.observe = _observe
    result = plugin.execute("place", {"target_id": "box"})
    assert result.status == "failed"
    assert result.reason == "GRASP_FAILED"
    assert result.data["failure_reason"] == "object_lost_during_transfer"
    assert plugin.sim.refresh_calls >= 1
