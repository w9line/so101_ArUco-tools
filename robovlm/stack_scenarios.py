from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .sim_so101 import CUBE_COLORS, CUBE_SIZE_M


@dataclass(frozen=True, slots=True)
class StackScenario:
    case_id: str
    seed: int
    upper_color: str
    support_color: str

    @property
    def target_id(self) -> str:
        return self.support_color


def build_stack_schedule(
    seeds: Sequence[int], *, upper_color: str = "red", support_color: str = "blue"
) -> list[StackScenario]:
    if upper_color not in CUBE_COLORS or support_color not in CUBE_COLORS:
        raise ValueError(f"cube colors must be one of {CUBE_COLORS}")
    if upper_color == support_color:
        raise ValueError("upper and support cubes must be different colors")
    normalized = list(seeds)
    if not normalized:
        raise ValueError("at least one seed is required")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in normalized):
        raise ValueError("seeds must be integers")
    if len(set(normalized)) != len(normalized):
        raise ValueError("seeds must be unique")
    return [
        StackScenario(
            case_id=f"{upper_color}_on_{support_color}_seed_{seed}",
            seed=seed,
            upper_color=upper_color,
            support_color=support_color,
        )
        for seed in normalized
    ]


def evaluate_stack_geometry(
    *,
    upper_center_m: Sequence[float],
    support_center_m: Sequence[float],
    support_contact_force_n: float,
    cube_size_m: float = CUBE_SIZE_M,
    xy_tolerance_m: float = 0.012,
    surface_gap_tolerance_m: float = 0.005,
    minimum_support_force_n: float = 0.001,
) -> dict[str, Any]:
    upper = [float(value) for value in upper_center_m]
    support = [float(value) for value in support_center_m]
    if len(upper) != 3 or len(support) != 3:
        raise ValueError("cube centers must each contain three coordinates")
    values = [*upper, *support, support_contact_force_n, cube_size_m, xy_tolerance_m,
              surface_gap_tolerance_m, minimum_support_force_n]
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("evaluator inputs must be finite")
    if cube_size_m <= 0 or xy_tolerance_m < 0 or surface_gap_tolerance_m < 0 or minimum_support_force_n < 0:
        raise ValueError("cube size must be positive and evaluator thresholds nonnegative")
    dx = upper[0] - support[0]
    dy = upper[1] - support[1]
    xy_error = math.hypot(dx, dy)
    surface_gap = upper[2] - support[2] - cube_size_m
    contact_force = float(support_contact_force_n)
    if xy_error > xy_tolerance_m:
        success, reason = False, "xy_misaligned"
    elif abs(surface_gap) > surface_gap_tolerance_m:
        success, reason = False, "vertical_gap"
    elif contact_force < minimum_support_force_n:
        success, reason = False, "no_support_contact"
    else:
        success, reason = True, "stacked"
    return {
        "success": success,
        "reason": reason,
        "xy_error_m": xy_error,
        "surface_gap_m": surface_gap,
        "support_contact_force_n": contact_force,
        "criteria": {
            "xy_tolerance_m": xy_tolerance_m,
            "surface_gap_tolerance_m": surface_gap_tolerance_m,
            "minimum_support_force_n": minimum_support_force_n,
        },
    }


def evaluate_stack_ground_truth(sim: Any, upper_color: str, support_color: str) -> dict[str, Any]:
    # Independent post-action evaluator; never call from control logic.
    if upper_color not in CUBE_COLORS or support_color not in CUBE_COLORS or upper_color == support_color:
        raise ValueError("evaluator requires two distinct known cube colors")
    model, data = sim._model, sim._data
    upper_body = int(sim._cube_body[upper_color])
    support_body = int(sim._cube_body[support_color])
    force_peak = 0.0
    contact_count = 0
    body_ids = {upper_body, support_body}
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1_body = int(model.geom_bodyid[contact.geom1])
        geom2_body = int(model.geom_bodyid[contact.geom2])
        if {geom1_body, geom2_body} != body_ids:
            continue
        contact_count += 1
        force = sim._np.zeros(6, dtype=float)
        sim._mujoco.mj_contactForce(model, data, index, force)
        force_peak = max(force_peak, abs(float(force[0])))
    result = evaluate_stack_geometry(
        upper_center_m=data.xpos[upper_body].tolist(),
        support_center_m=data.xpos[support_body].tolist(),
        support_contact_force_n=force_peak,
    )
    result["support_contact_count"] = contact_count
    result["evaluator_source"] = "MuJoCo body poses and contact forces after control only"
    return result


def classify_stack_attempt(
    place_result: dict[str, Any], evaluator: dict[str, Any]
) -> tuple[str, str]:
    """Map one place result plus its post-action evaluation to one category.

    ``blocked`` means the stack destination was never executed (registry or
    plugin rejected it).  ``success`` requires BOTH the RGB placement
    verification inside the controller and the independent post-action
    evaluator; a controller success that the evaluator rejects is ``failed``.
    """
    error = place_result.get("error") or {}
    if error.get("code") == "INVALID_ARGUMENT":
        return "blocked", "unsupported_stack_destination_rejected_by_registry"
    output = place_result.get("output") or {}
    if output.get("failure_reason") == "unsupported_destination":
        return "blocked", "unsupported_stack_destination_rejected_by_plugin"
    if place_result.get("success"):
        if evaluator.get("success"):
            return "success", "stacked"
        return "failed", "stack_criteria_failed:" + str(evaluator.get("reason", "unknown"))
    if place_result.get("reason") == "placement_verification_unavailable":
        return "failed", "placement_verification_unavailable:" + str(
            output.get("reason") or output.get("failure_reason") or "unknown")
    return "failed", str(place_result.get("reason") or error.get("code") or "place_failed")


def summarize_stack_results(results: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "attempted": len(results),
        "success": sum(case.get("status") == "success" for case in results),
        "failed": sum(case.get("status") == "failed" for case in results),
        "blocked": sum(case.get("status") == "blocked" for case in results),
        "place_target_attempted": sum(bool(case.get("place_target_attempted")) for case in results),
    }
