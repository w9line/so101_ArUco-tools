"""Exercise every registered agent tool over many isolated simulation cases.

One case = one target tool invocation on a freshly reset scene. Preconditions
are established with the same public tools an agent would call; those setup
calls are recorded separately and excluded from the target-tool denominator.
A case whose precondition could not be established is reported as ``blocked``,
so a coupling failure is never charged to the tool under test.

Usage:
    python tools/benchmark_agent_tools.py --action pick --repetitions 50 \
        --output runs/pick_50.json
    python tools/benchmark_agent_tools.py --repetitions 50 --output runs/all.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.sim_so101 import WORKSPACE
from robovlm.tool_registry import PluginToolRegistry

ACTIONS = ["calibrate", "observe", "locate", "move_small", "move_to", "set_gripper",
           "grip", "release", "home", "pick", "place", "verify_placement"]

MOVE_SMALL_ARGS = [
    {"dx": 0.002, "dy": 0.0},
    {"dx": 0.0, "dy": 0.002},
    {"dx": 0.0, "dy": 0.0, "dz": -0.002},
    {"dx": 0.001, "dy": 0.001, "dz": 0.001},
    {"dx": -0.002, "dy": 0.001},
]
SET_GRIPPER_ARGS = [{"opening_pct": 50.0}, {"opening_pct": 0.0},
                    {"opening_pct": 100.0}, {"opening_pct": 25.0},
                    {"opening_pct": 75.0}]
LOCATE_ARGS = [{"object_id": "red"}, {"object_id": "green"},
               {"object_id": "blue"}, {"object_id": "box"}]


def git_head(root: Path) -> str:
    try:
        text = (root / ".git" / "HEAD").read_text().strip()
        if text.startswith("ref:"):
            return (root / ".git" / text[4:].strip()).read_text().strip()
        return text
    except OSError:
        return "unknown"


def approach_cube(tools, plugin, color: str, *, z_goal: float = 0.030,
                  planar_tol: float = 0.030, max_steps: int = 12) -> dict:
    """Bring the measured pinch point next to a cube using only public tools.

    The pinch point is offset from the commanded tool point, so the offset is
    measured from live kinematics and re-measured after every step - the same
    closed-loop correction an agent would apply from ``move_to`` feedback.
    """
    for _ in range(max_steps):
        observation = plugin.observe()
        cube = next((o for o in observation.objects
                     if o.get("id") == color and o.get("kind") == "cube"), None)
        if cube is None:
            return {"status": "failed", "reason": f"cube_not_perceived:{color}"}
        target = [float(v) for v in cube["world_xy_m"]]
        pinch = plugin.sim._grasp_point()
        tool = plugin.sim._tool_point()
        offset = pinch - tool
        planar = ((target[0] - pinch[0]) ** 2 + (target[1] - pinch[1]) ** 2) ** 0.5
        if planar <= planar_tol and abs(z_goal - pinch[2]) <= 0.010:
            return {"status": "success", "pinch_m": [round(float(v), 4) for v in pinch],
                    "planar_mm": round(1000 * planar, 1)}
        goal_tool = [target[0] - offset[0], target[1] - offset[1], z_goal - offset[2]]
        step = [max(-0.045, min(0.045, goal_tool[i] - tool[i])) for i in range(3)]
        goal = [tool[i] + step[i] for i in range(3)]
        for axis, value in zip("xyz", goal):
            low, high = WORKSPACE[axis]
            if not (low <= value <= high):
                return {"status": "failed", "reason": f"approach_out_of_bounds:{axis}"}
        result = tools.invoke_tool("move_to", {"x": goal[0], "y": goal[1], "z": goal[2],
                                              "wrist_flex_deg": 85.0})
        if result["status"] != "success":
            return {"status": "failed", "reason": f"approach_move_failed:{result.get('reason')}"}
    return {"status": "failed", "reason": "approach_did_not_converge"}


def target_arguments(action: str, repetition: int) -> dict:
    """Return the non-stateful target arguments for one benchmark case."""
    if action == "locate":
        return LOCATE_ARGS[repetition % len(LOCATE_ARGS)]
    if action == "move_small":
        return MOVE_SMALL_ARGS[repetition % len(MOVE_SMALL_ARGS)]
    if action == "set_gripper":
        return SET_GRIPPER_ARGS[repetition % len(SET_GRIPPER_ARGS)]
    if action in ("grip", "pick"):
        return {"object_id": "red"}
    if action == "place":
        return {"target_id": "box"}
    return {}


def prepare_release(setup_step: Callable[[str, dict | None], dict], setup: list[dict]) -> str:
    """Establish a real grasp and lift it clear before testing release."""
    prepared = setup_step("grip", {"object_id": "red"})
    setup.append(prepared)
    if not prepared["success"]:
        return "setup_grip_failed"
    lifted = setup_step("move_small", {"dx": 0.0, "dy": 0.0, "dz": 0.03})
    setup.append(lifted)
    if not lifted["success"]:
        return "setup_lift_failed"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", default=os.environ.get("ROBOVLM_SO101_ROOT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", default="")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.asset_root:
        parser.error("--asset-root or ROBOVLM_SO101_ROOT is required")
    root = Path(__file__).resolve().parents[1]
    board = root / "config" / "aruco_board.json"
    plugin = ArucoManipulationPlugin(root=args.asset_root, seed=0, board_config_path=str(board))
    tools = PluginToolRegistry(plugin)
    plan = [args.action] if args.action else ACTIONS
    results: list[dict] = []
    summary: dict[str, Counter] = defaultdict(Counter)
    reasons: dict[str, Counter] = defaultdict(Counter)
    case_number = 0
    started_all = time.monotonic()

    def call(name: str, values: dict | None = None) -> dict:
        return tools.invoke_tool(name, {} if values is None else values)

    def setup_step(name: str, values: dict | None = None) -> dict:
        result = call(name, values)
        return {"tool": name, "status": result.get("status"), "success": bool(result.get("success")),
                "reason": result.get("reason"), "error": result.get("error")}

    try:
        plugin.observe()  # warm the renderer once; not part of any case
        for action in plan:
            for repetition in range(args.repetitions):
                case_number += 1
                seed = args.seed_base + repetition
                plugin.reset(seed)
                setup: list[dict] = []
                blocked_reason = ""
                arguments = target_arguments(action, repetition)

                if action not in ("calibrate", "observe", "locate"):
                    setup.append(setup_step("calibrate"))
                    if not setup[-1]["success"]:
                        blocked_reason = "setup_calibrate_failed"
                if action in ("grip", "release") and not blocked_reason:
                    approach = approach_cube(tools, plugin, "red")
                    setup.append({"tool": "move_to(approach)", **approach})
                    if approach["status"] != "success":
                        blocked_reason = "setup_approach_failed"
                if action == "release" and not blocked_reason:
                    blocked_reason = prepare_release(setup_step, setup)
                if action == "home" and not blocked_reason:
                    setup.append(setup_step("move_small", {"dx": 0.01, "dy": 0.01, "dz": 0.01}))
                if action == "move_to" and not blocked_reason:
                    point = plugin.observe().robot_state["tool_point_m"]
                    arguments = {"x": point[0] + 0.002, "y": point[1] - 0.002, "z": point[2]}
                if action in ("place", "verify_placement") and not blocked_reason:
                    prepared = setup_step("pick", {"object_id": "red"})
                    setup.append(prepared)
                    if not prepared["success"]:
                        blocked_reason = "setup_pick_failed"
                if action == "place" and not blocked_reason:
                    arguments = target_arguments(action, repetition)
                if action == "verify_placement" and not blocked_reason:
                    setup.append(setup_step("place", {"target_id": "box"}))
                    if plugin._last_placed_object is None:
                        blocked_reason = "setup_place_did_not_release"

                case_started = time.monotonic()
                if blocked_reason:
                    status, success, reason, error, output = "blocked", False, blocked_reason, None, None
                else:
                    result = call(action, arguments)
                    status = result.get("status", "failed")
                    success = bool(result.get("success"))
                    reason = result.get("reason")
                    error = result.get("error")
                    output = result.get("output")
                    if not success:
                        reasons[action][reason or (error or {}).get("code") or "unknown"] += 1
                elapsed = round(time.monotonic() - case_started, 3)
                summary[action][status] += 1
                results.append({"case": case_number, "seed": seed, "target_action": action,
                                "status": status, "success": success, "reason": reason,
                                "error": error, "arguments": arguments, "setup": setup,
                                "elapsed_s": elapsed, "output": output})
                if not args.quiet:
                    print(f"case {case_number:03d} seed={seed:02d} {action:17s} {status:8s} "
                          f"{elapsed:6.2f}s {reason or ''}", flush=True)
    finally:
        plugin.close()

    scene = Path(args.asset_root) / "so101_tabletop.xml"
    robot = Path(args.asset_root) / "robotstudio_so101" / "so101.xml"
    payload = {
        "benchmark": "agent_tool_cases_v3",
        "case_count": case_number,
        "repetitions_per_action": args.repetitions,
        "seed_range": [args.seed_base, args.seed_base + args.repetitions - 1],
        "scope": ("one target action per case on a freshly reset scene; preconditions "
                  "established with public tools, recorded separately and excluded from the "
                  "target denominator; cases whose setup failed are reported as 'blocked'"),
        "wall_clock_s": round(time.monotonic() - started_all, 1),
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "mujoco_gl": os.environ.get("MUJOCO_GL"),
                    "mujoco_version": __import__("mujoco").__version__},
        "source": {"repo": str(root), "git_head": git_head(root),
                   "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
                   "robot_sha256": hashlib.sha256(robot.read_bytes()).hexdigest()},
        "summary": {name: {"attempts": sum(counts.values()), "successes": counts.get("success", 0),
                           "unknown": counts.get("unknown", 0), "failures": counts.get("failed", 0),
                           "blocked": counts.get("blocked", 0), "by_status": dict(counts),
                           "failure_reasons": dict(reasons.get(name, {}))}
                    for name, counts in summary.items()},
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": case_number, "wall_clock_s": payload["wall_clock_s"],
                      "summary": payload["summary"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
