from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
from robovlm.stack_scenarios import (
    build_stack_schedule,
    classify_stack_attempt,
    evaluate_stack_ground_truth,
    summarize_stack_results,
)
from robovlm.tool_registry import PluginToolRegistry


def warm_up_renderer(plugin: ArucoManipulationPlugin) -> str:
    observation = plugin.observe()
    return observation.observation_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            capture_output=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_benchmark(
    *, asset_root: str, seeds: list[int], upper_color: str, support_color: str
) -> dict[str, Any]:
    schedule = build_stack_schedule(seeds, upper_color=upper_color, support_color=support_color)
    root = Path(__file__).resolve().parents[1]
    plugin = ArucoManipulationPlugin(
        root=asset_root,
        seed=schedule[0].seed,
        board_config_path=str(root / "config" / "aruco_board.json"),
    )
    tools = PluginToolRegistry(plugin)
    names = [entry["function"]["name"] for entry in tools.list_tools()]
    place_schema = tools.get_tool_schema("place")
    target_schema = place_schema["properties"]["target_id"]
    choices = target_schema.get("enum")
    supports_target = support_color in choices if choices is not None else True
    # Probe the registry gate once, before any scene work: a cube destination
    # that the declared schema rejects would block every attempt identically.
    gate = tools.invoke_tool("place", {"target_id": support_color})
    gate_error = (gate.get("error") or {}).get("code")
    destination_gate = {
        "target_id": support_color,
        "declared_enum": choices,
        "passes_registry_validation": gate_error != "INVALID_ARGUMENT",
        "probe_reason": gate.get("reason"),
        "probe_error": gate.get("error"),
    }
    warmup_observation_id = warm_up_renderer(plugin)
    results: list[dict[str, Any]] = []
    try:
        for scenario in schedule:
            record: dict[str, Any] = {
                "case_id": scenario.case_id,
                "seed": scenario.seed,
                "upper_color": scenario.upper_color,
                "support_color": scenario.support_color,
                "target_id": scenario.target_id,
                "status": "blocked",
                "reason": "not_started",
                "phase_reached": "reset",
                "place_target_attempted": False,
            }
            placement = None
            plugin.reset(scenario.seed)
            calibration = tools.invoke_tool("calibrate", {})
            record["calibrate"] = calibration
            if not calibration.get("success"):
                record["reason"] = "setup_calibration_failed"
                record["setup_failure"] = calibration.get("reason") or calibration.get("error")
            else:
                record["phase_reached"] = "calibrated"
                picked = tools.invoke_tool("pick", {"object_id": scenario.upper_color})
                record["pick"] = picked
                if not picked.get("success"):
                    record["reason"] = "setup_pick_failed"
                    record["setup_failure"] = picked.get("reason") or picked.get("error")
                else:
                    record["phase_reached"] = "picked"
                    located = tools.invoke_tool("locate", {"object_id": scenario.support_color})
                    record["locate_support"] = located
                    if not located.get("success"):
                        record["reason"] = "setup_support_not_perceived"
                        record["setup_failure"] = located.get("reason") or located.get("error")
                    else:
                        record["phase_reached"] = "support_located"
                        placement = tools.invoke_tool("place", {"target_id": scenario.target_id})
                        record["phase_reached"] = "place_invoked"
                        record["place_target_attempted"] = True
                        record["place"] = placement
            try:
                record["evaluator"] = evaluate_stack_ground_truth(
                    plugin.sim, scenario.upper_color, scenario.support_color
                )
            except Exception as exc:
                record["evaluator"] = {"success": False, "reason": "evaluator_exception", "detail": str(exc)}
            if placement is not None:
                record["status"], record["reason"] = classify_stack_attempt(placement, record["evaluator"])
            else:
                # Setup never reached the stack call: this is a control failure
                # (pick/calibration/localization), not a blocked attempt.
                record["status"], record["reason"] = "failed", record["reason"]
            results.append(record)
    finally:
        plugin.close()

    return {
        "format_version": 1,
        "simulation_only": True,
        "base_revision": os.environ.get("SIM_BASE_REVISION", "unknown"),
        "runtime_git_revision": _git_head(root),
        "runtime_image": os.environ.get("SIM_CONTAINER_IMAGE", "aruco-sim-smoke:local"),
        "runtime_image_id": os.environ.get("SIM_CONTAINER_IMAGE_ID", "unknown"),
        "source_hashes_sha256": {
            "benchmark_runner": _sha256(Path(__file__)),
            "stack_helper": _sha256(root / "robovlm" / "stack_scenarios.py"),
            "stack_geometry": _sha256(root / "robovlm" / "aruco_stack.py"),
            "manipulation_plugin": _sha256(root / "robovlm" / "aruco_manipulation_plugin.py"),
            "sim_adapter": _sha256(root / "robovlm" / "sim_so101.py"),
            "asset_manifest": _sha256(Path(asset_root) / "SOURCE_MANIFEST.json"),
        },
        "renderer_warmup_observation_id": warmup_observation_id,
        "asset_root": asset_root,
        "seeds": [case.seed for case in schedule],
        "scenario": {"relation": "upper cube stacked on support cube", "upper_color": upper_color, "support_color": support_color},
        "control_provenance": [
            "all actions invoked through PluginToolRegistry",
            "calibration and cube pick use the existing RGB/ArUco/color perception and robot feedback paths",
            "the support cube is re-localized by the public RGB locate tool before the destination call",
            "known cube geometry is 30 mm; no scene ground truth is supplied to control",
        ],
        "evaluator_policy": "MuJoCo body poses and support contact forces are read only after each control attempt by an independent evaluator",
        "registered_tools": names,
        "place_target_schema": target_schema,
        "stack_target_supported_by_declared_schema": supports_target,
        "stack_destination_gate": destination_gate,
        "stack_controller": "place(target_id=<support cube>) -> RGB support estimate + known 30 mm cube edge; "
                            "release height = support top + 11 mm; jaw feedback after each bounded step",
        "required_core_api_change": None if supports_target else (
            "Extend place.target_id beyond box and implement RGB/known-geometry cube-top placement plus placement verification; "
            "the registry itself needs no special stack logic."
        ),
        "summary": {"scheduled": len(schedule), **summarize_stack_results(results)},
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RGB-tool cube-on-cube scenarios in MuJoCo only.")
    parser.add_argument("--asset-root", default=os.environ.get("ROBOVLM_SO101_ROOT"), required=False)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--upper-color", default="red")
    parser.add_argument("--support-color", default="blue")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.asset_root:
        parser.error("--asset-root or ROBOVLM_SO101_ROOT is required")
    try:
        result = run_benchmark(
            asset_root=args.asset_root,
            seeds=args.seeds,
            upper_color=args.upper_color,
            support_color=args.support_color,
        )
    except Exception as exc:
        parser.exit(2, f"benchmark could not start: {type(exc).__name__}: {exc}\n")

    root = Path(__file__).resolve().parents[1]
    runs_dir = (root / "runs").resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    output = output.resolve()
    try:
        output.relative_to(runs_dir)
    except ValueError:
        parser.error("--output must be inside the worktree runs/ directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "summary": result["summary"],
                      "stack_target_supported_by_declared_schema": result["stack_target_supported_by_declared_schema"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
