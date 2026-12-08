# RGB-only cube-on-cube stack benchmark

This experiment is MuJoCo-only. It schedules named-cube stack attempts through `PluginToolRegistry`: calibrate, pick the upper cube, locate the support cube from RGB, and request `place` with the support cube ID. A post-action evaluator reads MuJoCo body poses and support contact forces; none of those ground-truth values are passed to control.

## API status

`place.target_id` accepts `box` or a named cube ID. A cube destination is accepted only when the support cube is localized from fresh RGB and appears to be resting on the tabletop. The controller derives the top-face pose from that RGB estimate plus the known 30 mm cube size, then uses bounded robot motion and RGB verification. MuJoCo body poses and contact forces are reserved for the post-action evaluator.

The current stack controller is experimental, not reliable: its bounded five-seed smoke produced no tool-reported successes. Do not treat schema support or a successful unit test as proof that a stack was completed.

## Evaluator criteria

A stack is successful only when the two cube centers are within 12 mm in XY, the upper cube surface gap is within 5 mm of contact, and MuJoCo reports at least 0.001 N of support contact force between the cubes. The evaluator is independent and only called after the control attempt.

## Run

With the declared image and read-only source/assets mounts, plus only `runs/` writable:

```bash
docker run --rm --network=none \
  --mount type=bind,src="$PWD",dst=/workspace,readonly \
  --mount type=bind,src=/home/w9line/.hermes/cache/scratch/so101_assets,dst=/sim-assets,readonly \
  --mount type=bind,src="$PWD/runs",dst=/workspace/runs \
  -e ROBOVLM_SO101_ROOT=/sim-assets -e MUJOCO_GL=osmesa \
  -e PYOPENGL_PLATFORM=osmesa -e PYTHONPATH=/workspace \
  aruco-sim-smoke:local python tools/benchmark_stack_scenarios.py \
  --asset-root /sim-assets --seeds 0 1 2 3 4 \
  --output runs/stack_scenarios_smoke_cube_target.json
```

## Recorded cube-target smoke

`runs/stack_scenarios_smoke_cube_target.json` records seeds `[0, 1, 2, 3, 4]`: 5 attempted, 0 tool-reported successes, 5 failures, 0 blocked. The independent evaluator found valid geometry/contact on seeds 1 and 4, but the plugin still reported failure during release/visual verification. Seed 0 was XY-misaligned by 19.7 mm; seed 2 failed during pick setup; seed 3 lost the held-state signal during transfer. Therefore the current API is callable, but stack completion is not reliably verified.

The report was generated from an uncommitted source tree based on `e5af7a5069e6332404eecff701a7f69678ba1dc6`; it records source hashes because a Git revision alone does not identify that tree. It remains a local experiment artifact and is not included in Git.

`runs/stack_scenarios_smoke_final.json` and `runs/stack_scenarios_smoke_warmed.json` are earlier historical runs from before cube-target support; they were blocked by the old `box`-only schema. `runs/stack_scenarios_smoke.json` also preserves the original cold-renderer calibration failure.
