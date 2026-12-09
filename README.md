# SO-101 ArUco Tools

Experimental ArUco-based tabletop manipulation in MuJoCo. This snapshot is for simulation and research review only. It contains no physical robot driver, is not safety-certified, and must not be connected to real hardware.

## Included

- OpenCV DICT_4X4_50 GridBoard: 8 x 6 unique IDs, 35 mm markers, 10 mm gaps, 5 mm print margin; printable sheet is exactly 360 x 270 mm.
- Front RGB board pose via ArUco detection and PnP, calibrated camera intrinsics, and explicit robot-base/board transforms.
- Color-cube localization using RGB rays and known cube height; bin localization uses a known-size silhouette fit.
- MuJoCo SO-101 adapter and an experimental plugin with bounded actuator/IK motion, physical gripper operation, and wrist-RGB placement verification.
- Isolated pick, transfer, and place components with unit/integration tests.

The controller uses only front and wrist RGB images, calibration, known geometry, robot proprioception, and simulated gripper sensing. The controller does not use a depth buffer, segmentation buffer, or object ground-truth positions. Ground truth appears only in independent tests/evaluation after controller execution.

## Verified results and limits

See [docs/RESULTS.md](docs/RESULTS.md) for measured outcomes and representative frames. One seed-0 end-to-end red-cube-to-bin episode passed in MuJoCo. A 10-seed bin-localization diagnostic detected the bin in 8/10 scenes; error statistics are reported only for detected scenes. This is not a 10-episode pick-and-place benchmark.

No IBVS comparison, physical-robot test, or sim-to-real validation is claimed. The simulator requires external SO-101 scene assets that are not redistributed here. The wrist hand-eye transform is initialized from the virtual MuJoCo camera model, not a physical ChArUco calibration. The post-publication 20-node test selection passed 20/20 on the initial public code commit; see [docs/RESULTS.md](docs/RESULTS.md).

## Runtime setup

Tested with Python 3.12.13, NumPy 2.5.5, OpenCV contrib 4.11.0.86, MuJoCo 4.1.0, and pytest 9.2.0. Install the pinned simulation dependencies with `python -m pip install -r requirements-sim.txt` in an isolated environment.

The SO-101 scene assets are external. Set `ROBOVLM_SO101_ROOT` to a directory containing `so101_tabletop.xml` and `robotstudio_so101/so101.xml`. For headless rendering, use the asset-provider simulator environment and its EGL wrapper. From this checkout:

```bash
REPO=$PWD
export ROBOVLM_SO101_ROOT=/path/to/so101-assets
export SO101_SIM_DIR=/path/to/so101-sim
export PYTHONPATH="$REPO"
PYTHON_BIN=/path/to/simulator-venv/bin/python
"$SO101_SIM_DIR/egl_env.sh" "$PYTHON_BIN" "$REPO/tools/run_20_tests.py"
```

If external simulator assets are absent, simulator tests skip or fail with an explicit missing-assets reason; pure geometry/board tests do not require MuJoCo rendering.

## Agent-callable tools

`robovlm.PluginToolRegistry` adapts a plugin capability list to OpenAI-compatible function-tool schemas and a local invocation method. It is an in-process adapter, not an MCP server or model-provider client:

```python
from robovlm import PluginToolRegistry
from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin

plugin = ArucoManipulationPlugin(root="/path/to/so101-assets", seed=0)
tools = PluginToolRegistry(plugin)
try:
    definitions = tools.list_tools()  # pass these to an agent model
    result = tools.invoke_tool("observe", {})  # dispatch one returned tool call
finally:
    plugin.close()
```

The registry exposes the plugin-declared primitives and ArUco actions (`calibrate`, `observe`, `move_small`, `move_to`, `set_gripper`, `grip`, `release`, `home`, `locate`, `pick`, `place`, `verify_placement`) plus bounded skills. `place_in_sector` accepts either a named `sector` or a normalized `u`, `v` pair. Named sectors include the compatibility aliases `left`, `center`, `right` and a 3 x 3 `left|center|right` by `front|middle|back` grid; the aliases keep their historical positions. For example, `tools.invoke_tool("place_in_sector", {"sector": "left_front"})` selects a named sector, while `tools.invoke_tool("place_in_sector", {"u": 0.42, "v": 0.35})` selects the unsnapped normalized point. Coordinates are normalized over the printed marker-grid area (not the surrounding paper margin), with `(0, 0)` at its near-left corner and `(1, 1)` at the far-right corner. `u` and `v` must be supplied together, both in `[0, 1]`; provide either a sector or the coordinate pair. Locations outside the grid or robot workspace are rejected rather than clamped. The requested location must also pass current RGB obstacle-clearance checks; the released cube is verified from two distinct RGB observations. The legacy `place_left`, `place_center`, and `place_right` actions remain for compatibility. The registry enforces required/optional arguments, numeric bounds, enums, and rejects undeclared tools/arguments before dispatch. Results are JSON-compatible and include action ID, status, duration, retryability, and output/error. The adapter does not bypass the plugin's own safety checks. Everything remains simulation-only; it must not be connected to real hardware.

## Printable board

`assets/aruco_gridboard_360x270mm.svg` is rendered from `config/aruco_board.json`. Print at 100% scale and verify the physical dimensions with a ruler. The sheet is provided as an experiment artifact, not as evidence of physical-robot calibration.

Regenerate the printable SVG and texture with:

```bash
PYTHONPATH=. python scripts/render_aruco_board.py --output-dir assets/board-generated --dpi 300
```

## Public visibility and reuse

This repository is public by request, but no open-source license is granted by that visibility. All rights remain with the project owner. External simulator assets are not included; check their upstream licenses before obtaining or using them.
