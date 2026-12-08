"""robovlm - vision-language orchestrator for robot-manipulator plugins.

Private research prototype. This package currently contains packaging metadata
only; core contracts, runtime, validation, VLM providers and plugins are
described in PLAN.md and CORE_PLAN.md and are not implemented yet. The planned
core selects granular primitives (calibration, move, observe, grip) one step at
a time with a refreshed observation after each and a plugin-side safety guard;
no real hardware is targeted at this stage.

Nothing here talks to a network, a camera or a robot on import.
"""

__version__ = "0.1.0"

from .tool_registry import PluginToolRegistry

__all__ = ["__version__", "PluginToolRegistry"]
