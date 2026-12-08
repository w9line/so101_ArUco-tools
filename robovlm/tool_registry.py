from __future__ import annotations

import math
import time
import uuid
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping, Protocol

from .contracts import ArgSpec, Capability, ContractError, SkillResult, validate_capabilities


class ToolPlugin(Protocol):
    def capabilities(self) -> list[Capability]: ...
    def execute(self, action: str, args: Mapping[str, Any] | None = None) -> SkillResult: ...


def _arg_schema(spec: ArgSpec) -> dict[str, Any]:
    kind = {"object_id": "string", "zone_id": "string", "enum": "string"}.get(spec.type, spec.type)
    out: dict[str, Any] = {"type": kind}
    if spec.description: out["description"] = spec.description
    if spec.unit: out["x-unit"] = spec.unit
    if spec.minimum is not None: out["minimum"] = spec.minimum
    if spec.maximum is not None: out["maximum"] = spec.maximum
    if spec.type == "enum": out["enum"] = list(spec.choices or ())
    return out


def _check(schema: Mapping[str, Any], value: Any, path: str) -> None:
    kind = schema.get("type")
    checks = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
    if kind not in checks or not checks[kind](value): raise ContractError(f"{path} must have JSON type {kind!r}")
    if "enum" in schema and value not in schema["enum"]: raise ContractError(f"{path} is not an allowed choice")
    if "minimum" in schema and value < schema["minimum"]: raise ContractError(f"{path} is below minimum")
    if "maximum" in schema and value > schema["maximum"]: raise ContractError(f"{path} is above maximum")


def _json_value(value: Any) -> Any:
    if is_dataclass(value): return _json_value(asdict(value))
    if isinstance(value, Mapping): return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_json_value(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)): return value
    if isinstance(value, float) and math.isfinite(value): return value
    if hasattr(value, "tolist"): return _json_value(value.tolist())
    raise TypeError(f"non-JSON result value: {type(value).__name__}")


class PluginToolRegistry:
    """Expose plugin capabilities as in-process agent-callable JSON tools."""

    def __init__(self, plugin: ToolPlugin):
        self.plugin = plugin
        self._capabilities = validate_capabilities(plugin.capabilities())
        self._by_name = {cap.name: cap for cap in self._capabilities}

    def list_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": cap.name,
                 "description": cap.description or cap.signature(),
                 "parameters": self.get_tool_schema(cap.name)}} for cap in self._capabilities]

    def get_tool_schema(self, name: str) -> dict[str, Any]:
        if name not in self._by_name: raise KeyError(f"unknown tool: {name}")
        cap = self._by_name[name]
        props = {k: _arg_schema(cap.arg_specs[k]) for k in cap.arg_names if k in cap.arg_specs}
        return {"type": "object", "properties": props, "required": list(cap.required_args),
                "additionalProperties": False}

    def invoke_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        action_id, started = str(uuid.uuid4()), time.monotonic()
        try:
            if name not in self._by_name: raise KeyError(f"unknown tool: {name}")
            cap = self._by_name[name]
            if not isinstance(arguments, Mapping): raise ContractError("arguments must be a JSON object")
            args = dict(arguments)
            unknown = sorted(set(args) - set(cap.arg_names))
            missing = [k for k in cap.required_args if k not in args]
            if unknown: raise ContractError(f"unexpected arguments: {unknown}")
            if missing: raise ContractError(f"missing required arguments: {missing}")
            for key, value in args.items():
                spec = cap.arg_specs.get(key)
                if spec is not None: _check(_arg_schema(spec), value, f"arguments.{key}")
            result = self.plugin.execute(name, args)
            if not isinstance(result, SkillResult): raise TypeError("execute must return SkillResult")
            return {"action_id": action_id, "tool": name, "success": result.ok, "status": result.status,
                    "duration_ms": round((time.monotonic()-started)*1000, 3), "reason": result.reason,
                    "retryable": result.retryable, "output": _json_value(result.data)}
        except (ContractError, KeyError, TypeError, ValueError) as exc:
            code = "UNKNOWN_TOOL" if isinstance(exc, KeyError) else "INVALID_ARGUMENT"
            return {"action_id": action_id, "tool": name, "success": False, "status": "failed",
                    "duration_ms": round((time.monotonic()-started)*1000, 3),
                    "error": {"code": code, "message": str(exc), "retryable": False}}
        except Exception as exc:
            return {"action_id": action_id, "tool": name, "success": False, "status": "failed",
                    "duration_ms": round((time.monotonic()-started)*1000, 3),
                    "error": {"code": "PLUGIN_ERROR", "message": str(exc), "retryable": False}}
