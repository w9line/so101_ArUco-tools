"""Core contract models for the robovlm orchestrator.

This module is the *only* boundary between the orchestrator and a robot
plugin.  It is deliberately boring: stdlib dataclasses, no network, no
hardware, no model calls, no imports beyond the standard library.  A plugin
declares what it can do (:class:`Capability`), reports what it sees
(:class:`Observation`), the VLM proposes one semantic step
(:class:`Decision`), and the plugin reports what happened
(:class:`SkillResult`).  The orchestrator validates every crossing of that
boundary with :func:`validate_decision` before anything is executed.

Design rules encoded here
-------------------------
* **Two cameras are first class.**  An observation carries ``scene`` (global
  geometry, zones) and ``wrist`` (grasp view) frames.  A frame that is *absent*
  makes the observation invalid; a frame that is *present but unavailable*
  (``status != "ok"``) is a recoverable condition reported separately, so the
  caller can tell "camera lost" from "bad observation" and stop only the skill
  that needs that view.
* **No hardwired skills.**  The contract never assumes ``pick_and_place`` or
  any other fixed primitive.  Typical granular primitives are ``calibrate``,
  ``move_small``, ``inspect``, ``grip`` and ``observe``; every skill arrives as
  a plugin declaration with typed arguments and optional range restrictions
  (``minimum``/``maximum``/``choices``).  Safety limits (workspace, force,
  speed) are declared by the plugin and enforced *locally* by the plugin - the
  core only refuses arguments that violate the declaration.
* **One step at a time.**  A decision is bound to exactly one observation id
  and is validated against it; a decision for a different/stale observation is
  rejected rather than guessed onto the current frame.  The orchestrator must
  re-observe after every executed action.
* **Model text is data.**  A decision is a semantic choice (``action``,
  ``done``, ``ask_user``) plus declared arguments.  Confidence is not treated
  as measured probability, and no field is ever interpreted as code.

Nothing here is physical-safety certified: the plugin remains responsible for
its own guards and emergency stop.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "AVAILABLE_FRAME_STATUSES",
    "DECISION_KINDS",
    "DECISION_SCHEMA_VERSION",
    "FRAME_ROLES",
    "SKILL_STATUSES",
    "ArgSpec",
    "Capability",
    "ContractError",
    "Decision",
    "Frame",
    "Observation",
    "SkillResult",
    "validate_capabilities",
    "validate_decision",
    "validate_observation",
    "validate_skill_result",
]

#: Bumped whenever the decision schema changes incompatibly.
DECISION_SCHEMA_VERSION = 1

#: Semantic decision kinds.  ``action`` executes one declared skill (once),
#: ``done`` claims the goal is met, ``ask_user`` stops and asks a human.
DECISION_KINDS: Tuple[str, ...] = ("action", "done", "ask_user")

#: Terminal states reported by a plugin for one skill invocation.  ``unknown``
#: must never be retried blindly; it requires a fresh observation or a human.
SKILL_STATUSES: Tuple[str, ...] = ("success", "failed", "cancelled", "unknown")

#: Every status a frame may declare.  Only ``ok`` frames have usable pixels.
AVAILABLE_FRAME_STATUSES: Tuple[str, ...] = ("ok", "missing", "stale", "unavailable", "corrupt")

#: The two standard camera roles.  Plugins may add more (e.g. ``overhead``),
#: but these two are required for a structurally valid observation.
FRAME_ROLES: Tuple[str, ...] = ("scene", "wrist")

#: Supported argument types for capability declarations.
ARG_TYPES: Tuple[str, ...] = ("string", "integer", "number", "boolean", "object_id", "zone_id", "enum")

#: Types whose values must satisfy numeric bounds.
_NUMERIC_TYPES = frozenset({"integer", "number"})


class ContractError(ValueError):
    """Raised when plugin data or a model decision violates the contract.

    Subclasses :class:`ValueError` so callers can catch either the specific
    contract failure or a generic value error.  Messages are operator-facing:
    they name the offending field and value.
    """


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    """True for real numbers, excluding ``bool`` (which is an ``int``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_number(name: str, value: Any) -> float:
    if not _is_number(value) or math.isnan(value) or math.isinf(value):
        raise ContractError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _json_value(name: str, value: Any, _depth: int = 0) -> None:
    """Reject values that are not plain JSON data (no tensors, objects, bytes)."""
    if _depth > 8:
        raise ContractError(f"{name} is nested too deeply")
    if value is None or isinstance(value, (bool, str)):
        return
    if _is_number(value):
        if math.isnan(value) or math.isinf(value):
            raise ContractError(f"{name} must contain finite numbers, got {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _json_value(name, item, _depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{name} keys must be strings, got {key!r}")
            _json_value(name, item, _depth + 1)
        return
    raise ContractError(f"{name} contains a non-JSON value: {value!r}")


# ---------------------------------------------------------------------------
# frames and observations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Frame:
    """One camera image plus its provenance.

    ``role`` is the camera role (``scene``/``wrist``/plugin-defined), ``data_url``
    is an inline image URL (``data:image/...;base64,...`` or any URL a provider
    accepts), ``timestamp`` is seconds since the epoch (float, finite).

    A frame with ``status != "ok"`` is *unavailable*: it still describes the
    camera, but carries no usable image.  This is how a lost camera is
    distinguished from a malformed observation.
    """

    role: str
    data_url: str
    timestamp: float
    status: str = "ok"
    format: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    calibration: Optional[Mapping[str, Any]] = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str("frame.role", self.role)
        if not isinstance(self.data_url, str):
            raise ContractError(f"frame.data_url must be a string, got {self.data_url!r}")
        ts = _require_number("frame.timestamp", self.timestamp)
        if ts < 0:
            raise ContractError(f"frame.timestamp must be >= 0, got {self.timestamp!r}")
        if not isinstance(self.status, str):
            raise ContractError(f"frame.status must be a string, got {self.status!r}")
        if self.status not in AVAILABLE_FRAME_STATUSES:
            raise ContractError(
                f"frame.status {self.status!r} is not one of {AVAILABLE_FRAME_STATUSES}"
            )
        if self.status == "ok" and not self.data_url:
            raise ContractError(
                f"frame {self.role!r} has status 'ok' but an empty data_url"
            )
        for dim in ("width", "height"):
            value = getattr(self, dim)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
                raise ContractError(f"frame.{dim} must be a positive integer, got {value!r}")
        if self.calibration is not None and not isinstance(self.calibration, Mapping):
            raise ContractError("frame.calibration must be a mapping or None")
        if not isinstance(self.meta, Mapping):
            raise ContractError("frame.meta must be a mapping")
        object.__setattr__(self, "timestamp", ts)
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def is_available(self) -> bool:
        """True only when the frame has usable pixels."""
        return self.status == "ok" and bool(self.data_url)

    def age(self, now: Optional[float] = None) -> float:
        """Seconds since the frame was captured (negative if in the future)."""
        current = time.time() if now is None else float(now)
        return current - self.timestamp


@dataclass(frozen=True, slots=True)
class Observation:
    """A plugin snapshot: two camera frames, perceived objects, known zones.

    ``frames`` is keyed by camera role and each key must equal ``frame.role``.
    ``objects`` is a list of plain dicts; each *must* carry a unique non-empty
    string ``id`` (the only identifier the VLM may reference).  Optional keys
    understood by validation: ``zone`` (must be one of ``zones`` when zones are
    declared) and ``confidence`` (0..1).  Everything else is free-form
    metadata the plugin may attach (label, color, position, source, ...) and is
    never interpreted as code.

    A structurally invalid observation raises from :func:`validate_observation`;
    :meth:`problems` reports all issues without raising, and
    :meth:`unavailable_roles` lists cameras that exist but have no usable image.
    """

    observation_id: str
    frames: Dict[str, Frame]
    objects: List[dict]
    zones: List[str] = field(default_factory=list)
    timestamp: Optional[float] = None
    robot_state: Optional[Mapping[str, Any]] = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The id is checked in :meth:`problems` so a malformed snapshot can be
        # represented and reported instead of exploding at construction.
        if not isinstance(self.observation_id, str):
            raise ContractError(
                f"observation.observation_id must be a string, got {self.observation_id!r}"
            )
        if not isinstance(self.frames, Mapping):
            raise ContractError("observation.frames must be a mapping of role -> Frame")
        if not isinstance(self.objects, (list, tuple)):
            raise ContractError("observation.objects must be a list of dicts")
        if not isinstance(self.zones, (list, tuple)):
            raise ContractError("observation.zones must be a list of strings")
        object.__setattr__(self, "frames", dict(self.frames))
        object.__setattr__(self, "objects", list(self.objects))
        object.__setattr__(self, "zones", list(self.zones))
        if self.timestamp is not None:
            object.__setattr__(self, "timestamp", _require_number("observation.timestamp", self.timestamp))
        if self.robot_state is not None and not isinstance(self.robot_state, Mapping):
            raise ContractError("observation.robot_state must be a mapping or None")
        if not isinstance(self.meta, Mapping):
            raise ContractError("observation.meta must be a mapping")
        object.__setattr__(self, "meta", dict(self.meta))

    # -- helpers ---------------------------------------------------------

    def object_ids(self) -> List[str]:
        """Object ids in observation order (skips malformed entries)."""
        return [o["id"] for o in self.objects if isinstance(o, dict) and isinstance(o.get("id"), str)]

    def available_roles(self) -> List[str]:
        """Roles whose frames have usable pixels."""
        return [role for role, frame in self.frames.items() if isinstance(frame, Frame) and frame.is_available]

    def unavailable_roles(self) -> List[str]:
        """Roles that are present but currently unusable (lost/stale/corrupt)."""
        return [role for role, frame in self.frames.items() if isinstance(frame, Frame) and not frame.is_available]

    def missing_roles(self, required: Iterable[str]) -> List[str]:
        """Required roles that are absent from the observation entirely."""
        return [role for role in required if role not in self.frames]

    def is_fresh(self, max_age: Optional[float] = None, now: Optional[float] = None) -> bool:
        """True when every usable frame is younger than ``max_age`` seconds."""
        if max_age is None:
            return True
        current = time.time() if now is None else float(now)
        for frame in self.frames.values():
            if isinstance(frame, Frame) and frame.is_available and frame.age(current) > max_age:
                return False
        return True

    def problems(self, now: Optional[float] = None, future_tolerance: float = 1.0) -> List[str]:
        """Return every structural problem as ``"field: reason"`` strings."""
        current = time.time() if now is None else float(now)
        issues: List[str] = []

        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            issues.append("observation_id: must be a non-empty string")

        # frames -------------------------------------------------------
        for role, frame in self.frames.items():
            if not isinstance(role, str) or not role:
                issues.append(f"frames: role key {role!r} must be a non-empty string")
                continue
            if not isinstance(frame, Frame):
                issues.append(f"frames[{role}]: must be a Frame, got {type(frame).__name__}")
                continue
            if frame.role != role:
                issues.append(f"frames[{role}]: frame.role is {frame.role!r}, key/role mismatch")
            if frame.timestamp > current + future_tolerance:
                issues.append(f"frames[{role}]: timestamp is in the future ({frame.timestamp})")
        for role in FRAME_ROLES:
            if role not in self.frames:
                issues.append(f"frames: missing required camera {role!r}")

        # zones --------------------------------------------------------
        seen_zones = set()
        for zone in self.zones:
            if not isinstance(zone, str) or not zone.strip():
                issues.append(f"zones: invalid zone {zone!r}")
                continue
            if zone in seen_zones:
                issues.append(f"zones: duplicate zone {zone!r}")
            seen_zones.add(zone)

        # objects ------------------------------------------------------
        seen_ids = set()
        for index, obj in enumerate(self.objects):
            if not isinstance(obj, dict):
                issues.append(f"objects[{index}]: must be a dict, got {type(obj).__name__}")
                continue
            oid = obj.get("id")
            if not isinstance(oid, str) or not oid.strip():
                issues.append(f"objects[{index}]: 'id' must be a non-empty string, got {oid!r}")
            elif oid in seen_ids:
                issues.append(f"objects[{index}]: duplicate object id {oid!r}")
            else:
                seen_ids.add(oid)
            if "confidence" in obj:
                conf = obj["confidence"]
                if not _is_number(conf) or not (0.0 <= float(conf) <= 1.0):
                    issues.append(f"objects[{index}].confidence: must be a number in [0, 1], got {conf!r}")
            if "zone" in obj:
                zone = obj["zone"]
                if not isinstance(zone, str):
                    issues.append(f"objects[{index}].zone: must be a string, got {zone!r}")
                elif self.zones and zone not in seen_zones:
                    issues.append(f"objects[{index}].zone: {zone!r} is not a declared zone")

        return issues


def validate_observation(
    observation: Observation,
    *,
    max_frame_age: Optional[float] = None,
    now: Optional[float] = None,
    future_tolerance: float = 1.0,
) -> Observation:
    """Validate an observation and return it unchanged.

    Raises :class:`ContractError` when the object is not an :class:`Observation`,
    when any structural problem exists (missing ``scene``/``wrist`` frame,
    duplicate object ids, undeclared zone, future timestamp, ...), or when a
    usable frame is older than ``max_frame_age`` seconds.  An *unavailable*
    frame (``status != "ok"``) is not a structural problem; skills that need
    that camera fail later in :func:`validate_decision`.
    """
    if not isinstance(observation, Observation):
        raise ContractError(f"expected Observation, got {type(observation).__name__}")
    issues = observation.problems(now=now, future_tolerance=future_tolerance)
    if issues:
        raise ContractError("invalid observation: " + "; ".join(issues))
    if max_frame_age is not None:
        max_age = _require_number("max_frame_age", max_frame_age)
        if max_age < 0:
            raise ContractError(f"max_frame_age must be >= 0, got {max_frame_age!r}")
        current = time.time() if now is None else float(now)
        for role, frame in observation.frames.items():
            if isinstance(frame, Frame) and frame.is_available and frame.age(current) > max_age:
                raise ContractError(
                    f"stale observation: frame {role!r} is {frame.age(current):.3f}s old "
                    f"(limit {max_age:.3f}s)"
                )
    return observation


# ---------------------------------------------------------------------------
# capabilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArgSpec:
    """Typed declaration of one skill argument with optional bounds.

    ``type`` is one of ``string``, ``integer``, ``number``, ``boolean``,
    ``object_id``, ``zone_id`` or ``enum``.  ``object_id``/``zone_id`` values
    are resolved against the current observation, so stale ids are rejected.
    ``minimum``/``maximum`` are inclusive and only valid for numeric types;
    ``choices`` is required for ``enum`` and forbidden elsewhere.  Bounds are
    declarations: the plugin enforces them locally, the core rejects values
    outside them before a skill starts.
    """

    name: str
    type: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[Sequence[str]] = None
    unit: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("arg_spec.name", self.name)
        if not isinstance(self.type, str) or self.type not in ARG_TYPES:
            raise ContractError(
                f"arg_spec {self.name!r}: type {self.type!r} must be one of {ARG_TYPES}"
            )
        if self.type == "enum":
            if not self.choices or len(tuple(self.choices)) == 0:
                raise ContractError(f"arg_spec {self.name!r}: enum requires non-empty choices")
            for choice in self.choices:
                if not isinstance(choice, str) or not choice:
                    raise ContractError(f"arg_spec {self.name!r}: choices must be non-empty strings")
        elif self.choices is not None:
            raise ContractError(
                f"arg_spec {self.name!r}: choices are only valid for type 'enum', not {self.type!r}"
            )

        bounds_allowed = self.type in _NUMERIC_TYPES
        for label, value in (("minimum", self.minimum), ("maximum", self.maximum)):
            if value is None:
                continue
            if not bounds_allowed:
                raise ContractError(
                    f"arg_spec {self.name!r}: {label} is only valid for numeric types, not {self.type!r}"
                )
            number = _require_number(f"arg_spec {self.name!r}.{label}", value)
            object.__setattr__(self, label, number)
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ContractError(
                f"arg_spec {self.name!r}: minimum {self.minimum} exceeds maximum {self.maximum}"
            )
        if self.type == "integer":
            for label in ("minimum", "maximum"):
                value = getattr(self, label)
                if value is not None and float(value) != int(value):
                    raise ContractError(f"arg_spec {self.name!r}: integer {label} must be integral")
        if self.unit is not None and not isinstance(self.unit, str):
            raise ContractError(f"arg_spec {self.name!r}: unit must be a string or None")
        if not isinstance(self.description, str):
            raise ContractError(f"arg_spec {self.name!r}: description must be a string")
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))

    def describe(self) -> str:
        """Short human-readable signature fragment, e.g. ``dx: number[0.02]``."""
        if self.type == "enum":
            return f"{self.name}: enum{list(self.choices or ())}"
        if self.type in _NUMERIC_TYPES and (self.minimum is not None or self.maximum is not None):
            low = "" if self.minimum is None else f"{self.minimum:g}"
            high = "" if self.maximum is None else f"{self.maximum:g}"
            suffix = self.unit or ""
            return f"{self.name}: {self.type}[{low}..{high}]{suffix}"
        if self.unit:
            return f"{self.name}: {self.type}[{self.unit}]"
        return f"{self.name}: {self.type}"


@dataclass(frozen=True, slots=True)
class Capability:
    """One skill a plugin declares, with typed arguments.

    The only mandatory fields are ``name`` and ``required_args`` (the agreed
    plugin interface).  Everything else is optional metadata that lets the core
    validate arguments before execution:

    * ``optional_args`` - accepted but not mandatory argument names.
    * ``arg_specs`` - ``{name: ArgSpec}`` with types and range restrictions.
      Argument names without a spec are only presence-checked; an argument
      name in ``arg_specs`` but in neither list is rejected (typo guard).
    * ``required_frames`` - camera roles that must be *available* for this
      skill (default ``("scene", "wrist")``; e.g. ``inspect`` may need only
      ``scene``).
    * ``modes`` - execution modes the plugin supports (``manual``/``auto``).
    * ``description`` - operator-facing explanation for prompts/logs.

    Names are free-form: the core has no built-in skill list and does not
    special-case ``pick_and_place``.
    """

    name: str
    required_args: List[str] = field(default_factory=list)
    optional_args: List[str] = field(default_factory=list)
    arg_specs: Mapping[str, ArgSpec] = field(default_factory=dict)
    required_frames: List[str] = field(default_factory=lambda: list(FRAME_ROLES))
    modes: List[str] = field(default_factory=list)
    description: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("capability.name", self.name)
        for label in ("required_args", "optional_args", "required_frames", "modes"):
            value = getattr(self, label)
            if not isinstance(value, (list, tuple)):
                raise ContractError(f"capability {self.name!r}: {label} must be a list")
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    raise ContractError(
                        f"capability {self.name!r}: {label} entries must be non-empty strings, got {item!r}"
                    )
            object.__setattr__(self, label, list(value))
        if len(set(self.required_args)) != len(self.required_args):
            raise ContractError(f"capability {self.name!r}: duplicate names in required_args")
        overlap = set(self.required_args) & set(self.optional_args)
        if overlap:
            raise ContractError(
                f"capability {self.name!r}: args declared both required and optional: {sorted(overlap)}"
            )
        if not isinstance(self.arg_specs, Mapping):
            raise ContractError(f"capability {self.name!r}: arg_specs must be a mapping")
        specs: Dict[str, ArgSpec] = {}
        for key, spec in self.arg_specs.items():
            if not isinstance(key, str) or not key:
                raise ContractError(f"capability {self.name!r}: arg_specs keys must be non-empty strings")
            if not isinstance(spec, ArgSpec):
                raise ContractError(f"capability {self.name!r}: arg_specs[{key}] must be an ArgSpec")
            if spec.name != key:
                raise ContractError(
                    f"capability {self.name!r}: arg_specs key {key!r} does not match spec name {spec.name!r}"
                )
            if key not in self.required_args and key not in self.optional_args:
                raise ContractError(
                    f"capability {self.name!r}: arg {key!r} has a spec but is not declared required/optional"
                )
            specs[key] = spec
        object.__setattr__(self, "arg_specs", specs)
        if not isinstance(self.description, str):
            raise ContractError(f"capability {self.name!r}: description must be a string")

    # -- helpers ---------------------------------------------------------

    @property
    def arg_names(self) -> List[str]:
        """All accepted argument names, required first."""
        return [*self.required_args, *self.optional_args]

    def validate_declaration(self) -> str:
        """Re-check the declaration (idempotent) and return the skill name."""
        _require_nonempty_str("capability.name", self.name)
        for arg in self.required_args:
            _require_nonempty_str(f"capability {self.name!r} arg", arg)
        return self.name

    @property
    def parameters(self) -> Dict[str, Dict[str, Any]]:
        """JSON-schema-like view of ``arg_specs`` for provider prompts.

        ``object_id``/``zone_id``/``enum`` are projected onto ``string`` (enum
        adds ``choices`` as ``enum``) so an OpenAI-compatible provider can
        describe the argument without knowing these domain types.  Untyped
        arguments are omitted; the provider keeps its conservative default.
        """
        out: Dict[str, Dict[str, Any]] = {}
        for arg, spec in self.arg_specs.items():
            entry: Dict[str, Any] = {"type": "string" if spec.type not in ("number", "integer", "boolean") else spec.type}
            if spec.type == "enum":
                entry["enum"] = list(spec.choices or ())
            if spec.minimum is not None:
                entry["minimum"] = spec.minimum
            if spec.maximum is not None:
                entry["maximum"] = spec.maximum
            out[arg] = entry
        return out

    def signature(self) -> str:
        """Human-readable declaration, e.g. ``move_small(dx: number[-0.02..0.02])``."""
        parts = []
        for arg in self.required_args:
            spec = self.arg_specs.get(arg)
            parts.append(spec.describe() if spec else arg)
        for arg in self.optional_args:
            spec = self.arg_specs.get(arg)
            rendered = spec.describe() if spec else arg
            parts.append(rendered + "?")
        return f"{self.name}({', '.join(parts)})"

    def check_args(self, args: Any, observation: Optional[Observation] = None) -> Dict[str, Any]:
        """Validate ``args`` against this declaration, returning a shallow copy.

        Rejects non-mapping args, unknown keys, missing required keys, wrong
        types, out-of-range numbers, enum values outside ``choices``, and
        ``object_id``/``zone_id`` values that are not in ``observation``.
        Raises :class:`ContractError` naming the offending argument.
        """
        if not isinstance(args, Mapping):
            raise ContractError(f"action args must be a mapping, got {type(args).__name__}")
        for key in args:
            if not isinstance(key, str):
                raise ContractError(f"action args keys must be strings, got {key!r}")
        unknown = sorted(set(args) - set(self.arg_names))
        if unknown:
            raise ContractError(
                f"skill {self.name!r} does not accept argument(s) {unknown}; "
                f"declared: {self.signature()}"
            )
        missing = [arg for arg in self.required_args if arg not in args]
        if missing:
            raise ContractError(f"skill {self.name!r} requires missing argument(s) {missing}")

        cleaned: Dict[str, Any] = {}
        for key, value in args.items():
            spec = self.arg_specs.get(key)
            if spec is None:
                _json_value(f"skill {self.name!r} arg {key!r}", value)
                cleaned[key] = value
                continue
            cleaned[key] = self._check_value(spec, value, observation)
        return cleaned

    def _check_value(self, spec: ArgSpec, value: Any, observation: Optional[Observation]) -> Any:
        label = f"skill {self.name!r} arg {spec.name!r}"
        if spec.type == "string":
            if not isinstance(value, str):
                raise ContractError(f"{label}: expected string, got {value!r}")
        elif spec.type == "object_id":
            if not isinstance(value, str) or not value:
                raise ContractError(f"{label}: expected object id string, got {value!r}")
            if observation is not None and value not in observation.object_ids():
                raise ContractError(
                    f"{label}: unknown object id {value!r}; observed {observation.object_ids()}"
                )
        elif spec.type == "zone_id":
            if not isinstance(value, str) or not value:
                raise ContractError(f"{label}: expected zone id string, got {value!r}")
            if observation is not None and value not in observation.zones:
                raise ContractError(
                    f"{label}: unknown zone id {value!r}; observed {observation.zones}"
                )
        elif spec.type == "boolean":
            if not isinstance(value, bool):
                raise ContractError(f"{label}: expected boolean, got {value!r}")
        elif spec.type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                raise ContractError(f"{label}: expected integer, got {value!r}")
        elif spec.type == "number":
            if not _is_number(value):
                raise ContractError(f"{label}: expected number, got {value!r}")
            if math.isnan(float(value)) or math.isinf(float(value)):
                raise ContractError(f"{label}: expected finite number, got {value!r}")
        elif spec.type == "enum":
            if not isinstance(value, str) or value not in (spec.choices or ()):
                raise ContractError(f"{label}: expected one of {list(spec.choices or ())}, got {value!r}")

        if spec.type in _NUMERIC_TYPES:
            if spec.minimum is not None and value < spec.minimum:
                raise ContractError(f"{label}: {value!r} is below minimum {spec.minimum}")
            if spec.maximum is not None and value > spec.maximum:
                raise ContractError(f"{label}: {value!r} is above maximum {spec.maximum}")
        return value


def validate_capabilities(capabilities: Sequence[Capability]) -> List[Capability]:
    """Validate a capability allowlist and return it as a list.

    Rejects non-``Capability`` entries and duplicate skill names; an empty
    allowlist is valid (the model then may only answer ``done``/``ask_user``).
    """
    if isinstance(capabilities, (str, bytes)) or not isinstance(capabilities, (list, tuple)):
        raise ContractError("capabilities must be a list of Capability objects")
    seen = set()
    result: List[Capability] = []
    for index, cap in enumerate(capabilities):
        if not isinstance(cap, Capability):
            raise ContractError(f"capabilities[{index}] must be a Capability, got {type(cap).__name__}")
        cap.validate_declaration()
        if cap.name in seen:
            raise ContractError(f"duplicate capability name {cap.name!r} in allowlist")
        seen.add(cap.name)
        result.append(cap)
    return result


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Decision:
    """One semantic proposal from the VLM, bound to a single observation.

    ``kind`` is ``action`` (execute exactly one declared skill once), ``done``
    (claim the goal is met) or ``ask_user`` (stop and ask a human).
    ``action``/``args`` are only valid for ``kind="action"``; ``message`` is a
    short operator-facing explanation (required for ``ask_user``).  ``expect``
    optionally records, as free text, what a fresh observation should show if
    the step worked; it is never parsed as code or trusted as verification.

    Construction enforces the kind/field shape; :func:`validate_decision`
    additionally enforces the observation id, capability allowlist and typed
    arguments against the live observation.
    """

    kind: str
    observation_id: str
    action: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    schema_version: int = DECISION_SCHEMA_VERSION
    expect: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in DECISION_KINDS:
            raise ContractError(f"decision.kind {self.kind!r} is not one of {DECISION_KINDS}")
        _require_nonempty_str("decision.observation_id", self.observation_id)
        if not isinstance(self.args, Mapping):
            raise ContractError(f"decision.args must be a mapping, got {type(self.args).__name__}")
        if not isinstance(self.message, str):
            raise ContractError("decision.message must be a string")
        if not isinstance(self.schema_version, int) or isinstance(self.schema_version, bool):
            raise ContractError("decision.schema_version must be an integer")

        if self.kind == "action":
            _require_nonempty_str("decision.action", self.action)
            # Empty args are valid for a zero-argument skill; presence is
            # checked against the capability in validate_decision.
            cleaned = dict(self.args)
        else:
            if self.action is not None:
                raise ContractError(
                    f"decision kind {self.kind!r} must not carry an action (got {self.action!r})"
                )
            if self.args:
                raise ContractError(f"decision kind {self.kind!r} must not carry args")
            cleaned = {}
        if self.kind == "ask_user" and not self.message.strip():
            raise ContractError("decision kind 'ask_user' requires a non-empty message")

        for key in cleaned:
            if not isinstance(key, str):
                raise ContractError(f"decision.args keys must be strings, got {key!r}")
        _json_value("decision.args", cleaned)
        if self.expect is not None:
            if not isinstance(self.expect, str):
                raise ContractError("decision.expect must be a string or None")
            if len(self.expect) > 500:
                raise ContractError("decision.expect must be at most 500 characters")
        object.__setattr__(self, "args", cleaned)


def validate_decision(
    decision: Decision,
    observation: Observation,
    capabilities: Sequence[Capability],
    *,
    max_frame_age: Optional[float] = None,
    now: Optional[float] = None,
) -> None:
    """Validate a model decision against the current observation.

    Checks, in order, and raises :class:`ContractError` on the first failure:

    1. ``decision`` is a :class:`Decision` and ``observation`` is an
       :class:`Observation` (a malformed observation is reported as such).
    2. ``schema_version`` matches :data:`DECISION_SCHEMA_VERSION`.
    3. ``decision.observation_id`` equals ``observation.observation_id`` -
       a decision for another (stale) observation is never applied to this one.
    4. The observation passes :func:`validate_observation` (two cameras,
       unique object ids, declared zones, no future timestamps) and is fresh
       when ``max_frame_age`` is given.
    5. Kind-specific rules:

       * ``action`` - ``action`` must be declared in ``capabilities``; every
         camera in ``capability.required_frames`` must be *present and
         available*; ``args`` must satisfy the capability's typed declaration
         and reference only object/zone ids present in this observation.
       * ``done`` - requires ``scene`` and ``wrist`` frames to be available;
         the orchestrator still runs its own verification, a ``done`` claim is
         never trusted on its own.
       * ``ask_user`` - allowed even with cameras down (it is the safe way to
         stop); the non-empty ``message`` was checked at construction.

    Returns ``None``; failure is always an exception so a decision cannot be
    executed after a warning was ignored.
    """
    if not isinstance(decision, Decision):
        raise ContractError(f"expected Decision, got {type(decision).__name__}")
    if decision.schema_version != DECISION_SCHEMA_VERSION:
        raise ContractError(
            f"decision.schema_version {decision.schema_version!r} is not supported "
            f"(expected {DECISION_SCHEMA_VERSION})"
        )
    caps = validate_capabilities(capabilities)

    if not isinstance(observation, Observation):
        raise ContractError(
            f"decision {decision.observation_id!r} cannot be validated against "
            f"non-Observation {type(observation).__name__}"
        )
    if decision.observation_id != observation.observation_id:
        raise ContractError(
            f"decision is bound to observation {decision.observation_id!r} but the current "
            f"observation is {observation.observation_id!r}; re-observe and re-decide"
        )

    validate_observation(observation, max_frame_age=max_frame_age, now=now)

    if decision.kind == "ask_user":
        return

    if decision.kind == "done":
        unavailable = [
            role
            for role in FRAME_ROLES
            if role in observation.frames
            and isinstance(observation.frames[role], Frame)
            and not observation.frames[role].is_available
        ]
        if unavailable:
            raise ContractError(
                f"cannot accept 'done' while required camera(s) {unavailable} are unavailable; "
                "answer 'ask_user' or re-observe"
            )
        return

    # kind == "action"
    by_name = {cap.name: cap for cap in caps}
    capability = by_name.get(decision.action or "")
    if capability is None:
        raise ContractError(
            f"action {decision.action!r} is not in the declared capability allowlist "
            f"{sorted(by_name)}"
        )
    required_frames = capability.required_frames
    missing = observation.missing_roles(required_frames)
    if missing:
        raise ContractError(
            f"action {capability.name!r} requires frame(s) {missing} that the observation "
            f"does not provide (has {sorted(observation.frames)})"
        )
    for role in required_frames:
        frame = observation.frames[role]
        if not isinstance(frame, Frame) or not frame.is_available:
            status = getattr(frame, "status", "invalid")
            raise ContractError(
                f"action {capability.name!r} requires frame {role!r}, which is unavailable "
                f"(status={status!r})"
            )
    capability.check_args(decision.args, observation)


# ---------------------------------------------------------------------------
# skill results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SkillResult:
    """Outcome of one plugin skill invocation.

    ``status`` is ``success``, ``failed``, ``cancelled`` or ``unknown``;
    ``failed`` requires a non-empty ``reason``.  ``unknown`` is not success and
    must not be retried blindly - re-observe or ask the operator.  Extra fields
    carry plugin feedback without changing the contract.
    """

    status: str
    reason: str = ""
    action_id: Optional[str] = None
    data: Mapping[str, Any] = field(default_factory=dict)
    duration_s: Optional[float] = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or self.status not in SKILL_STATUSES:
            raise ContractError(f"skill result status {self.status!r} is not one of {SKILL_STATUSES}")
        if not isinstance(self.reason, str):
            raise ContractError(f"skill result reason must be a string, got {self.reason!r}")
        if self.status == "failed" and not self.reason.strip():
            raise ContractError("skill result status 'failed' requires a non-empty reason")
        if self.action_id is not None and (not isinstance(self.action_id, str) or not self.action_id):
            raise ContractError("skill result action_id must be a non-empty string or None")
        if not isinstance(self.data, Mapping):
            raise ContractError("skill result data must be a mapping")
        _json_value("skill result data", self.data)
        if self.duration_s is not None:
            duration = _require_number("skill result duration_s", self.duration_s)
            if duration < 0:
                raise ContractError(f"skill result duration_s must be >= 0, got {self.duration_s!r}")
            object.__setattr__(self, "duration_s", duration)
        if not isinstance(self.retryable, bool):
            raise ContractError("skill result retryable must be a boolean")
        object.__setattr__(self, "data", dict(self.data))

    @property
    def ok(self) -> bool:
        """True only for ``success``; ``unknown`` is never success."""
        return self.status == "success"


def validate_skill_result(result: SkillResult) -> SkillResult:
    """Validate a plugin skill result and return it unchanged."""
    if not isinstance(result, SkillResult):
        raise ContractError(f"expected SkillResult, got {type(result).__name__}")
    return result
