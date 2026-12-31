"""Repeat a fixed input, then replace only its predecessor across a declared boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from ._arrays import _cell_problem, _cells, _plain, _shape
from .report import Finding, _CoverageReport, debugging
from .rollout import _ID, _close, _ids, _integer, _tolerance, _where


@dataclass(frozen=True)
class Capture:
    """Actual unpadded inputs and target scores from one run of the code under test.

    Give each target row a stable logical ID and its position in the sequence.
    Context identifies the frozen model, settings and intended starting state.
    """

    prefix: Any
    target: Any
    ids: Any
    positions: Any
    outputs: Any
    context: str


@dataclass(frozen=True)
class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        "control": "Freeze weights, initial conditions and randomness across repeated forwards.",
        "intervention": "Change an active prefix input and keep target inputs and positions fixed.",
        "target_isolation": "Inspect the packing mask or episode reset at the target boundary.",
    }


@dataclass(frozen=True)
class _Run:
    prefix: Any
    context: str
    inputs: dict[_ID, tuple[int, Any]]
    outputs: dict[_ID, Any]


def _read(trace: Capture) -> _Run | str:
    """Snapshot before the next forward can overwrite a reused buffer."""
    if not isinstance(trace, Capture):
        return "run must return an isolation.Capture"
    if not isinstance(trace.context, str) or not trace.context.strip():
        return "need a frozen model, settings and initial state identifier"
    ids = _ids(trace.ids)
    if not ids or None in ids or len(set(ids)) != len(ids):
        return "need unique target IDs"
    pos = _plain(trace.positions)
    if (
        not isinstance(pos, (list, tuple, range))
        or len(pos) != len(ids)
        or not all(_integer(i) and i >= 0 for i in pos)
        or len(set(pos)) != len(pos)
    ):
        return "need distinct nonnegative target positions"
    prefix, target, outputs = map(_plain, (trace.prefix, trace.target, trace.outputs))
    for name, values in (("prefix", prefix), ("target", target), ("outputs", outputs)):
        shape = _shape(values)
        if not shape or 0 in shape or any(_cell_problem(x, False)[0] for x in _cells(values)):
            return f"need a nonempty rectangular array of finite {name} values"
        if name != "prefix" and len(values) != len(ids):
            return f"need one {name} row per target ID"
    if len(_shape(outputs) or ()) > 2:
        return "provide one scalar or vector per target ID"
    inputs, scores = {}, {}
    for i, key in enumerate(ids):
        assert key is not None
        inputs[key] = pos[i], (_shape(target[i]), _cells(target[i]))
        scores[key] = outputs[i]
    return _Run(prefix, trace.context, inputs, scores)


def _compare_inputs(first: _Run, other: _Run, check: str) -> Finding:
    same_prefix = _cells(first.prefix) == _cells(other.prefix)
    if first.context != other.context:
        reason = "model, settings or intended starting state changed"
    elif first.inputs.keys() != other.inputs.keys():
        reason = "target ID set changed"
    elif _shape(first.prefix) != _shape(other.prefix):
        reason = "active prefix shape changed"
    elif check == "control" and not same_prefix:
        reason = "original prefix did not repeat"
    elif check == "intervention" and same_prefix:
        reason = "the consumed prefix did not change"
    else:
        for key, row in first.inputs.items():
            if row != other.inputs[key]:
                return Finding(
                    "UNKNOWN", check, _where(key), reason="target input or position changed"
                )
            if _shape(first.outputs[key]) != _shape(other.outputs[key]):
                return Finding("UNKNOWN", check, _where(key), reason="output shape changed")
        return Finding("PASS", check)
    return Finding("UNKNOWN", check, reason=reason)


def _compare_scores(
    first: _Run, repeat: _Run, alternate: _Run | None, atol: float, rtol: float
) -> Finding:
    """A leak must be distinguishable from both control measurements."""
    check = "control" if alternate is None else "target_isolation"
    uncertain = None
    for key in sorted(first.inputs, key=lambda k: first.inputs[k][0]):
        pos = f"{_where(key)} position={first.inputs[key][0]}"
        a, b = first.outputs[key], repeat.outputs[key]
        c = alternate.outputs[key] if alternate else b
        vector = isinstance(a, (list, tuple))
        for i, (x, y, z) in enumerate(zip(_cells(a), _cells(b), _cells(c), strict=True)):
            where = f"{pos} component={i}" if vector else pos
            agrees = _close(x, z, atol, rtol), _close(y, z, atol, rtol)
            if all(agrees):
                continue
            if alternate is None:
                return Finding("UNKNOWN", check, where, x, y, "original output did not repeat")
            if not any(agrees):
                return Finding("FAIL", check, where, x, z, "changed after prefix replacement")
            uncertain = uncertain or Finding(
                "UNKNOWN", check, where, y if agrees[0] else x, z, "agrees with only one control"
            )
    return uncertain or Finding("PASS", check, reason=f"{len(first.inputs)} target rows")


def check(
    *,
    run: Callable[[Any, Any], Capture],
    prefix: Any,
    alternate_prefix: Any,
    target: Any,
    boundary: str,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> Result:
    """Call run(A, B) twice, then run(A', B), on your frozen, deterministic fixture.

    Run the actual packing or reset path. Return a Capture after each forward.
    An independent boundary requires unchanged scores. A continuation allows
    memory and tests only repeatability and effective replacement.
    """
    title = "prefix replacement before a fixed target"
    limits = _tolerance(atol, rtol)
    if (
        not isinstance(boundary, str)
        or boundary not in ("independent", "continuation")
        or limits is None
    ):
        reason = "declare independent or continuation and finite nonnegative tolerances"
        return Result((Finding("UNKNOWN", "control", reason=reason),), title)

    def capture(a: Any, phase: str) -> _Run | Finding:
        try:
            data = _read(run(a, target))
        except Exception:
            if debugging():
                raise
            return Finding("ERROR", phase, reason="could not run or read the fixture")
        return Finding("UNKNOWN", phase, reason=data) if isinstance(data, str) else data

    def result(control: Finding, intervention: Finding, outcome: Finding | None = None) -> Result:
        if boundary == "continuation":
            return Result((control, intervention), title, "Memory across this boundary is allowed.")
        if outcome is None:
            reason = "need stable controls and an effective intervention"
            outcome = Finding("UNKNOWN", "target_isolation", reason=reason)
        return Result((control, intervention, outcome), title)

    first = capture(prefix, "control")
    if isinstance(first, Finding):
        return result(first, Finding("UNKNOWN", "intervention", reason="need the original capture"))
    repeat = capture(prefix, "control")
    control = repeat if isinstance(repeat, Finding) else _compare_inputs(first, repeat, "control")
    if control.status == "ERROR":
        return Result((control,), title)
    if control.status == "PASS" and isinstance(repeat, _Run):
        control = _compare_scores(first, repeat, None, *limits)

    alternate = capture(alternate_prefix, "intervention")
    if isinstance(alternate, Finding):
        return result(control, alternate)
    intervention = _compare_inputs(first, alternate, "intervention")
    if boundary == "continuation" or control.status != "PASS" or intervention.status != "PASS":
        return result(control, intervention)
    assert isinstance(repeat, _Run)
    return result(control, intervention, _compare_scores(first, repeat, alternate, *limits))
