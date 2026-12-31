"""Check discrete actions or tokens against independently recorded constraints."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import replace
from typing import Any, ClassVar

from ._arrays import _cell_problem, _half_kind, _logged, _plain, _shared
from .report import Finding, _CoverageReport

_CHOSEN = "chosen_legal"
_MASK = "mask_match"
_MASS = "forbidden_mass"
_Mask = list[bool | None]


class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        _CHOSEN: "Record the accepted action and the independent rule for its ID.",
        _MASK: "Capture the effective allow-mask at the constraint stage used for sampling.",
        _MASS: "Capture probabilities after all sampler transforms, or sum the forbidden mass there.",
    }


def _rows(value: Any, size: int) -> Any:
    rows = _plain(value)
    return rows if isinstance(rows, (list, tuple, range)) and len(rows) == size else [None] * size


def _mask(row: Any, check: str, where: str) -> tuple[_Mask, Finding | None]:
    if not isinstance(row, (list, tuple)) or not row:
        return [], Finding("UNKNOWN", check, where, reason="record a nonempty boolean mask row")
    mask: _Mask = []
    issue = None
    for action, cell in enumerate(row):
        status, reason = _cell_problem(cell, flag=True)
        mask.append(None if status else bool(cell))
        if status and (issue is None or (status == "FAIL" and issue.status != "FAIL")):
            issue = Finding(status, check, f"{where} action={action}", reason=f"mask {reason}")
    return mask, issue


def _distribution(
    row: Any, allowed: _Mask, where: str, atol: float, sum_atol: float, precision: str
) -> list[Finding]:
    if not isinstance(row, (list, tuple)) or not row:
        return [Finding("UNKNOWN", _MASS, where, reason="record a probability row")]
    aligned = len(row) == len(allowed)
    known = []
    forbidden = []
    missing = None
    for action, value in enumerate(row):
        status, reason = _cell_problem(value, flag=False)
        if not status and not 0 <= value <= 1:
            status, reason = "FAIL", "must be in [0, 1]"
        if status:
            issue = Finding(
                status, _MASS, f"{where} action={action}", reason=f"probability {reason}"
            )
            if status == "FAIL":
                return [issue]
            missing = issue
        else:
            known.append(value)
            if aligned and allowed[action] is False:
                forbidden.append(value)

    # Unknown entries can only increase either sum. Keep both violations visible.
    total = math.fsum(known)
    delta = total - 1
    issues = []
    if delta > sum_atol or (aligned and missing is None and -delta > sum_atol):
        status, reason = "FAIL", "probabilities must sum to one"
        if precision:
            bound = math.fsum(
                _logged(p, precision).half_step(-delta) for p in known if p or delta < 0
            )
            if abs(delta) <= sum_atol + bound:
                status, reason = (
                    "UNKNOWN",
                    f"{precision} rounding could explain the normalization gap",
                )
        issues.append(Finding(status, _MASS, where, 1, total, reason))
    if not aligned:
        return issues or [
            Finding("UNKNOWN", _MASS, where, reason="probability row must match the action axis")
        ]
    mass = _check_mass(math.fsum(forbidden), where, atol)
    if mass.status == "FAIL":
        issues.append(mass)
    return issues or [missing or mass]


def _check_mass(value: Any, where: str, atol: float) -> Finding:
    status, reason = _cell_problem(value, flag=False)
    if status:
        return Finding(status, _MASS, where, reason=f"forbidden mass {reason}")
    if not 0 <= value <= 1:
        return Finding("FAIL", _MASS, where, observed=value, reason="mass must be in [0, 1]")
    if value > atol:
        return Finding("FAIL", _MASS, where, atol, value, "forbidden mass exceeds tolerance")
    return Finding("PASS", _MASS, where)


def _chosen(action: Any, allowed: _Mask, where: str) -> Finding:
    if not any(allowed) and None not in allowed:
        return Finding(
            "FAIL", _CHOSEN, where, reason="all actions are disabled; declare a valid fallback"
        )
    if not isinstance(action, int) or isinstance(action, bool):
        return Finding("UNKNOWN", _CHOSEN, where, reason="record an integer action index")
    if not 0 <= action < len(allowed):
        return Finding("FAIL", _CHOSEN, where, reason=f"action={action} is outside the action axis")
    if allowed[action] is False:
        return Finding("FAIL", _CHOSEN, f"{where} action={action}", 1, 0, "action is forbidden")
    return Finding("PASS", _CHOSEN, where)


def _compare_mask(row: Any, allowed: _Mask, where: str) -> Finding:
    actual, issue = _mask(row, _MASK, where)
    if len(actual) != len(allowed):
        return issue or Finding(
            "UNKNOWN", _MASK, where, reason="applied mask must match the action axis"
        )
    for action, (expected, observed) in enumerate(zip(allowed, actual, strict=True)):
        if expected is not None and observed is not None and expected != observed:
            return Finding("FAIL", _MASK, f"{where} action={action}", expected, observed)
    return issue or Finding("PASS", _MASK, where)


def check_arrays(
    *,
    ids: Any,
    chosen: Any,
    allowed: Any,
    applied_mask: Any = None,
    probabilities: Any = None,
    forbidden_mass: Any = None,
    fallback: Mapping[Hashable, int] | None = None,
    atol: float = 0.0,
    sum_atol: float = 1e-6,
) -> Result:
    """Check aligned rows keyed by unique request/step IDs. Use only accepted actions.

    Provide dense allow-mask rows (True/1 means legal) over zero-based action indices.
    Supply the sampler's effective mask, probabilities after all sampler transforms,
    or independently measured forbidden mass for those same rows. For an all-false
    rule row, `fallback[id]` may declare exactly one allowed action on the same axis.
    In that case compare the effective mask and distribution after applying fallback.
    `atol` bounds forbidden mass and `sum_atol` bounds probability normalization error.
    """
    if probabilities is not None and forbidden_mass is not None:
        raise ValueError("supply either probabilities or forbidden_mass")
    for name, limit in (("atol", atol), ("sum_atol", sum_atol)):
        if _cell_problem(limit, flag=False)[0] or not 0 <= limit < 1:
            raise ValueError(f"{name} must be finite and in [0, 1)")

    evidence = {_CHOSEN: chosen}
    if applied_mask is not None:
        evidence[_MASK] = applied_mask
    if probabilities is not None or forbidden_mass is not None:
        evidence[_MASS] = probabilities if probabilities is not None else forbidden_mass

    keys = _plain(ids)
    findings: list[Finding] = []
    if not isinstance(keys, (list, tuple, range)) or not keys:
        findings.extend(
            Finding("UNKNOWN", check, reason="record nonempty row IDs") for check in evidence
        )
        return Result(tuple(findings), "accepted actions and sampler constraints")

    valid_keys = [key if _valid_id(key) else None for key in keys]
    counts = Counter(valid_keys)
    rules = _rows(allowed, len(keys))
    columns = {check: _rows(value, len(keys)) for check, value in evidence.items()}
    for check, value in evidence.items():
        if value is not None and _shared(allowed, value):
            findings.append(
                Finding("UNKNOWN", check, reason="capture rules and sampler data independently")
            )

    for i, key in enumerate(valid_keys):
        where = f"id={key!r}"
        if key is not None and counts[key] == 1:
            rule, issue = _mask(rules[i], _CHOSEN, where)
            if fallback is not None and not any(rule):
                action = fallback.get(key)
                if (
                    isinstance(action, int)
                    and not isinstance(action, bool)
                    and 0 <= action < len(rule)
                ):
                    # Only a missing bit elsewhere could disable this fallback action.
                    rule[action] = True
                    if None in rule:
                        rule[action] = None
        else:
            where = f"row={i} {where}"
            rule = []
            issue = Finding("UNKNOWN", _CHOSEN, where, reason="row ID is invalid or ambiguous")

        row = [_chosen(columns[_CHOSEN][i], rule, where)] if rule else []
        if _MASK in columns:
            row.append(_compare_mask(columns[_MASK][i], rule, where))
        if probabilities is not None:
            precision = _half_kind(probabilities)
            if isinstance(probabilities, (list, tuple)) and len(probabilities) == len(keys):
                precision = _half_kind(probabilities[i])
            row.extend(_distribution(columns[_MASS][i], rule, where, atol, sum_atol, precision))
        elif forbidden_mass is not None:
            row.append(_check_mass(columns[_MASS][i], where, atol))

        if issue:
            findings.extend(replace(issue, check=check) for check in evidence)
        findings.extend(f for f in row if not issue or f.status == "FAIL")

    return Result(tuple(findings), "accepted actions and sampler constraints")


def _valid_id(key: Any) -> bool:
    if isinstance(key, tuple):
        return bool(key) and all(map(_valid_id, key))
    return isinstance(key, (str, int)) and not isinstance(key, bool)
