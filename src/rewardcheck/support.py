"""Check discrete actions or tokens against independently recorded constraints."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping
from typing import Any, ClassVar

from ._arrays import _cell_problem, _plain, _shared
from .report import Finding, _CoverageReport

_CHOSEN = "chosen_legal"
_MASK = "mask_match"
_MASS = "forbidden_mass"


class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        _CHOSEN: "Record the accepted action and the independent rule for its ID.",
        _MASK: "Capture the effective allow-mask at the constraint stage used for sampling.",
        _MASS: "Capture probabilities after all sampler transforms, or sum the forbidden mass there.",
    }


def _rows(value: Any, size: int) -> Any:
    rows = _plain(value)
    return rows if isinstance(rows, (list, tuple, range)) and len(rows) == size else [None] * size


def _mask(row: Any, check: str, where: str) -> tuple[bool, ...] | Finding:
    if not isinstance(row, (list, tuple)) or not row:
        return Finding("UNKNOWN", check, where, reason="record a nonempty boolean mask row")
    for action, cell in enumerate(row):
        status, reason = _cell_problem(cell, flag=True)
        if status:
            return Finding(status, check, f"{where} action={action}", reason=f"mask {reason}")
    return tuple(map(bool, row))


def _mass(
    row: Any, allowed: tuple[bool, ...], where: str, mass_atol: float, sum_atol: float
) -> Finding:
    if not isinstance(row, (list, tuple)) or len(row) != len(allowed):
        return Finding("UNKNOWN", _MASS, where, reason="probability row must match the action axis")
    for action, value in enumerate(row):
        status, reason = _cell_problem(value, flag=False)
        if status:
            return Finding(
                status, _MASS, f"{where} action={action}", reason=f"probability {reason}"
            )
        if not 0 <= value <= 1:
            return Finding(
                "FAIL",
                _MASS,
                f"{where} action={action}",
                observed=value,
                reason="probability must be in [0, 1]",
            )
    total = math.fsum(row)
    if abs(total - 1) > sum_atol:
        return Finding("FAIL", _MASS, where, 1, total, "probabilities must sum to one")
    forbidden = math.fsum(p for p, legal in zip(row, allowed, strict=True) if not legal)
    return _check_mass(forbidden, where, mass_atol)


def _check_mass(value: Any, where: str, atol: float) -> Finding:
    status, reason = _cell_problem(value, flag=False)
    if status:
        return Finding(status, _MASS, where, reason=f"forbidden mass {reason}")
    if not 0 <= value <= 1:
        return Finding("FAIL", _MASS, where, observed=value, reason="mass must be in [0, 1]")
    if value > atol:
        return Finding("FAIL", _MASS, where, atol, value, "forbidden mass exceeds tolerance")
    return Finding("PASS", _MASS, where)


def _chosen(action: Any, allowed: tuple[bool, ...], where: str) -> Finding:
    if not isinstance(action, int) or isinstance(action, bool):
        return Finding("UNKNOWN", _CHOSEN, where, reason="record an integer action index")
    if not 0 <= action < len(allowed):
        return Finding("FAIL", _CHOSEN, where, reason=f"action={action} is outside the action axis")
    if not allowed[action]:
        return Finding("FAIL", _CHOSEN, f"{where} action={action}", 1, 0, "action is forbidden")
    return Finding("PASS", _CHOSEN, where)


def _compare_mask(row: Any, allowed: tuple[bool, ...], where: str) -> Finding:
    actual = _mask(row, _MASK, where)
    if isinstance(actual, Finding):
        return actual
    if len(actual) != len(allowed):
        return Finding("UNKNOWN", _MASK, where, reason="applied mask must match the action axis")
    for action, (expected, observed) in enumerate(zip(allowed, actual, strict=True)):
        if expected != observed:
            return Finding("FAIL", _MASK, f"{where} action={action}", expected, observed)
    return Finding("PASS", _MASK, where)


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

    checks = [_CHOSEN]
    if applied_mask is not None:
        checks.append(_MASK)
    if probabilities is not None or forbidden_mass is not None:
        checks.append(_MASS)

    keys = _plain(ids)
    findings: list[Finding] = []
    if not isinstance(keys, (list, tuple, range)) or not keys:
        findings.extend(
            Finding("UNKNOWN", check, reason="record nonempty row IDs") for check in checks
        )
        return Result(tuple(findings), "accepted actions and sampler constraints")

    valid_keys = [key if _valid_id(key) else None for key in keys]
    counts = Counter(valid_keys)
    rules, actions, masks, probs, masses = (
        _rows(column, len(keys))
        for column in (allowed, chosen, applied_mask, probabilities, forbidden_mass)
    )
    if applied_mask is not None and _shared(allowed, applied_mask):
        findings.append(
            Finding("UNKNOWN", _MASK, reason="capture rules and applied masks independently")
        )

    for i, key in enumerate(valid_keys):
        if key is None or counts[key] != 1:
            findings.extend(
                Finding(
                    "UNKNOWN", check, f"row={i} id={key!r}", reason="row ID is invalid or ambiguous"
                )
                for check in checks
            )
            continue

        where = f"id={key!r}"
        rule = _mask(rules[i], _CHOSEN, where)
        if isinstance(rule, Finding):
            findings.extend(
                Finding(rule.status, check, rule.position, reason=rule.reason) for check in checks
            )
            continue
        if not any(rule):
            action = fallback.get(key) if fallback is not None else None
            if (
                not isinstance(action, int)
                or isinstance(action, bool)
                or not 0 <= action < len(rule)
            ):
                findings.append(
                    Finding(
                        "FAIL",
                        _CHOSEN,
                        where,
                        reason="all actions are disabled; declare a valid fallback",
                    )
                )
            else:
                rule = tuple(j == action for j in range(len(rule)))
        if any(rule):
            findings.append(_chosen(actions[i], rule, where))

        if applied_mask is not None:
            findings.append(_compare_mask(masks[i], rule, where))
        if probabilities is not None:
            findings.append(_mass(probs[i], rule, where, atol, sum_atol))
        elif forbidden_mass is not None:
            findings.append(_check_mass(masses[i], where, atol))

    return Result(tuple(findings), "accepted actions and sampler constraints")


def _valid_id(key: Any) -> bool:
    if isinstance(key, tuple):
        return bool(key) and all(map(_valid_id, key))
    return isinstance(key, (str, int)) and not isinstance(key, bool)
