"""Check captured observations, right padding and the samples a loss actually uses.

Give each action an integer ID or a Python tuple (worker, env, episode, step) of integers.
Use a flat list of such tuples for composite IDs. A matrix with four integer columns could
instead be four parallel environments. Read arrays in bulk after collecting a small sample.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from ._arrays import _cell_problem, _grid, _plain, _shape, _shared, _snapshot
from .report import Finding, Report, _CoverageReport  # noqa: F401 - keep rollout.Report available

_ID = int | tuple[int, int, int, int]
_Records = list[_ID | None]
_TOLERANCE = "atol and rtol must be finite and nonnegative"


@dataclass(frozen=True)
class Result(_CoverageReport):
    """Sample counts refer to actions, valid mask cells or loss uses, including repeats."""

    expected: int | None = None
    observed: int | None = None

    probes: ClassVar[dict[str, str]] = {
        "observations": "Copy the actor input before stepping and read back the same action after storage.",
        "padding": "Compare each trajectory with its length before padding, including the last action.",
        "padded_ids": "Send action IDs through the same split and padding as the observations.",
        "restored_ids": "Read action IDs after the inverse transform in the original rollout order.",
        "loss": "Record IDs after this loss applies its own selection, just before reduction.",
        "loss_weights": "Capture the weight applied to each selected row alongside its action ID.",
        "denominator": "Record the divisor used by the reduction after masking and weighting.",
    }


def _integer(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _ids(records: Any) -> _Records | None:
    rows = records if isinstance(records, (list, tuple)) else _plain(records)
    if not isinstance(rows, (list, tuple, range)):
        return None
    keys: _Records = []
    for row in rows:
        value = _plain(row)
        if _integer(value):
            keys.append(value)
        elif isinstance(row, tuple) and len(value) == 4 and all(map(_integer, value)):
            keys.append((value[0], value[1], value[2], value[3]))
        else:
            keys.append(None)
    # Explicit holes retain a known row count. An unrecognized grid has no such guarantee.
    if all(k is None for k in keys) and any(row is not None for row in rows):
        return None
    return keys


def _where(key: _ID) -> str:
    if isinstance(key, int):
        return f"id={key}"
    worker, env, episode, step = key
    return f"worker={worker} env={env} episode={episode} t={step}"


def _unknown(check: str, reason: str) -> Finding:
    return Finding("UNKNOWN", check, reason=reason)


def _index(records: _Records, side: str, issues: list[Finding]) -> dict[_ID, int]:
    """Keep all unambiguous pairs, even if another capture is incomplete."""
    counts = Counter(records)
    for key, count in counts.items():
        if key is None:
            issues.append(_unknown("observations", f"{side} has missing or invalid IDs"))
        elif count > 1:
            issues.append(_unknown("observations", f"ambiguous {side} ID at {_where(key)}"))
    return {key: i for i, key in enumerate(records) if key is not None and counts[key] == 1}


def _tolerance(atol: Any, rtol: Any) -> tuple[float, float] | None:
    limits = _plain(atol), _plain(rtol)
    return None if any(_cell_problem(x, False)[0] or x < 0 for x in limits) else limits


def _close(a: float, b: float, atol: float, rtol: float) -> bool:
    if atol == rtol == 0:
        return a == b  # avoid rounding integer features through float
    return math.isclose(a, b, abs_tol=atol, rel_tol=rtol)


def _nonfinite(x: Any) -> str | None:
    """Locate a nonfinite feature when shape or ID validation prevented comparison."""
    if isinstance(x, (list, tuple)):
        for i, value in enumerate(x):
            index = _nonfinite(value)
            if index is not None:
                return f"[{i}]{index}"
    elif _cell_problem(x, flag=False)[0] == "FAIL":
        return ""
    return None


def _difference(a: Any, b: Any, atol: float, rtol: float) -> Finding | None:
    """Keep the feature axes for the first difference in one pair of observations."""
    if isinstance(a, (list, tuple)):
        missing = None
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            issue = _difference(x, y, atol, rtol)
            if issue:
                issue = replace(issue, position=f"[{i}]{issue.position}")
                if issue.status == "FAIL":
                    return issue
                missing = missing or issue
        return missing
    if isinstance(a, bool) and isinstance(b, bool):
        return None if a == b else Finding("FAIL", "observations", expected=a, observed=b)
    for side, value in (("actor", a), ("stored", b)):
        status, reason = _cell_problem(value, flag=False)
        if status:
            return Finding(status, "observations", reason=f"{side} observation {reason}")
    if _close(a, b, atol, rtol):
        return None
    return Finding("FAIL", "observations", expected=a, observed=b)


def check_observations(
    actor: Any,
    stored: Any,
    *,
    actor_ids: Any,
    stored_ids: Any,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> Result:
    """Pair independently copied actor and buffer observations in the same representation.

    Pass [sample, ...] arrays or a dict of such arrays, one per field. ID order may differ.
    Capture each side at the same preprocessing stage. Numeric features must agree
    exactly by default. Explicit tolerances follow math.isclose. A matching frame cannot
    establish its age or prove that the actor saw the intended environment output.
    """
    keys, read = _ids(actor_ids), _ids(stored_ids)
    issues: list[Finding] = []

    def result(*first: Finding) -> Result:
        return Result(
            (*first, *issues),
            "actor input and stored observation",
            "Only captured contents are checked. Equal frames can hide timing errors.",
            None if keys is None else len(keys),
            None if read is None else len(read),
        )

    limits = _tolerance(atol, rtol)
    if not keys or not read:
        issues.append(_unknown("observations", "need nonempty action IDs on both sides"))
    left, right = _index(keys or [], "actor", issues), _index(read or [], "stored", issues)
    if limits is None:
        issues.append(_unknown("observations", _TOLERANCE))
        left, right = {}, {}
    else:
        atol, rtol = limits
    if left.keys() != right.keys():
        issues.append(_unknown("observations", "the captures must cover the same action IDs"))
    if isinstance(actor, Mapping) != isinstance(stored, Mapping):
        issues.append(_unknown("observations", "capture the same fields on both sides"))
        left, right = {}, {}
    actor = dict(actor.items()) if isinstance(actor, Mapping) else {"obs": actor}
    stored = dict(stored.items()) if isinstance(stored, Mapping) else {"obs": stored}
    if _shared(tuple(actor.values()), tuple(stored.values())):
        reason = "the captures share storage. Copy or clone the actor input before step"
        issues.append(_unknown("observations", reason))
    names = dict.fromkeys((*actor.keys(), *stored.keys()))
    if not names or set(actor.keys()) != set(stored.keys()):
        issues.append(_unknown("observations", "need identical nonempty observation fields"))
    fields = {}
    columns: list[tuple[str, str, Any, _Records | None]] = []
    converted: dict[int, Any] = {}
    for name in names:
        a = _snapshot(converted, actor.get(name))
        b = _snapshot(converted, stored.get(name))
        columns.extend(((name, "actor", a, keys), (name, "stored", b, read)))
        if any(
            not isinstance(x, (list, tuple)) or len(x) != n
            for x, n in ((a, len(keys or [])), (b, len(read or [])))
        ):
            issues.append(_unknown("observations", f"field={name} needs one row per action ID"))
            continue
        fields[name] = a, b
    shapes: dict[str, tuple[int, ...]] = {}
    for key, i in left.items():
        if key not in right:
            continue
        j = right[key]
        for name, (a, b) in fields.items():
            position = f"{_where(key)} field={name}"
            # Most simulator frames are matching flat float vectors. Check those in one pass.
            x, y = a[i], b[j]
            if (
                isinstance(x, list)
                and isinstance(y, list)
                and x
                and len(x) == len(y)
                and all(
                    type(u) is float and type(v) is float and u == v and math.isfinite(u)
                    for u, v in zip(x, y, strict=True)
                )
                and shapes.setdefault(name, (len(x),)) == (len(x),)
            ):
                continue
            shape = _shape(a[i])
            if shape is None or 0 in shape or shape != _shape(b[j]):
                issues.append(_unknown("observations", f"{position} needs matching feature shapes"))
                continue
            if shape != shapes.setdefault(name, shape):
                issues.append(_unknown("observations", f"{position} has a different feature shape"))
            issue = _difference(a[i], b[j], atol, rtol)
            if not issue:
                continue
            issue = replace(issue, position=position + issue.position)
            if issue.status == "UNKNOWN":
                issues.append(issue)
                continue
            if not issue.reason:
                # Only name a candidate source for an exact, unique match of the whole field.
                matches = [k for k, index in left.items() if a[index] == b[j]]
                if len(matches) == 1:
                    hint = f"stored field matches the actor at {_where(matches[0])}"
                    issue = replace(issue, reason=hint)
            return result(issue)
    if issues:
        for name, side, values, ids in columns:
            if isinstance(values, (list, tuple)):
                for index, row in enumerate(values):
                    feature = _nonfinite(row)
                    if feature is not None:
                        sample = ids[index] if ids and index < len(ids) else None
                        pos = _where(sample) if sample is not None else f"row={index}"
                        return result(
                            Finding(
                                "FAIL",
                                "observations",
                                f"{pos} field={name}{feature}",
                                reason=f"{side} observation is not finite",
                            )
                        )
        return result()
    return result(Finding("PASS", "observations", reason=f"{len(left)} paired observations match"))


def _order(check: str, expected: _Records | None, recorded: Any, count: int) -> Finding:
    """Compare IDs in trajectory order, independently of the mask under test."""
    if not expected or len(expected) != count:
        return _unknown(check, "need one expected ID per original action")
    counts = Counter(expected)
    seen = _ids(recorded)
    if seen is None:
        return _unknown(check, "missing or invalid action IDs")
    for i, (left, right) in enumerate(zip(expected, seen, strict=False)):
        if left is not None and counts[left] == 1 and right is not None and left != right:
            return Finding(
                "FAIL", check, f"index={i}", reason=f"expected {_where(left)}, got {_where(right)}"
            )
    if len(seen) != count:
        return Finding("FAIL", check, "action count", count, len(seen))
    if None in counts or None in seen or len(counts) != count:
        return _unknown(check, "need unique expected IDs and complete observed action IDs")
    return Finding("PASS", check, reason=f"{count} action IDs in original order")


def check_padding(
    mask: Any,
    *,
    lengths: Any,
    padded_ids: Any = None,
    expected_ids: Any = None,
    restored_ids: Any = None,
) -> Result:
    """Check a [time, trajectory] mask against independent pre-padding lengths.

    For an identity check, supply flat expected_ids in original trajectory order (all of
    column 0, then column 1, ...), and padded_ids of shape [time, trajectory], restored_ids
    in original flat order, or both. Padding may carry arbitrary IDs. To check a loss,
    capture the samples that reach its reduction separately with check_loss.
    """
    marks, sizes = _plain(mask), _plain(lengths)
    steps = len(marks) if isinstance(marks, (list, tuple)) else 0
    width = len(sizes) if isinstance(sizes, (list, tuple)) else 0
    grid = _grid(marks, steps, width, True) if steps and width else None
    findings: list[Finding] = []
    # An unreadable mask need not hide a reordered action after the inverse transform.
    valid = width > 0 and all(_integer(n) and n >= 0 for n in sizes)
    expected = sum(sizes) if valid else None
    observed = None
    if not valid or grid is None or max(sizes) > steps:
        findings.append(_unknown("padding", "need a [T, N] mask and N integer lengths in [0, T]"))
    if grid is None and steps and width:
        # One malformed time slice cannot excuse losing a real step in a complete slice.
        grid = [(_grid([row], 1, width, True) or [[]])[0] for row in marks]
    elif grid is not None:
        observed = 0
    if grid is not None:
        for t, row in enumerate(grid):
            for col, value in enumerate(row):
                pos = f"trajectory={col} t={t}"
                length = sizes[col]
                status, why = _cell_problem(value, flag=True)
                if status:
                    findings.append(Finding(status, "padding", pos, reason=f"mask {why}"))
                    observed = None
                else:
                    if observed is not None:
                        observed += int(value)
                    if _integer(length) and 0 <= length <= steps and value != (t < length):
                        why = "real action dropped" if t < length else "padding included"
                        findings.append(
                            Finding("FAIL", "padding", pos, int(t < length), value, why)
                        )
        if not findings:
            if expected:
                counts = f"{expected} valid actions in {steps * width} cells"
                findings.append(Finding("PASS", "padding", reason=counts))
            else:
                findings.append(_unknown("padding", "no valid actions to check"))
    original = _ids(expected_ids)
    if padded_ids is not None or (expected_ids is not None and restored_ids is None):
        padded = padded_ids if isinstance(padded_ids, (list, tuple)) else _plain(padded_ids)
        rows = None
        if (
            valid
            and isinstance(padded, (list, tuple))
            and (not steps or len(padded) == steps)
            and max(sizes) <= len(padded)
        ):
            cells = [
                row if isinstance(row, (list, tuple)) and len(row) == width else ()
                for row in padded
            ]
            if not all(cells):
                findings.append(_unknown("padded_ids", "expected one ID column per trajectory"))
            rows = [
                cells[t][j] if cells[t] else None for j, n in enumerate(sizes) for t in range(n)
            ]
        findings.append(_order("padded_ids", original, rows, expected or 0))
    if restored_ids is not None:
        count = expected if expected is not None else len(original or ())
        findings.append(_order("restored_ids", original, restored_ids, count))
    return Result(
        tuple(findings), "right-padded trajectories", expected=expected, observed=observed
    )


def _weights(
    wanted: _Records | None,
    seen: _Records | None,
    expected: Any,
    actual: Any,
    limits: tuple[float, float] | None,
) -> Finding:
    """Repeated uses are interchangeable only within the same action ID."""
    check = "loss_weights"

    def unpaired(reason: str) -> Finding:
        if (pos := _nonfinite(recorded)) is not None:
            return Finding("FAIL", check, f"consumed{pos}", reason="weight is not finite")
        return _unknown(check, reason)

    recorded = _plain(actual)
    if expected is None or actual is None:
        return unpaired("need both expected and consumed weights")
    groups: list[dict[_ID, list[float]]] = []
    incomplete: set[_ID] = set()
    for ids, values in ((wanted, _plain(expected)), (seen, recorded)):
        if not ids or _shape(values) != (len(ids),):
            return unpaired("need one weight per ID in both flat arrays")
        group: dict[_ID, list[float]] = {}
        for i, (key, weight) in enumerate(zip(ids, values, strict=True)):
            status, reason = _cell_problem(weight, flag=False)
            if status == "FAIL":
                pos = _where(key) if key is not None else f"row={i}"
                return Finding(status, check, pos, reason=f"weight {reason}")
            if key is None:
                continue
            if status:
                incomplete.add(key)
            else:
                group.setdefault(key, []).append(weight)
        groups.append(group)
    if limits is None:
        return _unknown(check, _TOLERANCE)
    left, right = groups
    # Unknown IDs on both sides could supply matching uses in a different order.
    if wanted and seen and None in wanted and None in seen:
        return _unknown(check, "both weight lists have missing IDs")
    for key, weights in left.items():
        used = right.get(key, [])
        if key in incomplete or len(weights) != len(used):
            incomplete.add(key)
            continue
        for a, b in zip(sorted(weights), sorted(used), strict=True):
            if not _close(a, b, *limits):
                return Finding("FAIL", check, _where(key), a, b, "different weight for this action")
    if incomplete or left.keys() != right.keys() or None in (wanted or ()) or None in (seen or ()):
        return _unknown(check, "cannot pair every weight by action ID")
    return Finding("PASS", check, reason="weights match for each action")


def _denominator(a: Any, b: Any, limits: tuple[float, float] | None) -> Finding:
    a, b = _plain(a), _plain(b)
    check = "denominator"
    status, reason = _cell_problem(b, False)
    if status == "FAIL":
        return Finding(status, check, reason=f"actual divisor {reason}")
    if _cell_problem(a, False)[0] or a <= 0 or status:
        return _unknown(check, "need a positive expected divisor and the actual divisor")
    if b > 0:
        if limits is None:
            return _unknown(check, _TOLERANCE)
        if _close(a, b, *limits):
            return Finding("PASS", check, reason="reduction divisor matches")
    return Finding("FAIL", check, expected=a, observed=b, reason="check the reduction divisor")


def check_loss(
    name: str,
    *,
    expected_ids: Any,
    consumed_ids: Any = None,
    expected_weights: Any = None,
    consumed_weights: Any = None,
    expected_denominator: Any = None,
    denominator: Any = None,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> Result:
    """Compare the multiset of expected action IDs with actual uses by one named loss.

    Repeat an expected ID once per intended use. Exclude any burn-in or inactive agents
    according to this loss's contract. Pass flat IDs captured after selection, not the
    candidate rows at the function entrance. Order does not affect this check.

    Optional flat weight arrays follow their respective ID lists. Each action's repeated
    weights are paired in sorted order. Supply a positive expected denominator and the
    divisor actually used for a separate reduction check. Neither is inferred. Numbers
    must agree exactly by default. Explicit tolerances follow math.isclose.
    """
    wanted, seen = _ids(expected_ids), _ids(consumed_ids)
    findings = []
    if not isinstance(name, str) or not name.strip():
        findings.append(_unknown("loss", "name the loss being checked"))
    elif wanted is None or seen is None:
        findings.append(_unknown("loss", "need expected IDs and IDs actually consumed by the loss"))
    elif not wanted and not seen:
        findings.append(_unknown("loss", "no uses to check"))
    else:
        target, actual = Counter(wanted), Counter(seen)
        required = target | actual  # maximum known multiplicity of each ID on either side
        if None in required:
            findings.append(_unknown("loss", "missing or invalid action IDs"))
            if len(wanted) != len(seen):
                findings.append(Finding("FAIL", "loss", "total uses", len(wanted), len(seen)))
            elif required.total() - required[None] > len(wanted):
                findings.append(
                    Finding(
                        "FAIL", "loss", reason="missing IDs cannot reconcile the per-action counts"
                    )
                )
        for key in required:
            if key is None:
                continue
            # A missing label might account for a shortfall, never for too many uses.
            if target[key] > actual[key] + actual[None] or actual[key] > target[key] + target[None]:
                reason = "missing uses" if target[key] > actual[key] else "extra uses"
                findings.append(
                    Finding("FAIL", "loss", _where(key), target[key], actual[key], reason)
                )
        if not findings:
            findings.append(Finding("PASS", "loss", reason=f"{len(seen)} uses match"))
    limits = _tolerance(atol, rtol)
    if expected_weights is not None or consumed_weights is not None:
        findings.append(_weights(wanted, seen, expected_weights, consumed_weights, limits))
    if expected_denominator is not None or denominator is not None:
        findings.append(_denominator(expected_denominator, denominator, limits))
    return Result(
        tuple(findings),
        f"{name} loss",
        "Only the supplied sample IDs, weights and reduction denominator are checked.",
        None if wanted is None else len(wanted),
        None if seen is None else len(seen),
    )
