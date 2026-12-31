"""Check the weight each element carries in one optimizer update.

An element is one use of a token, transition or sample by one loss. Give it an integer ID
or a Python tuple (worker, env, episode, step) of integers, as in rollout, and repeat an ID
once per intended use. Record one Part for every backward call that reaches the update.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from . import rollout
from ._arrays import _cell_problem, _finite, _plain, _shared
from .report import Finding, _CoverageReport

_MEMBER, _WEIGHT = "membership", "effective_weights"
_HINT = "Check backward_scale and divisor against the active elements of this update."
_NOTE = "Only recorded IDs, divisors and scales are compared, not the gradient that was applied."


@dataclass(frozen=True)
class Part:
    """What one backward call applied. Read each field where the loss is reduced and scaled.

    ids are the elements left after the loss made its last selection, in any order. divisor
    is the number the local reduction divided by. backward_scale is the net factor on the
    loss before backward, with any AMP scaling undone. weights holds one fixed multiplier
    per ID. A rank that reduced nothing still needs a part with empty ids.
    """

    ids: Any
    divisor: Any = None
    backward_scale: Any = 1.0
    weights: Any = None
    rank: Any = 0


class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        _MEMBER: "Record the IDs every backward call kept after its last selection, on each rank.",
        _WEIGHT: "Read each part's divisor and backward scale where the loss is reduced.",
    }


def _target(
    keys: list[Any], rule: Any, groups: Any, denominator: Any, weights: Any
) -> tuple[list[float | None] | None, str]:
    """Each expected use's share of the loss, from the declared rule alone."""
    count = len(keys)
    if not isinstance(rule, str) or rule not in ("token_mean", "sequence_mean", "fixed"):
        return None, "reduction must be token_mean, sequence_mean or fixed"
    if (rule == "sequence_mean") != (groups is not None) or (rule == "fixed") != (
        denominator is not None
    ):
        return None, "pass groups only with sequence_mean, expected_denominator only with fixed"
    sizes: list[Any] = [count] * count
    if rule == "sequence_mean":
        labels = _plain(groups)
        lengths: Counter[Any] = Counter()
        try:
            lengths.update(labels)
        except TypeError:
            labels = None
        if not isinstance(labels, (list, tuple, range)) or len(labels) != count or None in lengths:
            return None, "sequence_mean needs one hashable group label per expected ID"
        sizes = [len(lengths) * lengths[label] for label in labels]
    elif rule == "fixed":
        value = _plain(denominator)
        if _cell_problem(value, flag=False)[0] or value <= 0:
            return None, "fixed needs a positive finite expected_denominator"
        sizes = [value] * count
    values = [1] * count if weights is None else _plain(weights)
    if not isinstance(values, (list, tuple)) or len(values) != count:
        return None, "need one expected weight per expected ID"
    pairs = zip(values, sizes, strict=True)
    shares = [None if _cell_problem(w, flag=False)[0] else w / d for w, d in pairs]
    if all(share is not None and _finite(share) for share in shares):
        return shares, ""
    # The other uses keep their shares, so a wrong weight among them still fails.
    known = [share if share is not None and _finite(share) else None for share in shares]
    return known, "every expected weight must be a number that gives a finite share"


def _read(
    part: Part, where: str, factor: float | None
) -> tuple[list[Any] | None, list[float | None], list[Finding]]:
    """The IDs one part kept and the weight it applied to each, None where that is unknown."""
    keys = rollout._ids(part.ids)
    count = len(keys or ())
    issues: list[Finding] = []
    numbers = _plain(part.divisor), _plain(part.backward_scale)
    for label, value in zip(("divisor", "backward_scale"), numbers, strict=True):
        status, reason = _cell_problem(value, flag=False)
        if label == "divisor" and not status and value <= 0:
            status, reason = "FAIL", "must be positive"
        # A part that kept nothing reduced nothing, so it needs no divisor.
        if status and (count or value is not None or label != "divisor"):
            factor = None
            issues.append(Finding(status, _WEIGHT, where, reason=f"{label} {reason}"))
    if keys is None:
        return None, [], issues
    own = [1] * count if part.weights is None else _plain(part.weights)
    if not isinstance(own, (list, tuple)) or len(own) != count:
        factor, own = None, [1] * count
        issues.append(Finding("UNKNOWN", _WEIGHT, where, reason="need one weight per ID"))
    if count and factor is not None:
        factor *= numbers[1] / numbers[0]
    applied: list[float | None] = []
    for key, weight in zip(keys, own, strict=True):
        status, reason = _cell_problem(weight, flag=False)
        if status:
            spot = where if key is None else f"{where} {rollout._where(key)}"
            issues.append(Finding(status, _WEIGHT, spot, reason=f"weight {reason}"))
        applied.append(None if status or factor is None else weight * factor)
    return keys, applied, issues


def _differences(
    wanted: list[Any],
    target: list[float | None],
    seen: list[Any],
    applied: list[float | None],
    places: list[str],
    limits: tuple[float, float],
) -> tuple[list[Finding], int]:
    """Every use whose weight differs, in the order consumed. Pairing follows check_loss."""
    declared: dict[Any, list[Any]] = {}
    for key, share in zip(wanted, target, strict=True):
        declared.setdefault(key, []).append(share)
    uses: dict[Any, list[tuple[Any, int]]] = {}
    for i, key in enumerate(seen):
        uses.setdefault(key, []).append((applied[i], i))
    found: dict[int, Finding] = {}
    heavy = 0
    for key, pairs in uses.items():
        shares = declared.get(key, [])
        if key is None or len(shares) != len(pairs) or None in shares:
            continue
        if any(value is None for value, _ in pairs):
            continue
        for a, (b, i) in zip(sorted(shares), sorted(pairs), strict=True):
            if not rollout._close(a, b, *limits):
                heavy += b > a
                spot = f"{places[i]} {rollout._where(key)}"
                found[i] = Finding("FAIL", _WEIGHT, spot, a, b)
    return [found[i] for i in sorted(found)], heavy


def check_update(
    *,
    expected_ids: Any,
    reduction: str,
    parts: Any,
    groups: Any = None,
    expected_denominator: Any = None,
    expected_weights: Any = None,
    dp_size: Any = 1,
    dp_reduce: str = "sum",
    name: str = "loss",
    atol: float = 0.0,
    rtol: float = 1e-9,
) -> Result:
    """Compare each element's declared share of one loss with what the recorded parts apply.

    List expected_ids from a record that is independent of the trainer. The declared share
    of a use is its expected weight, 1 unless given, divided by the number of uses
    (token_mean), by the number of sequences times the uses in its own sequence
    (sequence_mean, with one group label per expected ID) or by expected_denominator (fixed).

    A part applies weight * backward_scale / divisor to each of its IDs. With
    dp_reduce="mean" the ranks average their gradients, which divides that by dp_size.
    Every rank from 0 to dp_size - 1 needs a part. Repeated uses of one ID are paired in
    sorted order. Weights are compared with math.isclose and the given tolerances.
    """
    wanted = rollout._ids(expected_ids)
    target, problem = None, ""
    if wanted is not None:
        target, problem = _target(wanted, reduction, groups, expected_denominator, expected_weights)
    listed = isinstance(parts, (list, tuple)) and all(isinstance(p, Part) for p in parts)
    size = _plain(dp_size)
    factor: float | None = None
    if rollout._integer(size) and size > 0 and isinstance(dp_reduce, str):
        factor = {"sum": 1.0, "mean": 1 / size}.get(dp_reduce)
    findings: list[Finding] = []
    for known, reason in (
        (factor is not None, "dp_size must be a positive integer and dp_reduce sum or mean"),
        (listed, "parts must be a list of Part records"),
    ):
        if not known:
            problem = problem or reason
            findings.append(Finding("UNKNOWN", _MEMBER, reason=reason))

    seen: list[Any] = []
    applied: list[float | None] = []
    places: list[str] = []
    covered: set[int] = set()
    partial = bool(findings)
    for index, part in enumerate(parts if listed else ()):
        rank = _plain(part.rank)
        where = f"rank={rank} part={index}"
        if factor is not None and rollout._integer(rank) and 0 <= rank < size:
            covered.add(rank)
        elif factor is not None:
            reason = "rank must be a whole number below dp_size"
            findings.append(Finding("UNKNOWN", _MEMBER, where, reason=reason))
        keys, weights, issues = _read(part, where, factor)
        findings += issues
        if keys is None:
            partial = True
            reason = "need the IDs this part kept"
            findings.append(Finding("UNKNOWN", _MEMBER, where, reason=reason))
        seen += keys or []
        applied += weights
        places += [where] * len(weights)
    if listed and factor is not None and len(covered) < size:
        partial = True
        rank = next(r for r in range(size) if r not in covered)
        reason = f"no part recorded for {size - len(covered)} of {size} ranks"
        findings.append(Finding("UNKNOWN", _MEMBER, f"rank={rank}", reason=reason))
    if listed and _shared(expected_ids, [part.ids for part in parts]):
        reason = "record expected and consumed IDs independently"
        findings.append(Finding("UNKNOWN", _MEMBER, reason=reason))
    uses = len(seen)
    # A use outside the record has an unknown ID. It can explain a shortfall, never an excess.
    gap = max(0, len(wanted) - uses) if partial and wanted is not None else 0
    holes = None in seen or None in (wanted or ())
    seen, applied, places = seen + [None] * gap, applied + [None] * gap, places + [""] * gap
    if not (wanted and seen):
        problem = problem or "no weights to compare"

    base = rollout.check_loss(
        "update",
        expected_ids=wanted,
        consumed_ids=seen,
        expected_weights=target,
        consumed_weights=applied,
        atol=atol,
        rtol=rtol,
    )
    # Only a miscounted ID needs the reverse index from ID to the parts that consumed it.
    odd = {f.position for f in base.findings if f.check == "loss" and f.status == "FAIL"}
    spots: dict[str, list[str]] = {}
    for key, where in zip(seen, places, strict=True) if odd else ():
        if key is not None and (spot := rollout._where(key)) in odd:
            spots.setdefault(spot, []).append(where)
    note = _NOTE
    limits = rollout._tolerance(atol, rtol)
    for f in base.findings:
        reason = f.reason.replace("action", "element")
        if f.check == "loss":
            used = ", ".join(dict.fromkeys(spots.get(f.position, ())))
            if f.status == "FAIL" and used:
                reason = f"{reason}, consumed in {used}"
            # The findings above already say why IDs are missing from the record.
            if f.status != "UNKNOWN" or holes or not gap:
                findings.append(replace(f, check=_MEMBER, reason=reason))
        elif f.status == "PASS":
            findings.append(replace(f, check=_WEIGHT, reason=f"{uses} weights match"))
        elif f.status == "FAIL":
            found: list[Finding] = []
            if wanted is not None and target is not None and limits:
                found, heavy = _differences(wanted, target, seen, applied, places, limits)
            if found:
                note = f"{heavy} heavier and {len(found) - heavy} lighter than declared. {_HINT}"
            findings += found or [replace(f, check=_WEIGHT, reason=reason)]
        elif problem or not any(x.check == _WEIGHT for x in findings):
            # A located finding above already says which weight cannot be judged.
            findings.append(replace(f, check=_WEIGHT, reason=problem or reason))
    count = len(parts) if listed else 0
    boundary = f"{name}, {reduction}, parts={count}, dp_reduce={dp_reduce}, dp_size={size}"
    return Result(tuple(findings), boundary, note)
