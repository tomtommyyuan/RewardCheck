"""Verify reference scores on fixed probes and the standard sigmoid DPO loss."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, ClassVar

from ._arrays import _cell_problem, _logged, _shared
from ._rounding import Noise, recorded, rounding, settle, total
from .report import Finding, _CoverageReport, debugging


@dataclass(frozen=True)
class Probe:
    """Unpadded model input. Each mask bit selects the score predicting that token."""

    tokens: tuple[int, ...]
    positions: tuple[int, ...]
    mask: tuple[bool, ...]
    template: str
    config: str
    version: str
    pair_id: int | None = None
    side: str | None = None


@dataclass(frozen=True)
class Score:
    """Input actually scored, per-token logps or their masked sum, and capture origin."""

    probe: Probe
    logprobs: float | Sequence[float]
    source: str


@dataclass(frozen=True)
class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        "reference": "Rescore the fixed probes on an independent copy of the intended reference.",
        "cache": "Save the original input, reference version and scoring config at cache write.",
        "cache_read": "Compare the stored row with the score read at the loss for this probe.",
        "pairs": "Carry pair IDs and sides through the final completion mask and loss.",
        "margin": "Record the unscaled chosen minus rejected log-ratio for each pair.",
        "loss": "Capture each sigmoid DPO loss before the batch reduction.",
    }


def _id(x: Any) -> bool:
    return type(x) is int and x >= 0


_MISSING = {"", "unknown", "default", "unspecified", "none", "n/a", "?"}


def _tag(x: Any) -> bool:
    return isinstance(x, str) and x.strip().lower() not in _MISSING


def _binding(p: Probe) -> dict[str, Any]:
    """Keep known fields even when another part of the binding is missing."""
    if not isinstance(p, Probe):
        return {}
    known = {k: v for k in ("template", "config", "version") if _tag(v := getattr(p, k))}
    for k in ("tokens", "positions", "mask"):
        row = getattr(p, k)
        if isinstance(row, tuple) and all(type(x) is bool if k == "mask" else _id(x) for x in row):
            known[k] = row
    if p.pair_id is None and p.side is None:
        known.update(pair_id=None, side=None)
    if _id(p.pair_id):
        known["pair_id"] = p.pair_id
    if p.side in ("chosen", "rejected"):
        known["side"] = p.side
    return known


def _valid(p: Probe) -> bool:
    return (
        len(_binding(p)) == len(fields(Probe))
        and len(p.tokens) == len(p.positions) == len(p.mask)
        and any(p.mask)
    )


def _where(key: int, p: Probe) -> str:
    if isinstance(p, Probe) and _id(p.pair_id) and p.side in ("chosen", "rejected"):
        return f"probe={key} pair={p.pair_id} side={p.side}"
    return f"probe={key}"


def _read(
    issues: list[Finding], check: str, where: str, role: str, probe: Probe, row: Score | None
) -> dict[int, float]:
    """Return selected token offsets or -1 for an already summed completion."""

    def issue(status: str, why: str, position: str = where) -> None:
        issues.append(Finding(status, check, position, reason=f"{role} {why}"))

    if not isinstance(row, Score):
        issue("UNKNOWN", "needs a bound score and its capture source")
        return {}
    expected, actual = _binding(probe), _binding(row.probe)
    changed = [
        k
        for k, v in expected.items()
        if k in actual and v != actual[k] and not (role == "actor" and k == "version")
    ]
    if changed:
        issue("FAIL", "differs in " + ", ".join(changed))
    if not _valid(probe) or not _valid(row.probe):
        issue("UNKNOWN", "needs a complete binding and nonempty mask")
        return {}
    if changed:
        return {}
    if not _tag(row.source):
        issue("UNKNOWN", "needs a capture source")
    try:
        values = _logged(row.logprobs)
    except Exception:
        if debugging():
            raise
        issue("ERROR", "could not read log probabilities")
        return {}
    if isinstance(values, (tuple, list)):
        if len(values) != len(probe.mask):
            issue("UNKNOWN", "needs a score per token or a scalar masked sum")
            return {}
        selected = {i: values[i] for i, keep in enumerate(probe.mask) if keep}
    else:
        selected = {-1: values}
    for i, x in tuple(selected.items()):
        if (problem := _cell_problem(x, flag=False))[0]:
            issue(*problem, where if i == -1 else f"{where} token={i}")
            del selected[i]
    try:
        math.fsum(selected.values())
    except (OverflowError, ValueError):
        issue("UNKNOWN", "sum exceeds numerical range")
        return {}
    return selected


def _complete(scores: dict[int, float], p: Probe) -> bool:
    return -1 in scores or len(scores) == sum(p.mask)


def _added(scores: dict[int, float], count: int) -> Noise:
    """Summing count scores one after another loses about sqrt(count) roundings of the total."""
    size = math.fsum(map(abs, scores.values()))
    return rounding((4 + math.sqrt(count)) * size, recorded(*scores.values()))


def _consumed(scores: dict[int, float]) -> Noise:
    """Rounding of a sum the trainer formed itself. A captured sum should already be exact."""
    noise = _added(scores, len(scores))
    return noise._replace(likely=0.0) if -1 in scores else noise


def _softplus(x: float) -> float:
    return max(0.0, x) + math.log1p(math.exp(-abs(x)))


def _compare(
    issues: list[Finding],
    check: str,
    where: str,
    expected: float,
    actual: Any,
    noise: Noise,
    atol: float | None,
    coarse: str = "",
) -> None:
    try:
        actual = _logged(actual)
    except Exception:
        if debugging():
            raise
        issues.append(Finding("ERROR", check, where, reason="could not read recorded value"))
        return
    problem, why = _cell_problem(actual, flag=False)
    if problem:
        issues.append(Finding(problem, check, where, reason=why))
        return
    status, why = settle(expected, actual, noise, atol, coarse)
    if status != "PASS":
        issues.append(Finding(status, check, where, expected, actual, why))


def _capture(
    probes: Mapping[int, Probe],
    rows: Mapping[int, Score] | None,
    issues: list[Finding],
    check: str,
    role: str,
) -> Mapping[int, Score]:
    if isinstance(rows, Mapping) and rows.keys() == probes.keys() and all(map(_id, rows)):
        return rows
    issues.append(Finding("UNKNOWN", check, reason=f"{role} needs the same probe IDs"))
    return rows if isinstance(rows, Mapping) else {}


def _ready(probes: Mapping[int, Probe], atol: float | None) -> bool:
    valid_ids = isinstance(probes, Mapping) and bool(probes) and all(map(_id, probes))
    return valid_ids and (atol is None or (not _cell_problem(atol, flag=False)[0] and atol >= 0))


def _sources(group: Mapping[int, Score] | None) -> tuple[set[str], list[Any]]:
    values = group.values() if isinstance(group, Mapping) else ()
    rows = [r for r in values if isinstance(r, Score)]
    return {r.source.strip() for r in rows if _tag(r.source)}, [r.logprobs for r in rows]


def check_scores(
    probes: Mapping[int, Probe],
    expected: Mapping[int, Score] | None,
    observed: Mapping[int, Score] | None,
    policy: str = "frozen",
    *,
    cached: Mapping[int, Score] | None = None,
    atol: float | None = None,
) -> Result:
    """Compare trainer reads and optional cache writes to independently scored probes.

    Use the same baseline across actor updates for a frozen reference. For periodic
    sync or EMA, score independent parameter snapshots at the declared versions.
    Each mapping is keyed by the requested probe ID, even if a wrong row was served.

    The default tolerance is 1e-5 per token. A sum over many tokens also allows for float32
    rounding, up to 1e-3. Pass atol to apply one fixed limit instead.
    """
    boundary = "reference scores on supplied probes only"
    checks = {"reference": (expected, observed)}
    if cached is not None:
        checks["cache"] = (expected, cached)
        checks["cache_read"] = (cached, observed)
    if not _ready(probes, atol) or policy not in ("frozen", "periodic", "ema"):
        why = "need fixed probe IDs, a supported policy and a finite nonnegative atol"
        return Result(tuple(Finding("UNKNOWN", c, reason=why) for c in checks), boundary)
    issues: list[Finding] = []
    versions = {p.version for p in probes.values() if isinstance(p, Probe) and _tag(p.version)}
    tags, values = _sources(expected)
    read_tags, reads = _sources(observed)
    write_tags, writes = _sources(cached)
    try:
        cache_reuse = bool(tags & write_tags) or _shared(values, writes)
        read_reuse = cache_reuse or bool(tags & read_tags) or _shared(values, reads)
        aliased = _shared(writes, reads)
    except Exception:
        if debugging():
            raise
        why = "could not inspect score storage"
        return Result(tuple(Finding("ERROR", c, reason=why) for c in checks), boundary)
    for check, (control, rows) in checks.items():
        source = "cache" if check == "cache_read" else "baseline"
        start = len(issues)
        if check != "cache_read" and policy == "frozen" and len(versions) > 1:
            issues.append(Finding("FAIL", check, reason="frozen probes specify multiple versions"))
        baseline = _capture(probes, control, issues, check, source)
        captured = _capture(probes, rows, issues, check, check)
        if (check == "reference" and read_reuse) or (check == "cache" and cache_reuse):
            issues.append(Finding("UNKNOWN", check, reason="need independent baseline"))
        if check != "reference" and aliased:
            issues.append(Finding("UNKNOWN", check, reason="shared mutable score storage"))
        for key, p in probes.items():
            original, actual = baseline.get(key), captured.get(key)
            if check == "cache_read":
                if not isinstance(original, Score):
                    issues.append(Finding("UNKNOWN", check, f"probe={key}", reason="missing row"))
                    continue
                p = original.probe
            where = _where(key, p)
            left = _read(issues, check, where, source, p, original)
            right = _read(issues, check, where, check, p, actual)
            if not left or not right:
                continue
            single = -1 in left, -1 in right
            if single[0] != single[1] or (single[0] and check != "cache_read"):
                # Two captures of one total, each with its own rounding.
                if _complete(left, p) and _complete(right, p):
                    coarse = recorded(*left.values(), *right.values())
                    noise = total(_added(left, sum(p.mask)), _added(right, sum(p.mask)))
                    x, y = math.fsum(left.values()), math.fsum(right.values())
                    _compare(issues, check, where, x, y, noise, atol, coarse)
                continue
            for i, x in left.items():
                if i not in right:
                    continue
                y, coarse = right[i], recorded(x, right[i])
                noise = rounding(4 * abs(x))
                if check == "cache_read":
                    # A stored number is at most cast. Two copies in one format hide nothing.
                    noise = rounding(abs(x))
                    if recorded(x) == recorded(y):
                        x, y, coarse = float(x), float(y), ""
                spot = where if i == -1 else f"{where} token={i}"
                _compare(issues, check, spot, x, y, noise, atol, coarse)
        if len(issues) == start:
            issues.append(Finding("PASS", check, reason=f"{len(probes)} {policy} probes"))
    return Result(tuple(issues), boundary)


def check_dpo(
    probes: Mapping[int, Probe],
    policy: Mapping[int, Score],
    reference: Mapping[int, Score],
    *,
    beta: float,
    losses: Mapping[int, float],
    margins: Mapping[int, float] | None = None,
    atol: float | None = None,
) -> Result:
    """Check standard sigmoid DPO from consumed scores. Check reference identity separately.

    The default tolerance is 1e-5 and allows for float32 rounding of the scores and their
    differences, up to 1e-3. Pass atol to apply one fixed limit instead.
    """
    boundary = "standard sigmoid DPO, supplied completion scores"
    outputs = {"loss": losses}
    if margins is not None:
        outputs["margin"] = margins
    if not _ready(probes, atol) or _cell_problem(beta, flag=False)[0] or beta <= 0:
        why = "need probe IDs, finite positive beta and finite nonnegative atol"
        return Result(
            tuple(Finding("UNKNOWN", c, reason=why) for c in ("pairs", *outputs)), boundary
        )
    issues: list[Finding] = []
    actor = _capture(probes, policy, issues, "pairs", "actor")
    ref = _capture(probes, reference, issues, "pairs", "reference")
    groups: dict[int, dict[str, tuple[float, float, Noise] | None]] = {}
    versions: dict[int, tuple[str, str]] = {}
    for key, p in probes.items():
        where = _where(key, p)
        a = _read(issues, "pairs", where, "actor", p, actor.get(key))
        b = _read(issues, "pairs", where, "reference", p, ref.get(key))
        if not _valid(p) or p.pair_id is None or p.side is None:
            issues.append(Finding("UNKNOWN", "pairs", f"probe={key}", reason="need pair and side"))
            continue
        sides = groups.setdefault(p.pair_id, {})
        if p.side in sides:
            issues.append(Finding("UNKNOWN", "pairs", where, reason="ambiguous side"))
            sides[p.side] = None
        elif _complete(a, p) and _complete(b, p):
            snapshot = (actor[key].probe.version, p.version)
            if versions.setdefault(p.pair_id, snapshot) != snapshot:
                issues.append(Finding("FAIL", "pairs", where, reason="mixed versions within pair"))
                sides[p.side] = None
            else:
                noise = total(_consumed(a), _consumed(b))
                sides[p.side] = math.fsum(a.values()), math.fsum(b.values()), noise
        else:
            sides[p.side] = None
    results: dict[int, dict[str, tuple[float, Noise]]] = {}
    for pair, sides in groups.items():
        chosen, rejected = sides.get("chosen"), sides.get("rejected")
        where = f"pair={pair}"
        if chosen is None or rejected is None:
            issues.append(Finding("UNKNOWN", "pairs", where, reason="need both complete sides"))
            continue
        (pc, rc, first), (pr, rr, second) = chosen, rejected
        margin = (pc - rc) - (pr - rr)
        z = beta * margin
        if not math.isfinite(z):
            issues.append(Finding("UNKNOWN", "pairs", where, reason="DPO exceeds numerical range"))
            continue
        loss = _softplus(-z)
        # Large log ratios can cancel, so the margin itself says nothing about its rounding.
        steps = max(abs(pc - rc) + abs(pr - rr), abs(pc - pr) + abs(rc - rr))
        noise = total(first, second, rounding(2 * steps))
        likely, worst = (_softplus(beta * d - z) - loss for d in noise[:2])
        spread = total(Noise(likely, worst, noise.kind), rounding(4 * loss, noise.kind))
        results[pair] = {"margin": (margin, noise), "loss": (loss, spread)}
    if not issues:
        issues.append(Finding("PASS", "pairs", reason=f"{len(groups)} pairs"))
    for check, observed in outputs.items():
        start = len(issues)
        if not isinstance(observed, Mapping):
            issues.append(Finding("UNKNOWN", check, reason="supply results by pair ID"))
            continue
        if (
            len(results) * 2 != len(probes)
            or observed.keys() != results.keys()
            or not all(map(_id, observed))
        ):
            issues.append(Finding("UNKNOWN", check, reason="need matching complete pairs"))
        for pair, values in results.items():
            value, noise = values[check]
            _compare(issues, check, f"pair={pair}", value, observed.get(pair), noise, atol)
        if len(issues) == start:
            issues.append(Finding("PASS", check))
    return Result(tuple(issues), boundary)
