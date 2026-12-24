"""Independent numerical judge for GRPO advantages at the compute_loss entry (pure stdlib)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .report import Finding, Report

Key = tuple[str, str]  # (prompt, completion)
Groups = dict[str, list[str]]
Rows = list[tuple[Key, float | None]]
Pos = tuple[int, int]  # (group, answer) in original mapping order

TOL = 2e-6
EPS = 1e-4


@dataclass
class Capture:
    primary: Rows
    monitor: Rows | None
    advantages: list[tuple[Key, float]]
    initial: str
    # Several weighted score columns: the largest single term and how many were summed.
    magnitude: float = 0.0
    terms: int = 1


@dataclass
class _Arm:
    primary: dict[Pos, float | None]
    monitor: dict[Pos, float | None] | None
    adv: dict[Pos, float]
    magnitude: float = 0.0
    terms: int = 1


def _pos(pos: Pos) -> str:
    return f"group={pos[0]} answer={pos[1]}"


def _close(a: float, b: float, extra: float = 0.0) -> bool:
    return a == b or abs(a - b) <= max(TOL, extra)


def _index(groups: Groups) -> dict[Key, Pos] | None:
    index: dict[Key, Pos] = {}
    for g, (prompt, answers) in enumerate(groups.items()):
        for a, answer in enumerate(answers):
            if (prompt, answer) in index:
                return None
            index[(prompt, answer)] = (g, a)
    return index or None


def _align(
    rows: Sequence[tuple[Key, float | None]],
    index: dict[Key, Pos],
    what: str,
    check: str,
    optional: bool,
) -> tuple[dict[Pos, float | None], list[Finding]]:
    seen: dict[Pos, float | None] = {}
    for key, value in rows:
        pos = index.get(key)
        if pos is None:
            reason = f"{what}: row does not match any declared text, identity not preserved"
            return {}, [Finding("UNKNOWN", "identity", reason=reason)]
        if pos in seen:
            reason = f"{what}: duplicate row, identity ambiguous"
            return {}, [Finding("UNKNOWN", "identity", _pos(pos), reason=reason)]
        if value is None:
            valid = optional
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
            valid = valid and math.isfinite(value)
        if not valid:
            reason = f"{what}: expected a finite scalar"
            return {}, [Finding("ERROR", check, _pos(pos), reason=reason)]
        seen[pos] = value
    lost = sorted(pos for pos in index.values() if pos not in seen)
    reason = f"{what}: declared row missing from capture"
    return seen, [Finding("FAIL", "identity", _pos(pos), reason=reason) for pos in lost]


def _load(
    capture: Capture, index: dict[Key, Pos], arm: str, check: str
) -> tuple[_Arm | None, list[Finding]]:
    primary, found = _align(capture.primary, index, f"{arm} primary", check, True)
    adv, more = _align(capture.advantages, index, f"{arm} advantages", check, False)
    found += more
    monitor = None
    if capture.monitor is not None:
        what = f"{arm} monitor"
        monitor, more = _align(capture.monitor, index, what, "monitor.eligibility", True)
        found += more
    if found:
        return None, found
    values = {pos: value for pos, value in adv.items() if value is not None}
    ok = Finding("PASS", "identity", reason=f"{arm} rows match declared texts")
    return _Arm(primary, monitor, values, capture.magnitude, capture.terms), [ok]


def _eligible(arm: _Arm, pos: Pos) -> bool:
    return arm.primary[pos] is not None or (
        arm.monitor is not None and arm.monitor[pos] is not None
    )


def _numeric(arm: _Arm, sizes: list[int], scale: str) -> list[Finding]:
    findings: list[Finding] = []
    everyone = [(g, a) for g, size in enumerate(sizes) for a in range(size)]
    scored = [arm.primary[pos] or 0.0 for pos in everyone if _eligible(arm, pos)]
    wide = _spread(scored, 1)[1] if scored else 0.0  # what scale_rewards="batch" divides by
    for g, size in enumerate(sizes):
        rows = [(g, a) for a in range(size)]
        rewards = {pos: arm.primary[pos] or 0.0 for pos in rows if _eligible(arm, pos)}
        count = len(rewards)
        mean = math.fsum(rewards.values()) / count if count else 0.0
        spread = 0.0
        if count >= 2:
            spread = math.sqrt(math.fsum((r - mean) ** 2 for r in rewards.values()) / (count - 1))
        divisor = {"none": 1.0, "group": spread + EPS, "batch": wide + EPS}[scale]
        expected = {pos: (rewards[pos] - mean) / divisor if pos in rewards else 0.0 for pos in rows}
        testable = rows if count >= 2 else [pos for pos in rows if pos not in rewards]
        # Subtraction of a large common offset can destroy the float32 signal.
        largest = max(max(map(abs, rewards.values()), default=0.0), arm.magnitude)
        risk = 4 * arm.terms * 2**-23 * largest / divisor
        # Rounding far below the spread of the advantages cannot hide a routing mistake.
        width = max(expected.values()) - min(expected.values())
        extra = risk if risk <= 1e-3 * width else 0.0
        bad = [pos for pos in testable if not _close(arm.adv[pos], expected[pos], extra)]
        for pos in bad:
            if pos in rewards and abs(arm.adv[pos] - expected[pos]) <= risk:
                findings.append(
                    Finding("UNKNOWN", "advantage", _pos(pos), reason="float32 cancellation risk")
                )
                continue
            reason = (
                "advantage differs from independent recomputation, check score routing, "
                "grouping and scale_rewards"
                if pos in rewards
                else "row without any score must have zero advantage"
            )
            findings.append(
                Finding("FAIL", "advantage", _pos(pos), expected[pos], arm.adv[pos], reason)
            )
        if bad:
            continue
        if count < 2:
            status, reason = "UNKNOWN", "fewer than two eligible scores, group relation not tested"
        elif max(rewards.values()) - min(rewards.values()) <= max(TOL * divisor, 2**-23 * largest):
            status, reason = "UNKNOWN", "scores do not distinguish answers at this precision"
        else:
            status, reason = "PASS", "advantages match independent recomputation from given scores"
        findings.append(Finding(status, "advantage", f"group={g}", reason=reason))
    return findings


def _pairing(base: _Arm, mon: _Arm | None, baseline: Capture, monitored: Capture) -> str:
    if mon is None:
        return "monitored arm identity or receipts not trusted, no attribution"
    if not baseline.initial or baseline.initial != monitored.initial:
        return "initial model state not matched between arms, no attribution"
    if base.monitor is not None or mon.monitor is None:
        return "arms must differ only by the declared monitor column, no attribution"
    if base.primary != mon.primary:
        return "primary scores drifted between arms, no attribution"
    return ""


def _eligibility(mon: _Arm) -> list[Finding]:
    assert mon.monitor is not None
    missing = sorted(pos for pos, value in mon.primary.items() if value is None)
    flipped = [pos for pos in missing if mon.monitor[pos] is not None]
    if flipped:
        reason = "weight-0 monitor score makes a row without primary score eligible"
        return [Finding("FAIL", "monitor.eligibility", _pos(p), 0.0, 1.0, reason) for p in flipped]
    if len(missing) == len(mon.primary):
        reason = "no primary or monitor score in batch, eligibility not informative"
        return [Finding("UNKNOWN", "monitor.eligibility", reason=reason)]
    reason = "derived eligibility unchanged on observed rows, "
    reason += (
        "monitor also missing wherever primary is missing, finite-monitor case not covered"
        if missing
        else "no missing primary score, missing-score eligibility not covered"
    )
    return [Finding("PASS", "monitor.eligibility", reason=reason)]


def _signal(base: _Arm, mon: _Arm) -> list[Finding]:
    changed = sorted(pos for pos in base.adv if not _close(base.adv[pos], mon.adv[pos]))
    if changed:
        reason = "advantage changed when the weight-0 monitor was added"
        return [
            Finding("FAIL", "monitor.advantage", _pos(p), base.adv[p], mon.adv[p], reason)
            for p in changed
        ]
    if all(value is None for value in base.primary.values()):
        reason = "all primary scores missing, advantage comparison not informative"
        return [Finding("UNKNOWN", "monitor.advantage", reason=reason)]
    reason = "observed advantages identical across matched arms"
    return [Finding("PASS", "monitor.advantage", reason=reason)]


def _monitoring(
    base: _Arm, mon: _Arm | None, baseline: Capture, monitored: Capture
) -> list[Finding]:
    reason = _pairing(base, mon, baseline, monitored)
    if reason or mon is None:
        checks = ("monitor.eligibility", "monitor.advantage")
        return [Finding("UNKNOWN", check, reason=reason) for check in checks]
    return [*_eligibility(mon), *_signal(base, mon)]


def _preference(groups: Groups, arm: _Arm, prefer: tuple[str, int, int]) -> Finding:
    prompt, i, j = prefer
    size = len(groups.get(prompt, []))
    if type(i) is not int or type(j) is not int or i == j or not (0 <= i < size and 0 <= j < size):
        reason = "preference does not reference two distinct declared answers"
        return Finding("ERROR", "preference", reason=reason)
    g = list(groups).index(prompt)
    position = _pos((g, i))
    high, low = arm.primary[(g, i)], arm.primary[(g, j)]
    if high is None or low is None:
        reason = f"primary score missing for answer={i} or answer={j}"
        return Finding("UNKNOWN", "preference", position, low, high, reason)
    if high == low:
        status, reason = "FAIL", f"scores exactly equal to answer={j}, strict preference violated"
    elif abs(high - low) <= max(TOL, 2**-23 * max(abs(high), abs(low))):
        status, reason = "UNKNOWN", f"difference to answer={j} within tolerance, not separable"
    elif high > low:
        status, reason = "PASS", f"scores strictly above answer={j}"
    else:
        status, reason = "FAIL", f"scores below answer={j}, declared preference reversed"
    return Finding(status, "preference", position, low, high, reason)


def assess(
    groups: Groups,
    baseline: Capture,
    *,
    scale_rewards: str,
    monitored: Capture | None = None,
    prefer: tuple[str, int, int] | None = None,
    source: str = "TRL 1.20.0",
    weights: str = "primary weight 1",
) -> Report:
    boundary = f"{source} compute_loss entry"
    if scale_rewards not in ("none", "group", "batch"):
        reason = "only none, group and batch scaling supported"
        return Report((Finding("UNKNOWN", "advantage", reason=reason),), boundary)
    boundary += (
        f", fixed CPU rollout, loss_type=grpo, sum_then_normalize, beta=0, scale_rewards={scale_rewards}"
        f", groups={len(groups)}, size={len(next(iter(groups.values()), []))}, {weights}, abs tol {TOL}"
        f", monitor (weight 0) {'tested' if monitored else 'untested'}, preference {'tested' if prefer is not None else 'untested'}"
    )
    index = _index(groups)
    if index is None:
        reason = "empty groups or repeated answer within a group, rows cannot be told apart"
        return Report((Finding("UNKNOWN", "identity", reason=reason),), boundary)
    base, findings = _load(baseline, index, "baseline", "advantage")
    if base is None:
        return Report(tuple(findings), boundary)
    sizes = [len(rows) for rows in groups.values()]
    numeric = _numeric(base, sizes, scale_rewards)
    findings += numeric
    note = ""
    if None in base.primary.values() and any(f.status == "FAIL" for f in numeric):
        # Older trainer releases score an abstention as zero instead of leaving the row out.
        counted = replace(base, primary={pos: r or 0.0 for pos, r in base.primary.items()})
        if all(f.status != "FAIL" for f in _numeric(counted, sizes, scale_rewards)):
            note = (
                "consistent when a row without any score counts as zero in its group, "
                "seen in TRL 0.29.1 to 1.5.1"
            )
    if monitored is not None:
        mon, extra = _load(monitored, index, "monitored", "monitor.advantage")
        findings += extra
        if mon is not None:
            for f in _numeric(mon, sizes, scale_rewards):
                findings.append(
                    Finding(
                        f.status,
                        "monitored.advantage",
                        f.position,
                        f.expected,
                        f.observed,
                        f.reason,
                    )
                )
        findings += _monitoring(base, mon, baseline, monitored)
    if prefer is not None:
        findings.append(_preference(groups, base, prefer))
    return Report(tuple(findings), boundary, note)


# Group baselines stored by any trainer, without a trainer in the loop.
MATERIAL = 0.05  # a standardized advantage this large in a group of identical rewards is a defect
_SCALES = ("group", "none", "batch", "pooled", "leave_one_out")
_CHOICES = "scale is none, group, batch, pooled or leave_one_out, baseline mean or leave_one_out"
_EPS = (1e-4, 1e-5, 1e-6, 1e-8, 1e-9, 0.0)  # the constants trainers add to the divisor


def _spread(values: list[float], ddof: int) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    if len(values) - ddof < 1:
        return mean, 0.0
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (len(values) - ddof))


def _peer_divisors(values: list[float], mean: float, ddof: int, eps: float) -> list[float]:
    """Remove each score from the sum of squared deviations. Zero means no scaling."""
    n = len(values)
    if n <= 2 or min(values) == max(values):
        return [0.0] * n
    total = math.fsum((x - mean) ** 2 for x in values)
    divisors = []
    for j, x in enumerate(values):
        rest = total - (x - mean) ** 2 * n / (n - 1)
        if rest <= 1e-8 * total:  # one outlier accounts for almost all the variance
            peers = values[:j] + values[j + 1 :]
            std = 0.0 if min(peers) == max(peers) else _spread(peers, ddof)[1]
        else:
            std = math.sqrt(rest / (n - 1 - ddof))
        divisors.append(std + eps if std else 0.0)
    return divisors


def _relation(
    scored: dict[Any, list[tuple[int, float]]],
    observed: dict[int, float],
    rule: tuple[str, float, str, str, int],
) -> tuple[list[Finding], int]:
    """Judge every scored sample under one convention. Also count the groups that inform."""
    scale, eps, baseline, singleton, ddof = rule
    wide = 0.0
    if scale == "batch":
        wide = _spread([r for rows in scored.values() for _, r in rows], ddof)[1]
    elif scale == "pooled":  # distances to each group's own mean, taken over the whole batch
        inner: list[float] = []
        for rows in scored.values():
            center = math.fsum(x for _, x in rows) / len(rows)
            inner.extend(x - center for _, x in rows)
        wide = math.sqrt(math.fsum(x * x for x in inner) / max(len(inner) - ddof, 1))
    findings: list[Finding] = []
    informative = 0
    for group, rows in scored.items():
        values = [r for _, r in rows]
        mean, deviation = _spread(values, ddof)
        divisor = 1.0 if scale == "none" else (deviation if scale == "group" else wide) + eps
        divisor = divisor or 1.0  # zero only when every numerator below is zero as well
        if len(rows) == 1 and singleton == "raw":  # mean 0 and standard deviation 1
            mean, divisor = 0.0, (1.0 + eps if scale == "group" else divisor)
        divisors = (
            _peer_divisors(values, mean, ddof, eps)
            if scale == "leave_one_out"
            else [divisor] * len(rows)
        )
        # Subtracting the mean of the other n-1 scores multiplies the centered score by n/(n-1).
        n = len(rows)
        factor = n / (n - 1) if baseline == "leave_one_out" and n > 1 else 1.0
        largest = max(map(abs, values))
        uniform = n > 1 and max(values) == min(values)
        # All scores enter the baseline. Only observed contrasts can establish a match.
        visible = [(i, r, d) for (i, r), d in zip(rows, divisors, strict=True) if i in observed]
        if not visible:
            continue
        expected = {i: 0.0 if uniform else (r - mean) * factor / (d or 1) for i, r, d in visible}
        width = max(expected.values()) - min(expected.values())
        rounding = 4 * 2**-23 * largest
        reliable = width > 2 * TOL
        for i, _, d in visible:
            risk = rounding / (d or 1)
            if scale == "leave_one_out" and d:
                # NeMo estimates variance as E[x²] - E[x]². Propagate the rounding
                # of both moments through the divisor before judging this row.
                risk *= 1 + abs(expected[i]) * largest / d
            reliable &= risk <= 1e-3 * width
            gap = abs(observed[i] - expected[i])
            position = f"group={group} sample={i}"
            if uniform:
                allowed = min(MATERIAL, risk) if scale != "none" else risk
                if gap > max(TOL, allowed):
                    reason = "identical rewards must give zero advantage, rounding is amplified"
                    findings.append(
                        Finding("FAIL", "group_baseline", position, 0.0, observed[i], reason)
                    )
            elif gap > max(TOL, risk if risk <= 1e-3 * width else 0.0):
                status = "UNKNOWN" if gap <= risk else "FAIL"
                reason = "check grouping, scaling and eps"
                if status == "UNKNOWN":
                    reason = "float32 cancellation risk"
                findings.append(
                    Finding(status, "group_baseline", position, expected[i], observed[i], reason)
                )
        informative += reliable
    return findings, informative


def _hint(
    scored: dict[Any, list[tuple[int, float]]],
    observed: dict[int, float],
    rule: tuple[str, float, str, str, int],
) -> str:
    """Name a usual convention that the stored advantages do satisfy, if there is one."""
    for scale in _SCALES:
        for baseline in ("mean", "leave_one_out"):
            if scale == "leave_one_out" and baseline != scale:
                continue
            for ddof in (1, 0):
                fits = []
                for eps in _EPS:
                    other = (scale, eps, baseline, rule[3], ddof)
                    if other != rule:
                        problems, informative = _relation(scored, observed, other)
                        if informative and not problems:
                            fits.append(eps)
                if fits and scale == "none":
                    return f"consistent with scale=none, baseline={baseline}"
                if fits:  # rewards this far apart cannot tell nearby constants from each other
                    span = f"{min(fits):g} to {max(fits):g}" if len(fits) > 1 else f"{fits[0]:g}"
                    return f"consistent with scale={scale}, eps={span}, baseline={baseline}, ddof={ddof}"
    return ""


def check_arrays(
    *,
    rewards: Any,
    advantages: Any,
    groups: Any,
    scale: str,
    eps: Any,
    baseline: str = "mean",
    singleton: str = "zero",
    ddof: int = 1,
    mask: Any = None,
    source: str = "arrays",
) -> Report:
    """Check group-baseline advantages stored by any trainer: A = (r - baseline) / divisor.

    rewards holds one score per sample, None where a sample was not scored. advantages holds
    one value per sample, or [sample][token] values with a mask that marks the response
    tokens, the others are ignored. groups is a group id per sample or the size of consecutive
    groups. scale picks the divisor: 1 (none), the group's standard deviation + eps (group),
    the batch's + eps (batch), or the deviation from each group's own mean over the whole batch
    + eps (pooled, AReaL). With baseline and scale both leave_one_out, divide by the other
    scores' standard deviation + eps only when they differ (NeMo RL).
    eps is the constant the trainer adds: 1e-4 in TRL, 1e-6 in verl,
    1e-9 in OpenRLHF. A group of one has zero advantage, or the raw score with singleton="raw"
    (verl).
    """
    from .gae import _cell_problem, _cells, _coarse, _finite, _is_num, _plain, _shape

    def unknown(reason: str) -> Report:
        return Report((Finding("UNKNOWN", "group_input", reason=reason),), "group baseline")

    named = (
        (scale, _SCALES),
        (baseline, ("mean", "leave_one_out")),
        (singleton, ("zero", "raw")),
    )
    if any(not isinstance(x, str) or x not in options for x, options in named):
        return unknown(_CHOICES + ", singleton zero or raw")
    if scale == "leave_one_out" and baseline != scale:
        return unknown("scale=leave_one_out needs baseline=leave_one_out")
    if type(ddof) is not int or ddof not in (0, 1):
        return unknown("ddof must be 0 or 1")
    eps = _plain(eps)
    if not _is_num(eps) or not _finite(eps) or eps < 0:
        return unknown("eps must be a finite number, zero or more")
    if coarse := _coarse("advantages", advantages):
        return unknown(coarse)
    raw, adv = _plain(rewards), _plain(advantages)
    shape = _shape(raw)
    if shape is None or not shape or shape[0] < 1 or len(shape) > 2 or shape[1:] not in ((), (1,)):
        return unknown("rewards must hold one score per sample")
    count = shape[0]
    scores = _cells(raw)
    groups = _plain(groups)
    if isinstance(groups, int) and not isinstance(groups, bool):
        if groups < 1 or count % groups:
            return unknown("group size does not divide the number of samples")
        ids: list[Any] = [i // groups for i in range(count)]
    else:
        ids = _cells(groups)
    wide = _shape(adv)
    tokens = wide is not None and len(wide) == 2 and (wide[1] != 1 or mask is not None)
    if wide is None or wide[:1] != (count,) or len(wide) > 2 or len(ids) != count:
        return unknown(f"advantages and groups must match the {count} samples")
    try:
        for key in ids:
            if key is None or (isinstance(key, float) and not math.isfinite(key)):
                return unknown("a group ID is missing or nonfinite")
            hash(key)
    except TypeError:
        return unknown("group IDs must be hashable")
    if mask is not None and not tokens:
        return unknown("a mask needs [sample][token] advantages")
    marks: Any = _plain(mask) if tokens else None
    if tokens and (marks is None or _shape(marks) != wide):
        return unknown("token advantages need a mask of the same shape")

    findings: list[Finding] = []
    observed: dict[int, float] = {}
    cells = [] if tokens else _cells(adv)
    for i in range(count):
        if tokens:
            if any(_cell_problem(m, flag=True)[0] for m in marks[i]):
                return unknown("a response mask must contain only booleans or exact 0/1")
            inside = [a for a, m in zip(adv[i], marks[i], strict=True) if m]
        else:
            inside = [cells[i]]
        for name, values in (
            ("rewards", [] if scores[i] is None else [scores[i]]),
            ("advantages", inside),
        ):
            for x in values:
                status, _ = _cell_problem(x, flag=False)
                if status:
                    reason = f"{name} must hold finite numbers"
                    if status == "UNKNOWN":
                        return unknown(reason)
                    return Report(
                        (Finding("FAIL", "finite", f"sample={i}", reason=reason),), "group baseline"
                    )
        if inside:
            observed[i] = float(inside[0])
        if any(abs(a - inside[0]) > max(TOL, 2**-22 * abs(inside[0])) for a in inside):
            reason = "response tokens of one sample must share its advantage"
            position = f"group={ids[i]} sample={i}"
            findings.append(Finding("FAIL", "token_broadcast", position, reason=reason))
    scored: dict[Any, list[tuple[int, float]]] = {}
    for i, score in enumerate(scores):
        if score is not None:
            scored.setdefault(ids[i], []).append((i, float(score)))
        elif i in observed and abs(observed[i]) > TOL:
            reason = "sample without a score must have zero advantage"
            position = f"group={ids[i]} sample={i}"
            findings.append(Finding("FAIL", "group_baseline", position, 0.0, observed[i], reason))
    if not scored and not findings:
        return unknown("no sample has a score")
    rule = (scale, float(eps), baseline, singleton, ddof)
    judged, informative = _relation(scored, observed, rule) if scored else ([], 0)
    findings += judged

    failed = any(f.status == "FAIL" and f.check == "group_baseline" for f in judged)
    note = _hint(scored, observed, rule) if failed else ""
    if not findings:
        if informative:
            reason = f"{len(observed)} advantages match, {informative} groups tell samples apart"
            findings.append(Finding("PASS", "group_baseline", reason=reason))
        else:
            reason = "no group tells its samples apart, the relation is untested"
            findings.append(Finding("UNKNOWN", "group_baseline", reason=reason))
    boundary = (
        f"{source}, group baseline, samples={count}, groups={len(set(ids))}, scale={scale}"
        f", eps={eps:g}, baseline={baseline}, singleton={singleton}, ddof={ddof}, abs tol {TOL}"
    )
    return Report(tuple(findings), boundary, note)
