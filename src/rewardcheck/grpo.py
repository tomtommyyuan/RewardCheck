"""Independent numerical judge for GRPO advantages at the compute_loss entry (pure stdlib)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass
class _Arm:
    primary: dict[Pos, float | None]
    monitor: dict[Pos, float | None] | None
    adv: dict[Pos, float]


def _pos(pos: Pos) -> str:
    return f"group={pos[0]} answer={pos[1]}"


def _close(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= TOL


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
    return _Arm(primary, monitor, values), [ok]


def _eligible(arm: _Arm, pos: Pos) -> bool:
    return arm.primary[pos] is not None or (
        arm.monitor is not None and arm.monitor[pos] is not None
    )


def _numeric(arm: _Arm, sizes: list[int], scale: str) -> list[Finding]:
    findings: list[Finding] = []
    for g, size in enumerate(sizes):
        rows = [(g, a) for a in range(size)]
        rewards = {pos: arm.primary[pos] or 0.0 for pos in rows if _eligible(arm, pos)}
        count = len(rewards)
        mean = math.fsum(rewards.values()) / count if count else 0.0
        spread = 0.0
        if count >= 2:
            spread = math.sqrt(math.fsum((r - mean) ** 2 for r in rewards.values()) / (count - 1))
        divisor = spread + EPS if scale == "group" else 1.0
        expected = {pos: (rewards[pos] - mean) / divisor if pos in rewards else 0.0 for pos in rows}
        testable = rows if count >= 2 else [pos for pos in rows if pos not in rewards]
        # Subtraction of a large common offset can destroy the float32 signal.
        largest = max(map(abs, rewards.values()), default=0.0)
        risk = 4 * 2**-23 * largest / divisor
        bad = [pos for pos in testable if not _close(arm.adv[pos], expected[pos])]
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
) -> Report:
    boundary = "TRL 1.20.0 compute_loss entry"
    if scale_rewards not in ("none", "group"):
        reason = "only none and group scaling supported"
        return Report((Finding("UNKNOWN", "advantage", reason=reason),), boundary)
    boundary += (
        f", fixed CPU rollout, loss_type=grpo, sum_then_normalize, beta=0, scale_rewards={scale_rewards}"
        f", groups={len(groups)}, size={len(next(iter(groups.values()), []))}, primary weight 1, abs tol {TOL}"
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
    findings += _numeric(base, sizes, scale_rewards)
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
    return Report(tuple(findings), boundary)
