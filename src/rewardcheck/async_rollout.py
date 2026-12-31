"""Compare token-version spans and learner commits with independent training records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, TypeGuard

from .report import Finding, _CoverageReport

_ID = str | int


def _id(x: object) -> TypeGuard[_ID]:
    return type(x) is int or (
        isinstance(x, str) and x.strip().lower() not in {"", "none", "unknown", "null", "nan"}
    )


def _step(x: object) -> TypeGuard[int]:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _complete(issues: list[Finding], checks: Iterable[str]) -> tuple[Finding, ...]:
    seen = {f.check for f in issues}
    return (*issues, *(Finding("PASS", check) for check in checks if check not in seen))


@dataclass(frozen=True)
class Span:
    """Absolute half-open output offsets from one generation attempt."""

    request: _ID
    attempt: _ID
    start: int
    end: int
    version: _ID | None
    ready: int | None = None  # first step when these tokens were available


@dataclass(frozen=True)
class Use:
    """One accepted response as consumed at a learner update, excluding padding."""

    request: _ID
    attempt: _ID
    step: int
    length: int


@dataclass(frozen=True)
class Versions(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        "intervals": "Compare generation offsets with the full response length at the learner.",
        "age": "Join each revision to the update that published it, including resumed prefixes.",
        "availability": "Record first availability and consumption on the learner's step clock.",
    }


def _clocks(
    span: Span, use: Use, versions: Mapping[_ID, int], max_age: int, ready: bool, pos: str
) -> Iterable[Finding]:
    pos += f" token={span.start} version={span.version}"
    published = versions.get(span.version) if _id(span.version) else None
    if not _step(published) or not _step(use.step):
        yield Finding("UNKNOWN", "age", pos, reason="missing publication or learner step")
    else:
        age = use.step - published
        if age < 0:
            yield Finding("FAIL", "age", pos, 0, age, "future version")
        elif age > max_age:
            yield Finding("FAIL", "age", pos, max_age, age, "stale version")
    if not ready:
        return
    if not _step(span.ready):
        yield Finding("UNKNOWN", "availability", pos, reason="missing ready step")
    elif _step(use.step) and span.ready > use.step:
        yield Finding("FAIL", "availability", pos, use.step, span.ready, "used before ready")
    elif _step(published) and span.ready < published:
        yield Finding("FAIL", "availability", pos, published, span.ready, "ready before version")
    elif not _step(published) or not _step(use.step):
        yield Finding("UNKNOWN", "availability", pos, reason="missing publication or learner step")


def _intervals(parts: list[Span], length: int, pos: str, possible: list[Span]) -> Iterable[Finding]:
    known = []
    for part in parts:
        start, end = part.start, part.end
        if type(start) is int and type(end) is int:
            known.append(part)
            continue
        possible.append(part)
        yield Finding("UNKNOWN", "intervals", pos, reason="need integer offsets")
        # A lone endpoint can already prove that this span is outside the response.
        token = start if type(start) is int else end - 1 if type(end) is int else None
        if token is not None and (token < 0 or (_step(length) and length and token >= length)):
            yield Finding("FAIL", "intervals", f"{pos} token={token}", reason="outside response")

    incomplete = any(type(p.start) is not int or type(p.end) is not int for p in possible)
    candidates = [] if incomplete else sorted(possible, key=lambda s: s.start)

    def gap(end: int) -> bool:
        # Follow possible continuations without treating any of them as confirmed.
        reachable = {cursor}
        for part in candidates:
            if part.start in reachable and part.start < part.end:
                reachable.add(part.end)
        return not incomplete and end not in reachable

    cursor = 0
    for part in sorted(known, key=lambda s: (s.start, s.end)):
        if part.start < 0 or part.end <= part.start:
            yield Finding("FAIL", "intervals", f"{pos} token={part.start}", reason="invalid span")
            continue
        if part.start < cursor or gap(part.start):
            reason = "gap" if part.start > cursor else "overlap"
            where = f"{pos} token={min(cursor, part.start)}"
            yield Finding("FAIL", "intervals", where, cursor, part.start, reason)
        cursor = max(cursor, part.end)
    if not _step(length) or not length:
        yield Finding("UNKNOWN", "intervals", pos, reason="need a positive response length")
    elif cursor > length or gap(length):
        where = f"{pos} token={min(cursor, length)}"
        yield Finding("FAIL", "intervals", where, length, cursor, "wrong response length")


def check_versions(
    spans: Iterable[Span] | None,
    version_steps: Mapping[_ID, int] | None,
    uses: Iterable[Use] | None,
    *,
    max_age: int,
) -> Versions:
    """Check consumed attempts against learner lengths and inclusive ages since publication."""
    if not _step(max_age):
        raise ValueError("max_age must be a nonnegative integer")
    grouped: dict[tuple[_ID | None, _ID | None], list[Span]] = defaultdict(list)
    issues: list[Finding] = []
    for span in spans or ():
        if not isinstance(span, Span):
            issues.append(Finding("UNKNOWN", "intervals", reason="invalid span record"))
            continue
        request = span.request if _id(span.request) else None
        attempt = span.attempt if _id(span.attempt) else None
        if request is None or attempt is None:
            issues.append(Finding("UNKNOWN", "intervals", reason="unidentified generation attempt"))
        grouped[request, attempt].append(span)
    rows = list(uses or ())
    ready = any(
        p.ready is not None
        for u in rows
        if isinstance(u, Use) and _id(u.request) and _id(u.attempt)
        for p in grouped.get((u.request, u.attempt), [])
    )
    checks = ("intervals", "age", "availability") if ready else ("intervals", "age")
    if not rows:
        issues.extend(Finding("UNKNOWN", c, reason="no learner uses") for c in checks)
    versions = {v: step for v, step in (version_steps or {}).items() if _id(v)}
    for use in rows:
        if not isinstance(use, Use):
            issues.extend(Finding("UNKNOWN", c, reason="need learner use records") for c in checks)
            continue
        pos = f"request={use.request} attempt={use.attempt} step={use.step}"
        valid = _id(use.request) and _id(use.attempt)
        parts = grouped.get((use.request, use.attempt)) if valid else None
        if not parts:
            issues.extend(Finding("UNKNOWN", c, pos, reason="no matching spans") for c in checks)
            continue
        keys = ((use.request, None), (None, use.attempt), (None, None))
        possible = [p for k in keys for p in grouped.get(k, [])]
        gaps = list(_intervals(parts, use.length, pos, possible))
        issues.extend(gaps)
        if gaps or possible:
            for check in checks[1:]:
                issues.append(Finding("UNKNOWN", check, pos, reason="incomplete token coverage"))
        for part in parts:
            issues.extend(_clocks(part, use, versions, max_age, ready, pos))
    return Versions(
        _complete(issues, checks),
        "generation spans at learner updates",
        "Version labels cannot establish weight or KV cache contents.",
    )


@dataclass(frozen=True)
class Work:
    """A planned request at the checkpoint, with the attempt then held and prior commits."""

    request: _ID
    state: str  # committed, retained, regenerate or discardable
    attempt: _ID
    updates: tuple[int, ...] = ()


@dataclass(frozen=True)
class Event:
    """A post-restore attempt or a successful learner commit to one update."""

    request: _ID
    attempt: _ID
    update: int | None = None
    kind: str = "commit"


@dataclass(frozen=True)
class Resume(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        "membership": "Compare the original work manifest with a complete post-restore commit log.",
        "attempts": "Trace the accepted attempt back to the retained or regenerated request.",
        "commits": "Record each successful commit with its request ID and learner update.",
        "boundary": "Compare checkpoint and learner update numbers on the same clock.",
    }


def _ledger(
    request: _ID,
    work: Work | None,
    events: list[Event],
    retries: dict[_ID | None, set[_ID | None]],
    reuse: int,
    checkpoint: int | None,
) -> Iterable[Finding]:
    pos = f"request={request}"
    prior = work.updates if work else ()
    accepted = None
    seen: set[int] = set()
    for i, update in enumerate((*prior, *(e.update for e in events))):
        before = i < len(prior)
        where = f"{pos} update={update}"
        if not _step(update):
            yield Finding("UNKNOWN", "commits", where, reason="missing update ID")
            if checkpoint is not None:
                yield Finding("UNKNOWN", "boundary", where, reason="missing update ID")
        else:
            if update in seen:
                yield Finding("FAIL", "commits", where, reason="duplicate commit")
            seen.add(update)
            if checkpoint is not None and (update <= checkpoint) != before:
                side = "checkpoint" if before else "restored"
                yield Finding("FAIL", "boundary", where, checkpoint, update, f"misplaced {side}")
        if i == reuse:
            yield Finding("FAIL", "commits", where, reuse, i + 1, "reuse limit exceeded")
    attempts = retries.get(request, set())
    # None stands for a missing ID on either axis of the retry log.
    possible = attempts | retries.get(None, set())
    for event in events:
        attempt = event.attempt
        at = f"{pos} attempt={attempt} update={event.update}"
        if not _id(attempt):
            yield Finding("UNKNOWN", "attempts", at, reason="missing attempt ID")
            continue
        if accepted is not None and attempt != accepted:
            yield Finding("FAIL", "attempts", at, reason="multiple attempts committed")
        accepted = attempt
        if work and _id(work.attempt):
            if work.state == "regenerate":
                if attempt == work.attempt:
                    yield Finding("FAIL", "attempts", at, reason="cancelled attempt committed")
                elif attempts and attempt not in possible and None not in possible:
                    yield Finding("FAIL", "attempts", at, reason="unrecorded regeneration")
            elif attempt != work.attempt:
                yield Finding("FAIL", "attempts", at, reason="wrong retained attempt")


def check_resume(
    expected: Iterable[Work] | None,
    events: Iterable[Event] | None,
    *,
    reuse: int = 1,
    checkpoint_step: int | None = None,
) -> Resume:
    """Cap total commits per request across a checkpoint and a complete restore log.

    None means unavailable evidence. An empty event list declares no work committed.
    """
    if not _step(reuse) or not reuse:
        raise ValueError("reuse must be a positive integer")
    if checkpoint_step is not None and not _step(checkpoint_step):
        raise ValueError("checkpoint_step must be a nonnegative integer")
    checks = tuple(c for c in Resume.probes if c != "boundary" or checkpoint_step is not None)
    issues: list[Finding] = []
    plan: dict[_ID, Work] = {}
    ambiguous: set[_ID] = set()
    complete = expected is not None
    for work in expected or ():
        if not isinstance(work, Work) or not _id(work.request):
            complete = False
            continue
        if (
            work.request in plan
            or work.state not in ("committed", "retained", "regenerate", "discardable")
            or not isinstance(work.updates, (list, tuple))
            or (work.state != "retained" and (work.state == "committed") != bool(work.updates))
        ):
            ambiguous.add(work.request)
            continue
        plan[work.request] = work
        if not _id(work.attempt):
            pos = f"request={work.request}"
            issues.append(Finding("UNKNOWN", "attempts", pos, reason="need saved attempt"))
    for name in ambiguous:
        plan.pop(name, None)
        issues.append(Finding("UNKNOWN", "membership", f"request={name}", reason="ambiguous plan"))
    if not complete or ambiguous:
        issues.extend(Finding("UNKNOWN", c, reason="incomplete manifest") for c in checks)
    commits: dict[_ID, list[Event]] = defaultdict(list)
    retries: dict[_ID | None, set[_ID | None]] = defaultdict(set)
    logged = events is not None
    for event in events or ():
        if not isinstance(event, Event) or event.kind not in ("attempt", "commit"):
            logged = False
            continue
        key = event.request if _id(event.request) else None
        if event.kind == "commit":
            if key is not None:
                commits[key].append(event)
            else:
                logged = False
                step = event.update
                if checkpoint_step is not None and _step(step) and step <= checkpoint_step:
                    pos = f"update={step}"
                    issues.append(Finding("FAIL", "boundary", pos, reason="misplaced commit"))
            continue
        attempt = event.attempt if _id(event.attempt) else None
        pos = f"request={key} attempt={attempt}"
        saved = plan.get(key) if key is not None else None
        cancelled = saved and saved.state == "regenerate" and attempt == saved.attempt
        if key is None or attempt is None or event.update is not None:
            issues.append(Finding("UNKNOWN", "attempts", pos, reason="incomplete retry record"))
        elif attempt in retries[key] or cancelled:
            issues.append(Finding("UNKNOWN", "attempts", pos, reason="repeated retry ID"))
        retries[key].add(attempt)
    if not logged or (not plan and not commits):
        issues.extend(Finding("UNKNOWN", c, reason="missing evidence of work") for c in checks)
    for request in dict.fromkeys((*plan, *commits)):
        item = plan.get(request)
        rows = commits.get(request, [])
        pos = f"request={request}"
        if not item and complete and request not in ambiguous:
            issues.append(Finding("FAIL", "membership", pos, 0, len(rows), "unplanned work"))
        if item and item.state in ("retained", "regenerate") and not rows and logged:
            issues.append(Finding("FAIL", "membership", pos, 1, 0, "missing commit"))
        issues.extend(_ledger(request, item, rows, retries, reuse, checkpoint_step))
    if not commits:
        # A plan of optional drops can pass without comparing a single attempt or step.
        checks = ("membership", "commits")
        if checkpoint_step is not None and any(w.updates for w in plan.values()):
            checks += ("boundary",)
    return Resume(_complete(issues, checks), "checkpoint and learner commits")
