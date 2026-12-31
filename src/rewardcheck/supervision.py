"""Check which tokens a loss learns and which input position predicts each of them.

Give every token of a small batch a stable integer ID before truncation, packing and the
causal shift. List the IDs in spans, one per run of tokens from one source. Then send an
array of the same IDs through every transform the tokens go through, and read it where the
model receives its input, where a mask is built and where the loss is reduced.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar, NamedTuple

from . import rollout
from ._arrays import _cell_problem, _cells, _plain, _shared
from .report import Finding, _CoverageReport

_MEMBER, _ALIGN, _ALLOWED, _VISIBLE = "membership", "label_alignment", "allowed", "visible"
_NOTE = "Only recorded IDs and masks are compared, not the positions that received a gradient."
_NEED = "need source_ids and loss_mask in one layout with predicted_from or target_ids"


@dataclass(frozen=True)
class Span:
    """A run of tokens from one source, in the order their sample holds them.

    ids holds one stable integer ID per token. turn numbers the message, and several spans
    may share it. source names where the tokens came from, such as prompt, tool or generated.
    tokens optionally holds the vocabulary ID of each token.
    """

    sample: Any
    turn: Any
    source: Any
    ids: Any
    tokens: Any = None


class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        _MEMBER: "Record the label IDs and the mask where this loss is reduced, after its last filter.",
        _ALIGN: "Slice the ID array exactly where the loss slices its logits and its labels.",
        _ALLOWED: "Read the IDs under the upstream mask after truncation and packing.",
        _VISIBLE: "Read the IDs under the attention mask of the batch the model receives.",
    }


class _Token(NamedTuple):
    sample: int
    turn: int
    offset: int
    place: int  # position in its sample
    source: str
    value: Any

    def at(self, last: _Token | None = None) -> str:
        more = "" if last is None or last.offset == self.offset else f"..{last.offset}"
        return f"sample={self.sample} turn={self.turn} offset={self.offset}{more}"

    def after(self, other: _Token) -> bool:
        return (other.sample, other.turn, other.place + 1) == (self.sample, self.turn, self.place)


_Item = tuple[_Token, int, int, str]  # token, expected uses, observed uses, reason


def _flat(x: Any) -> list[Any] | None:
    x = _plain(x)
    if isinstance(x, range):
        return list(x)
    return _cells(x) if isinstance(x, (list, tuple)) else None


def _record(spans: Any) -> tuple[dict[int, _Token], str]:
    """Every recorded token by its ID, or the reason the record cannot be used."""
    table: dict[int, _Token] = {}
    listed = isinstance(spans, (list, tuple)) and all(isinstance(s, Span) for s in spans)
    if not listed or not spans:
        return {}, "source_spans must be a nonempty list of Span records"
    length: Counter[int] = Counter()
    offset: Counter[tuple[int, int]] = Counter()
    for number, span in enumerate(spans):
        sample, turn, source = _plain(span.sample), _plain(span.turn), span.source
        ids = _flat(span.ids)
        values = None if span.tokens is None else _flat(span.tokens)
        if not (rollout._integer(sample) and rollout._integer(turn)):
            return {}, f"span {number} needs an integer sample and turn"
        if not isinstance(source, str) or not source:
            return {}, f"span {number} needs a source name"
        if ids is None or not all(map(rollout._integer, ids)):
            return {}, f"span {number} needs one integer ID per token"
        if span.tokens is not None and (
            values is None or len(values) != len(ids) or not all(map(rollout._integer, values))
        ):
            return {}, f"span {number} needs one integer token per ID"
        for i, key in enumerate(ids):
            if key in table:
                return {}, f"id={key} appears twice in source_spans"
            value = values[i] if values else None
            table[key] = _Token(sample, turn, offset[sample, turn], length[sample], source, value)
            offset[sample, turn] += 1
            length[sample] += 1
    return table, ""


def _pairs(*arrays: Any) -> list[tuple[Any, ...]] | None:
    """Cells of equally nested arrays, side by side. None when their layouts differ."""
    if not isinstance(arrays[0], (list, tuple)):
        return None if any(isinstance(a, (list, tuple)) for a in arrays) else [arrays]
    size = len(arrays[0])
    if any(not isinstance(a, (list, tuple)) or len(a) != size for a in arrays):
        return None
    cells: list[tuple[Any, ...]] = []
    for group in zip(*arrays, strict=True):
        inner = _pairs(*group)
        if inner is None:
            return None
        cells += inner
    return cells


def _runs(check: str, items: list[_Item], counted: bool = True) -> list[Finding]:
    """One finding per run of neighbouring tokens in a turn that share a reason."""
    runs: list[list[Any]] = []  # first token, last token, expected, observed, reason
    for token, expected, observed, reason in sorted(items, key=lambda x: (x[0].sample, x[0].place)):
        if runs and token.after(runs[-1][1]) and runs[-1][4] == reason:
            runs[-1][1:4] = token, runs[-1][2] + expected, runs[-1][3] + observed
        else:
            runs.append([token, token, expected, observed, reason])
    return [
        Finding("FAIL", check, first.at(end), expected, observed, reason)
        if counted
        else Finding("FAIL", check, first.at(end), reason=reason)
        for first, end, expected, observed, reason in runs
    ]


def _compare(
    check: str,
    table: dict[int, _Token],
    intended: list[int],
    used: list[Any],
    unit: str,
    missing: Callable[[int], str] | str,
    extra: Callable[[_Token], str] = lambda token: f"source={token.source}",
) -> tuple[list[Finding], list[_Item], int]:
    """Compare two multisets of token IDs with check_loss and locate each difference."""
    base = rollout.check_loss("tokens", expected_ids=intended, consumed_ids=used)
    findings: list[Finding] = []
    items: list[_Item] = []
    outside = 0
    for f in base.findings:
        key = int(f.position[3:]) if f.position.startswith("id=") else None
        reason = f.reason.replace("action", "token")
        wanted, seen = int(f.expected or 0), int(f.observed or 0)
        if f.status == "PASS":
            findings.append(Finding("PASS", check, reason=f"{len(used)} {unit} match"))
        elif key is None:
            findings.append(replace(f, check=check, reason=reason))
        elif key not in table:
            outside += seen
            findings.append(replace(f, check=check, reason=f"{reason}, not in the source record"))
        else:
            absent = missing if isinstance(missing, str) else missing(key)
            why = absent if wanted > seen else extra(table[key])
            items.append((table[key], wanted, seen, f"{reason}, {why}"))
    return findings, items, outside


def _aligned(
    table: dict[int, _Token], rows: list[tuple[Any, Any, Any]], placed: bool, valued: bool
) -> list[Finding]:
    """A consumed label is the recorded token and follows the input its logits were read at."""
    items: list[_Item] = []
    seen = judged = unread = blind = 0
    for label, origin, value in rows:
        token = table.get(label)
        if token is None:
            continue  # membership already reports a label outside the record
        seen += 1
        if valued and (token.value is None or not rollout._integer(value)):
            blind += 1
        elif valued and value != token.value:
            items.append((token, 0, 0, "label token differs from the recorded token"))
        if not placed:
            continue
        if not rollout._integer(origin):
            unread += 1
            continue
        judged += 1
        source = table.get(origin)
        gap = token.place - source.place if source else 0
        if source is None:
            why = f"predicted from id={origin}, outside the source record"
        elif source.sample != token.sample:
            why = f"predicted from {source.at()}, another sample"
        elif gap == 1:
            continue
        elif gap > 1:
            why = f"predicted from {gap} tokens back, expected 1"
        else:
            why = f"predicted from a token {-gap} ahead" if gap else "predicted from itself"
            why += ", the label is not shifted"
        items.append((token, 0, 0, why))
    found = _runs(_ALIGN, items, counted=False)
    for count, reason in (
        (unread, "have no readable predicted_from"),
        (blind, "lack a recorded or a target token"),
    ):
        if count:
            found.append(Finding("UNKNOWN", _ALIGN, reason=f"{count} consumed labels {reason}"))
    if not seen:
        found.append(Finding("UNKNOWN", _ALIGN, reason="no consumed label to check"))
    elif not found:
        passed = [f"{seen} label tokens match the recorded tokens"] * valued
        passed += [f"{judged} labels are predicted from the token before them"] * placed
        found += [Finding("PASS", _ALIGN, reason=reason) for reason in passed]
    return found


def check_tokens(
    *,
    source_spans: Any,
    train_on: Any,
    source_ids: Any = None,
    predicted_from: Any = None,
    loss_mask: Any = None,
    target_ids: Any = None,
    allowed_ids: Any = None,
    visible_ids: Any = None,
    pad_id: Any = None,
    name: str = "loss",
) -> Result:
    """Compare the labels one loss consumes with the sources it is declared to train on.

    source_spans is a record of every token the batch is meant to hold, taken from the
    sampler's events or the raw data and not from the batch. Leave out a token that a
    declared length limit removes. train_on names the source, or the sources, whose tokens
    are labels. A sample's first token has no input to be predicted from, so it is never one.

    Record the next arrays in one layout where the loss is reduced. source_ids is the ID of
    the label at each position, after the real shift, and loss_mask marks the positions left
    after the last filter. label_alignment needs one of two more and checks each one given.
    predicted_from is the ID of the newest input token behind the logits of each position.
    target_ids is the vocabulary ID of each label and is compared with Span.tokens. Give
    padding an ID that no span holds.

    allowed_ids lists the IDs under a mask built before the loss, and visible_ids the IDs
    under the attention mask. Neither shows what the loss consumed. pad_id names the padding
    token, to explain a missing label that shares its vocabulary ID.
    """
    table, problem = _record(source_spans)
    names = [train_on] if isinstance(train_on, str) else train_on
    usable = isinstance(names, (list, tuple, set, frozenset)) and names
    if not usable or not all(isinstance(n, str) and n for n in names):
        problem = problem or "train_on must name one source or several"
    elif table and not {token.source for token in table.values()} & {*names}:
        problem = "no span has a source that train_on names"
    pad = _plain(pad_id)
    if pad is not None and not rollout._integer(pad):
        problem = problem or "pad_id must be an integer"
    wanted = set() if problem else {*names}
    samples = {token.sample for token in table.values()}
    said = "+".join(sorted(names)) if usable and all(isinstance(n, str) for n in names) else "?"
    boundary = f"{name}, train_on={said}, samples={len(samples)}"
    upstream = ((_ALLOWED, allowed_ids), (_VISIBLE, visible_ids))
    checks = [_MEMBER, _ALIGN] + [check for check, raw in upstream if raw is not None]
    if problem:
        unknown = tuple(Finding("UNKNOWN", check, reason=problem) for check in checks)
        return Result(unknown, boundary, _NOTE)

    intended = [key for key, token in table.items() if token.source in wanted and token.place]
    findings: list[Finding] = []
    observed = [x for x in (source_ids, predicted_from, allowed_ids, visible_ids) if x is not None]
    if _shared([span.ids for span in source_spans], observed):
        reason = "record the spans independently of the IDs read from the batch"
        findings += [Finding("UNKNOWN", check, reason=reason) for check in checks]
    # A sample without a label adds nothing to the loss and can turn a per-sample mean into nan.
    plan = Counter(table[key].sample for key in intended)
    for sample in sorted(samples - plan.keys()):
        reason = "no token of this sample is a label"
        findings.append(Finding("FAIL", _MEMBER, f"sample={sample}", reason=reason))

    arrays = {"ids": source_ids, "origin": predicted_from, "mask": loss_mask, "values": target_ids}
    given = {label: _plain(value) for label, value in arrays.items() if value is not None}
    cells = _pairs(*given.values()) if given else []
    count = len(cells or ())
    columns = dict(zip(given, zip(*cells, strict=True), strict=True)) if cells else {}
    blank = (None,) * count
    ids = [x if rollout._integer(x) else None for x in columns.get("ids", blank)]
    marks = columns.get("mask", blank)
    held = None
    if cells is None:
        held = Finding("UNKNOWN", _MEMBER, reason=_NEED.replace("need", "record"))
    elif loss_mask is None:
        reason = "need loss_mask as this loss applied it, an upstream mask does not show that"
        held = Finding("UNKNOWN", _MEMBER, reason=reason)
    for i, cell in enumerate(() if held else marks):
        status, why = _cell_problem(cell, flag=True)
        if status and not held:
            held = Finding(status, _MEMBER, f"index={i}", reason=f"loss_mask {why}")

    note = _NOTE
    if held:
        findings += [held, Finding("UNKNOWN", _ALIGN, reason=_NEED)]
    else:
        used = [key for key, mark in zip(ids, marks, strict=True) if mark]
        masked = {key for key, mark in zip(ids, marks, strict=True) if not mark}

        def missing(key: int) -> str:
            why = "masked out at the loss" if key in masked else "never reached the loss"
            padded = pad is not None and table[key].value == pad
            return f"{why}, its token shares the padding ID" if padded else why

        def extra(token: _Token) -> str:
            if token.source in wanted and not token.place:
                return "the first token of a sample has no input to be predicted from"
            return f"source={token.source}"

        found, items, outside = _compare(_MEMBER, table, intended, used, "labels", missing, extra)
        if source_ids is None:
            reason = "need source_ids to tell which labels are consumed"
            found = [replace(f, reason=reason) if f.status == "UNKNOWN" else f for f in found]
        # A sample that keeps no label at all is one failure, not one per token.
        learned = {table[key].sample for key in {*intended} & {*used}}
        lost = plan.keys() - learned if source_ids is not None else set()
        for sample in sorted(lost):
            causes = {i[3] for i in items if i[0].sample == sample and i[1] > i[2]}
            reason = "no label of this sample is consumed"
            if len(causes) == 1:
                reason = causes.pop().replace("missing uses", reason)
            findings.append(Finding("FAIL", _MEMBER, f"sample={sample}", plan[sample], 0, reason))
        findings += _runs(_MEMBER, [i for i in items if i[0].sample not in lost or i[1] <= i[2]])
        findings += found
        over: Counter[str] = Counter({"outside the record": outside} if outside else {})
        for token, expected, seen, _ in items:
            if seen > expected:
                over[token.source] += seen - expected
        short = sum(i[1] - i[2] for i in items if i[1] > i[2])
        if over or short:
            parts = ", ".join(f"{source} {n}" for source, n in sorted(over.items()))
            note = f"{over.total()} extra and {short} missing labels."
            note += f" Extra by source: {parts}." if parts else ""
        placed, valued = predicted_from is not None, target_ids is not None
        if source_ids is None or not (placed or valued):
            findings.append(Finding("UNKNOWN", _ALIGN, reason=_NEED))
        else:
            origin, values = columns.get("origin", blank), columns.get("values", blank)
            rows = [(ids[i], origin[i], values[i]) for i in range(count) if marks[i]]
            findings += _aligned(table, rows, placed, valued)

    for check, raw, goal, unit, absent in (
        (_ALLOWED, allowed_ids, intended, "marked tokens", "not under the upstream mask"),
        (_VISIBLE, visible_ids, list(table), "input tokens", "not in the model input"),
    ):
        listed = None if raw is None else _flat(raw)
        if listed is None:
            if raw is not None:
                reason = f"{check}_ids must list token IDs"
                findings.append(Finding("UNKNOWN", check, reason=reason))
            continue
        # A mask may mark the first token of a sample. No loss can predict it either way.
        skip = {key for key, token in table.items() if not token.place and check == _ALLOWED}
        marked = [x if rollout._integer(x) else None for x in listed if x not in skip]
        found, items, _ = _compare(check, table, goal, marked, unit, absent)
        findings += _runs(check, items) + found
        if check == _ALLOWED and found and found[0].status == "PASS" and note != _NOTE:
            note += " The upstream mask matches the declaration, so the difference arises after it."
    return Result(tuple(findings), boundary, note)
