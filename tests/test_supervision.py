"""Offline records of one batch: which tokens a loss learns and where each is predicted from."""

import runpy
from pathlib import Path

import pytest

from rewardcheck import supervision
from rewardcheck.supervision import Span

REQUIRED = ("membership", "label_alignment")
PAD = -1
# One (source, token count) per message, in the order the sampler emitted them.
TOOL = [("prompt", 5), ("generated", 4), ("tool", 6), ("generated", 5)]
DIRECT = [("prompt", 3), ("generated", 6)]
BOTH = [TOOL, DIRECT]
LAYOUT = "record source_ids and loss_mask in one layout with predicted_from or target_ids"


class Array:
    """Read a whole column once. A per-step tolist would synchronize the device."""

    def __init__(self, data):
        self.data, self.reads = data, 0

    def tolist(self):
        self.reads += 1
        assert self.reads == 1
        return self.data

    def __bool__(self):
        raise AssertionError("array truth is ambiguous")


def record(rollouts, vocabulary=None):
    """Spans from the sampler's events and, apart from them, each sample's IDs in order."""
    spans, samples, start = [], [], 0
    for sample, messages in enumerate(rollouts):
        samples.append([])
        for turn, (source, count) in enumerate(messages):
            ids = list(range(start, start + count))
            tokens = None if vocabulary is None else [vocabulary[key] for key in ids]
            spans.append(Span(sample, turn, source, ids, tokens))
            samples[-1] += ids
            start += count
    return spans, samples


def origin(spans):
    return {key: span.source for span in spans for key in span.ids}


def causal(rows, spans, train=("generated",), shift=1):
    """A next-token loss over rows of IDs: labels, the inputs behind their logits, the mask."""
    source = origin(spans)
    labels = [row[shift:] for row in rows]
    return {
        "source_ids": labels,
        "predicted_from": [row[: len(row) - shift] for row in rows],
        "loss_mask": [[source.get(key) in train for key in row] for row in labels],
    }


def multi_turn(rollouts, rule="response"):
    """Prompts padded on the left, the rest on the right, as a multi-turn trainer stores it."""
    spans, samples = record(rollouts)
    source = origin(spans)
    heads = [[key for key in ids if source[key] == "prompt"] for ids in samples]
    tails = [[key for key in ids if source[key] != "prompt"] for ids in samples]
    left, width = max(map(len, heads)), max(map(len, tails))
    rows = [
        [PAD] * (left - len(head)) + head + tail + [PAD] * (width - len(tail))
        for head, tail in zip(heads, tails, strict=True)
    ]
    labels = [row[-width:] for row in rows]
    if rule == "attention":  # every real token after the prompt
        mask = [[key != PAD for key in row] for row in labels]
    else:  # only what the model sampled
        mask = [[source.get(key) == "generated" for key in row] for row in labels]
    said = {"source_spans": spans, "train_on": "generated"}
    seen = {"source_ids": labels, "predicted_from": [row[-width - 1 : -1] for row in rows]}
    return said, {**seen, "loss_mask": mask}, rows


def check(rollouts=BOTH, rows=None, train="generated", **options):
    """A next-token loss over each sample alone, unless rows give another layout."""
    spans, samples = record(rollouts)
    seen = causal(samples if rows is None else rows(samples), spans)
    return supervision.check_tokens(source_spans=spans, train_on=train, **{**seen, **options})


def failures(report, check_name=None):
    return [
        (f.check, f.position, f.reason)
        for f in report.findings
        if f.status == "FAIL" and check_name in (None, f.check)
    ]


def reasons(report, status="UNKNOWN"):
    return [(f.check, f.reason) for f in report.findings if f.status == status]


def test_tool_output_in_the_policy_loss_is_located_and_the_response_mask_repairs_it():
    said, seen, _ = multi_turn(BOTH, "attention")
    wrong = supervision.check_tokens(**said, **seen, name="policy")
    assert wrong.status == "FAIL" and wrong.boundary == "policy, train_on=generated, samples=2"
    assert wrong.coverage == {
        "membership": "FAIL",
        "label_alignment": "PASS",
        "allowed": "NOT_CHECKED",
        "visible": "NOT_CHECKED",
    }
    assert [str(f) for f in wrong.findings if f.status == "FAIL"] == [
        (
            "FAIL membership sample=0 turn=2 offset=0..5 expected=0 observed=6 delta=+6 "
            "extra uses, source=tool"
        )
    ]
    assert wrong.note == "6 extra and 0 missing labels. Extra by source: tool 6."
    assert "after its last filter" in wrong.next_probe
    with pytest.raises(AssertionError, match="membership=FAIL"):
        wrong.assert_ok(require=REQUIRED)

    said, seen, _ = multi_turn(BOTH)
    fixed = supervision.check_tokens(**said, **seen, name="policy")
    fixed.assert_ok(require=REQUIRED)
    assert "15 labels match" in str(fixed) and "not the positions" in fixed.note
    assert "15 labels are predicted from the token before them" in str(fixed)


@pytest.mark.parametrize("rule", ["attention", "response"])
@pytest.mark.parametrize(
    "rollouts", [[DIRECT], [DIRECT, DIRECT], [DIRECT, [("prompt", 1), ("generated", 2)]]]
)
def test_without_a_tool_both_mask_rules_train_on_the_same_tokens(rollouts, rule):
    said, seen, _ = multi_turn(rollouts, rule)
    supervision.check_tokens(**said, **seen).assert_ok(require=REQUIRED)


@pytest.mark.parametrize(
    "rows",
    [
        None,  # one ragged row per sample
        lambda samples: samples[::-1],
        lambda samples: [[*ids, *[PAD] * (22 - len(ids))] for ids in samples],
        lambda samples: [[*[PAD] * (22 - len(ids)), *ids] for ids in samples],
        lambda samples: [samples[0] + samples[1]],  # packed into one row
        lambda samples: [samples[1] + samples[0] + [PAD] * 3],
    ],
)
def test_padding_order_and_packing_do_not_change_which_tokens_are_learned(rows):
    report = check(rows=rows)
    report.assert_ok(require=REQUIRED)
    assert "15 labels match" in str(report)


def test_the_arrays_at_the_loss_may_be_flat_nested_or_empty():
    spans, samples = record(BOTH)
    said = {"source_spans": spans, "train_on": "generated"}
    seen = causal(samples, spans)
    flat = {name: [cell for row in rows for cell in row] for name, rows in seen.items()}
    supervision.check_tokens(**said, **flat).assert_ok(require=REQUIRED)
    deep = {name: [[row] for row in rows] for name, rows in seen.items()}
    supervision.check_tokens(**said, **deep).assert_ok(require=REQUIRED)
    empty = supervision.check_tokens(**said, **{name: [] for name in seen})
    assert failures(empty) == [
        (
            "membership",
            f"sample={sample}",
            "no label of this sample is consumed, never reached the loss",
        )
        for sample in range(2)
    ]
    assert reasons(empty) == [("label_alignment", "no consumed label to check")]


def test_array_inputs_are_read_once_and_spans_may_share_a_turn():
    spans = [
        Span(Array(0), 0, "prompt", Array([7, 8])),
        Span(0, 1, "template", range(20, 22)),  # the header of the assistant message
        Span(0, 1, "generated", Array([3, 4, 5]), Array([30, 40, 50])),
    ]
    row = [7, 8, 20, 21, 3, 4, 5]
    seen = {
        "source_ids": Array(row[1:]),
        "predicted_from": Array(row[:-1]),
        "loss_mask": Array([0, 0, 0, 1, 1, 1]),
        "target_ids": Array([0, 0, 0, 30, 40, 50]),
        "allowed_ids": Array([3, 4, 5]),
        "visible_ids": Array(row),
    }
    report = supervision.check_tokens(source_spans=spans, train_on=["generated"], **seen)
    report.assert_ok(require=(*REQUIRED, "allowed", "visible"))
    plain = [Span(0, 0, "prompt", [7, 8]), Span(0, 1, "template", [20, 21])]
    late = supervision.check_tokens(
        source_spans=[*plain, Span(0, 1, "generated", [3, 4, 5])],
        train_on="generated",
        source_ids=row[1:],
        loss_mask=[0, 0, 0, 0, 1, 1],
    )
    # Offsets count through the whole turn, so the first sampled token is offset 2 of turn 1.
    assert failures(late) == [
        ("membership", "sample=0 turn=1 offset=2", "missing uses, masked out at the loss")
    ]


def test_each_source_follows_its_own_rule():
    """Only what the model emits in this rollout is learned. History and tool results are context."""
    messages = [("system", 2), ("user", 3), ("history", 4), ("user", 2)]
    messages += [("tool_call", 3), ("tool", 5), ("answer", 4)]
    emitted = ("tool_call", "answer")
    spans, samples = record([messages])
    said = {"source_spans": spans, "train_on": emitted}
    supervision.check_tokens(**said, **causal(samples, spans, emitted)).assert_ok(require=REQUIRED)
    # A mask built from the assistant role also trains on the answer that came with the data.
    by_role = causal(samples, spans, (*emitted, "history"))
    report = supervision.check_tokens(**said, **by_role)
    assert report.boundary == "loss, train_on=answer+tool_call, samples=1"
    assert failures(report) == [
        ("membership", "sample=0 turn=2 offset=0..3", "extra uses, source=history")
    ]
    assert "Extra by source: history 4." in report.note


@pytest.mark.parametrize(
    "shift,reason",
    [
        (0, "predicted from itself, the label is not shifted"),
        (2, "predicted from 2 tokens back, expected 1"),
    ],
)
def test_a_wrong_shift_fails_alignment_while_the_right_tokens_are_consumed(shift, reason):
    spans, samples = record(BOTH)
    report = supervision.check_tokens(
        source_spans=spans, train_on="generated", **causal(samples, spans, shift=shift)
    )
    assert report.coverage["membership"] == "PASS" and report.coverage["label_alignment"] == "FAIL"
    assert failures(report) == [
        ("label_alignment", "sample=0 turn=1 offset=0..3", reason),
        ("label_alignment", "sample=0 turn=3 offset=0..4", reason),
        ("label_alignment", "sample=1 turn=1 offset=0..5", reason),
    ]
    assert "slices its logits and its labels" in report.next_probe


def test_labels_read_backwards_and_a_mask_one_position_early():
    spans, samples = record([DIRECT])
    seen = causal(samples, spans)
    swapped = {**seen, "source_ids": seen["predicted_from"], "predicted_from": seen["source_ids"]}
    swapped["loss_mask"] = [[False, False, False, True, True, True, True, True]]
    backwards = supervision.check_tokens(source_spans=spans, train_on="generated", **swapped)
    assert ("label_alignment", "sample=0 turn=1 offset=0..4") == failures(
        backwards, "label_alignment"
    )[0][:2]
    assert "predicted from a token 1 ahead, the label is not shifted" in str(backwards)

    early = {**seen, "loss_mask": [seen["loss_mask"][0][1:] + [False]]}
    late = supervision.check_tokens(source_spans=spans, train_on="generated", **early)
    assert failures(late) == [
        ("membership", "sample=0 turn=0 offset=2", "extra uses, source=prompt"),
        ("membership", "sample=0 turn=1 offset=5", "missing uses, masked out at the loss"),
    ]
    assert late.note == "1 extra and 1 missing labels. Extra by source: prompt 1."


def test_packing_that_drops_the_mask_trains_on_prompts_and_across_samples():
    spans, samples = record(BOTH)
    row = samples[0] + samples[1]
    seen = causal([row], spans)
    dropped = {**seen, "loss_mask": [[True] * (len(row) - 1)]}
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **dropped)
    assert failures(report) == [
        ("membership", "sample=0 turn=0 offset=1..4", "extra uses, source=prompt"),
        ("membership", "sample=0 turn=2 offset=0..5", "extra uses, source=tool"),
        ("membership", "sample=1 turn=0 offset=0..2", "extra uses, source=prompt"),
        (
            "label_alignment",
            "sample=1 turn=0 offset=0",
            "predicted from sample=0 turn=3 offset=4, another sample",
        ),
    ]
    assert report.note == "13 extra and 0 missing labels. Extra by source: prompt 7, tool 6."
    # A loss over every token still cannot learn the first token of the second sample.
    whole = supervision.check_tokens(
        source_spans=spans, train_on=("prompt", "tool", "generated"), **dropped
    )
    assert failures(whole, "membership") == [
        (
            "membership",
            "sample=1 turn=0 offset=0",
            "extra uses, the first token of a sample has no input to be predicted from",
        )
    ]
    masked = [[True] * (len(row) - 1)]
    masked[0][len(samples[0]) - 1] = False
    supervision.check_tokens(
        source_spans=spans,
        train_on=("prompt", "tool", "generated"),
        **{**seen, "loss_mask": masked},
    ).assert_ok(require=REQUIRED)


def test_a_label_predicted_from_padding_or_from_another_row():
    spans, samples = record([DIRECT, DIRECT])
    seen = causal(samples, spans)
    padded = {**seen, "predicted_from": [[PAD] * 8, seen["predicted_from"][1]]}
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **padded)
    assert failures(report) == [
        (
            "label_alignment",
            "sample=0 turn=1 offset=0..5",
            "predicted from id=-1, outside the source record",
        )
    ]
    rolled = {**seen, "predicted_from": seen["predicted_from"][::-1]}
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **rolled)
    assert len(failures(report, "label_alignment")) == 12 and "another sample" in str(report)
    assert report.coverage["membership"] == "PASS"


def test_truncation_is_reported_until_the_record_declares_it():
    limit = 12  # tokens kept per sample
    spans, samples = record(BOTH)
    cut = causal([ids[:limit] for ids in samples], spans)
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **cut)
    assert [str(f) for f in report.findings if f.status == "FAIL"] == [
        (
            "FAIL membership sample=0 turn=3 offset=0..4 expected=5 observed=0 delta=-5 "
            "missing uses, never reached the loss"
        )
    ]
    # The declared limit removes the same tokens from the record, and from nothing else.
    kept, _ = record([[("prompt", 5), ("generated", 4), ("tool", 3)], DIRECT])
    spans = [
        Span(s.sample, s.turn, s.source, ids)
        for s, ids in zip(kept, _ids(samples, kept, limit), strict=True)
    ]
    supervision.check_tokens(source_spans=spans, train_on="generated", **cut).assert_ok(
        require=REQUIRED
    )
    longer = causal([ids[: limit + 1] for ids in samples], spans)
    longer["loss_mask"][0][-1] = True
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **longer)
    assert failures(report) == [("membership", "id=12", "extra uses, not in the source record")]
    assert report.note == "1 extra and 0 missing labels. Extra by source: outside the record 1."


def _ids(samples, kept, limit):
    """The first IDs of each sample, cut into the spans of a shorter record."""
    rows = iter([iter(ids[:limit]) for ids in samples])
    row, sample = next(rows), 0
    for span in kept:
        if span.sample != sample:
            row, sample = next(rows), span.sample
        yield [next(row) for _ in span.ids]


def test_a_sample_without_any_label_fails_once():
    spans, samples = record(BOTH)
    short = causal([samples[0], samples[1][:3]], spans)  # the limit cut the whole answer
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **short)
    assert [str(f) for f in report.findings if f.status == "FAIL"] == [
        (
            "FAIL membership sample=1 expected=6 observed=0 delta=-6 "
            "no label of this sample is consumed, never reached the loss"
        )
    ]
    assert report.note == "0 extra and 6 missing labels."
    silenced = causal(samples, spans)
    silenced["loss_mask"][1] = [False] * len(silenced["loss_mask"][1])
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **silenced)
    assert failures(report) == [
        ("membership", "sample=1", "no label of this sample is consumed, masked out at the loss")
    ]
    # Declaring the cut does not make the sample useful: nothing in it is a label.
    spans, samples = record([TOOL, [("prompt", 3)]])
    report = supervision.check_tokens(
        source_spans=spans, train_on="generated", **causal(samples, spans)
    )
    assert failures(report) == [("membership", "sample=1", "no token of this sample is a label")]
    assert report.coverage == {**report.coverage, "membership": "FAIL", "label_alignment": "PASS"}


def test_an_end_token_that_shares_the_padding_id_is_named():
    pad = eos = 0
    count = sum(n for _, n in DIRECT)
    vocabulary = {key: 10 + key for key in range(2 * count)}
    for last in (count - 1, 2 * count - 1):
        vocabulary[last] = eos
    spans, samples = record([DIRECT, DIRECT], vocabulary)
    seen = causal(samples, spans)
    tokens = [[vocabulary[key] for key in row] for row in seen["source_ids"]]
    # The collator hides every label that equals the padding token.
    by_value = [
        [m and t != pad for m, t in zip(*pair, strict=True)]
        for pair in zip(seen["loss_mask"], tokens, strict=True)
    ]
    report = supervision.check_tokens(
        source_spans=spans,
        train_on="generated",
        **{**seen, "loss_mask": by_value},
        target_ids=tokens,
        pad_id=pad,
    )
    reason = "missing uses, masked out at the loss, its token shares the padding ID"
    assert failures(report) == [
        ("membership", "sample=0 turn=1 offset=5", reason),
        ("membership", "sample=1 turn=1 offset=5", reason),
    ]
    assert report.coverage["label_alignment"] == "PASS"
    other = supervision.check_tokens(
        source_spans=spans, train_on="generated", **{**seen, "loss_mask": by_value}, pad_id=99
    )
    assert failures(other)[0][2] == "missing uses, masked out at the loss"
    supervision.check_tokens(
        source_spans=spans, train_on="generated", **seen, target_ids=tokens, pad_id=pad
    ).assert_ok(require=REQUIRED)


def test_label_tokens_are_compared_with_the_recorded_tokens():
    vocabulary = {key: 100 + key for key in range(40)}
    spans, samples = record(BOTH, vocabulary)
    seen = causal(samples, spans)
    tokens = [[vocabulary[key] for key in row] for row in seen["source_ids"]]
    said = {"source_spans": spans, "train_on": "generated"}
    supervision.check_tokens(**said, **seen, target_ids=tokens).assert_ok(require=REQUIRED)
    # The label array was shifted once more than the ID array.
    moved = [row[1:] + [-100] for row in tokens]
    report = supervision.check_tokens(**said, **seen, target_ids=moved)
    reason = "label token differs from the recorded token"
    assert failures(report) == [
        ("label_alignment", "sample=0 turn=1 offset=0..3", reason),
        ("label_alignment", "sample=0 turn=3 offset=0..4", reason),
        ("label_alignment", "sample=1 turn=1 offset=0..5", reason),
    ]
    assert report.coverage["membership"] == "PASS"
    bare, _ = record(BOTH)
    report = supervision.check_tokens(
        source_spans=bare, train_on="generated", **seen, target_ids=tokens
    )
    assert reasons(report) == [
        ("label_alignment", "15 consumed labels lack a recorded or a target token")
    ]
    holes = [[None] * len(row) for row in tokens]
    report = supervision.check_tokens(**said, **seen, target_ids=holes)
    assert report.coverage == {
        **report.coverage,
        "membership": "PASS",
        "label_alignment": "UNKNOWN",
    }


def test_label_tokens_alone_show_a_misplaced_label_but_not_the_input_behind_it():
    vocabulary = {key: 100 + key for key in range(40)}
    spans, samples = record(BOTH, vocabulary)
    seen = causal(samples, spans)
    said = {"source_spans": spans, "train_on": "generated"}
    at_labels = {"source_ids": seen["source_ids"], "loss_mask": seen["loss_mask"]}
    tokens = [[vocabulary[key] for key in row] for row in seen["source_ids"]]
    report = supervision.check_tokens(**said, **at_labels, target_ids=tokens)
    report.assert_ok(require=REQUIRED)
    matched = ("label_alignment", "15 label tokens match the recorded tokens")
    assert reasons(report, "PASS") == [("membership", "15 labels match"), matched]
    # The label array was cut one position later than the ID array.
    moved = [row[1:] + [-100] for row in tokens]
    report = supervision.check_tokens(**said, **at_labels, target_ids=moved)
    assert [f[0] for f in failures(report)] == ["label_alignment"] * 3
    assert {f[2] for f in failures(report)} == {"label token differs from the recorded token"}
    # IDs and tokens both ride with the labels. Logits read one position late pass
    # until the input behind them is recorded too.
    late = {**at_labels, "predicted_from": seen["source_ids"], "target_ids": tokens}
    report = supervision.check_tokens(**said, **late)
    assert {f[2] for f in failures(report)} == {"predicted from itself, the label is not shifted"}
    both = supervision.check_tokens(**said, **seen, target_ids=tokens)
    assert reasons(both, "PASS")[1:] == [
        matched,
        ("label_alignment", "15 labels are predicted from the token before them"),
    ]


def test_without_the_position_of_each_label_only_the_count_is_compared():
    said, seen, _ = multi_turn(BOTH)
    report = supervision.check_tokens(**said, loss_mask=seen["loss_mask"])
    assert report.status == "UNKNOWN" and not failures(report)
    assert reasons(report) == [
        ("membership", "need source_ids to tell which labels are consumed"),
        (
            "label_alignment",
            "need source_ids and loss_mask in one layout with predicted_from or target_ids",
        ),
    ]
    with pytest.raises(AssertionError, match="membership=UNKNOWN, label_alignment=UNKNOWN"):
        report.assert_ok(require=REQUIRED)
    said, seen, _ = multi_turn(BOTH, "attention")
    report = supervision.check_tokens(**said, loss_mask=seen["loss_mask"])
    assert [str(f) for f in report.findings if f.status == "FAIL"] == [
        "FAIL membership total uses expected=15 observed=21 delta=+6"
    ]
    assert report.coverage["label_alignment"] == "UNKNOWN"
    # The labels show which tokens are consumed. Where each is predicted from stays open.
    report = supervision.check_tokens(
        **said, source_ids=seen["source_ids"], loss_mask=seen["loss_mask"]
    )
    assert failures(report) == [
        ("membership", "sample=0 turn=2 offset=0..5", "extra uses, source=tool")
    ]
    assert report.coverage["label_alignment"] == "UNKNOWN"


def test_an_upstream_mask_never_shows_what_the_loss_consumed():
    said, seen, _ = multi_turn(BOTH)
    pairs = zip(seen["source_ids"], seen["loss_mask"], strict=True)
    marked = [key for row, mask in pairs for key, on in zip(row, mask, strict=True) if on]
    report = supervision.check_tokens(**said, allowed_ids=marked)
    assert report.status == "UNKNOWN" and report.coverage == {
        "membership": "UNKNOWN",
        "label_alignment": "UNKNOWN",
        "allowed": "PASS",
        "visible": "NOT_CHECKED",
    }
    assert reasons(report)[0] == (
        "membership",
        "need loss_mask as this loss applied it, an upstream mask does not show that",
    )
    assert ("allowed", "15 marked tokens match") in reasons(report, "PASS")
    with pytest.raises(AssertionError, match="membership=UNKNOWN"):
        report.assert_ok(require=REQUIRED)
    # The same batch through a loss that ignores the mask it was given.
    _, wrong, _ = multi_turn(BOTH, "attention")
    report = supervision.check_tokens(**said, **wrong, allowed_ids=marked)
    assert report.coverage["allowed"] == "PASS" and report.coverage["membership"] == "FAIL"
    assert report.note.endswith(
        "The upstream mask matches the declaration, so the difference arises after it."
    )


def test_an_upstream_mask_is_compared_with_the_declaration_on_its_own():
    spans, samples = record(BOTH)
    source = origin(spans)
    sampled = [key for ids in samples for key in ids if source[key] == "generated"]
    said = {"source_spans": spans, "train_on": "generated"}
    tool = [key for key in samples[0] if source[key] == "tool"]
    report = supervision.check_tokens(**said, allowed_ids=[sampled[1:], tool[:2]])
    assert report.status == "FAIL"  # the missing loss mask does not hide a known contradiction
    assert failures(report) == [
        ("allowed", "sample=0 turn=1 offset=0", "missing uses, not under the upstream mask"),
        ("allowed", "sample=0 turn=2 offset=0..1", "extra uses, source=tool"),
    ]
    assert "after truncation and packing" in report.next_probe
    # A mask over every token of a source may include the first token of a sample.
    everything = {"source_spans": spans, "train_on": ("prompt", "tool", "generated")}
    whole = supervision.check_tokens(**everything, allowed_ids=samples)
    assert whole.coverage["allowed"] == "PASS"
    assert (
        supervision.check_tokens(**everything, allowed_ids=[ids[1:] for ids in samples]).coverage[
            "allowed"
        ]
        == "PASS"
    )
    assert reasons(supervision.check_tokens(**said, allowed_ids=3))[-1] == (
        "allowed",
        "allowed_ids must list token IDs",
    )


def test_the_model_input_holds_every_recorded_token_once():
    said, seen, rows = multi_turn(BOTH)
    real = [key for row in rows for key in row if key != PAD]
    report = supervision.check_tokens(**said, **seen, visible_ids=real)
    report.assert_ok(require=(*REQUIRED, "visible"))
    assert "29 input tokens match" in str(report)
    attended = supervision.check_tokens(**said, **seen, visible_ids=rows)
    assert [str(f) for f in attended.findings if f.status == "FAIL"] == [
        "FAIL visible id=-1 expected=0 observed=11 delta=+11 extra uses, not in the source record"
    ]
    assert "attention mask of the batch" in attended.next_probe
    hidden = [key for key in real if not 9 <= key < 15]  # the tool result is cut out of the context
    report = supervision.check_tokens(**said, **seen, visible_ids=[*hidden, real[0]])
    assert failures(report) == [
        ("visible", "sample=0 turn=0 offset=0", "extra uses, source=prompt"),
        ("visible", "sample=0 turn=2 offset=0..5", "missing uses, not in the model input"),
    ]
    assert report.coverage["membership"] == "PASS" and report.note.startswith("Only recorded IDs")


def test_unreadable_ids_leave_the_check_open_and_keep_known_contradictions():
    said, seen, _ = multi_turn(BOTH, "attention")
    holes = [list(row) for row in seen["source_ids"]]
    holes[1][0] = None  # a consumed label whose ID was lost
    report = supervision.check_tokens(**said, **{**seen, "source_ids": holes})
    assert reasons(report) == [("membership", "missing or invalid token IDs")]
    assert failures(report) == [
        ("membership", "sample=0 turn=2 offset=0..5", "extra uses, source=tool"),
        ("membership", "total uses", ""),  # 21 labels where 15 were declared
    ]
    blind = [list(row) for row in seen["predicted_from"]]
    blind[1][0] = blind[1][1] = 2.0
    said, seen, _ = multi_turn(BOTH)
    report = supervision.check_tokens(**said, **{**seen, "predicted_from": blind})
    assert reasons(report) == [
        ("label_alignment", "2 consumed labels have no readable predicted_from")
    ]
    assert report.coverage["membership"] == "PASS"
    nothing = [[False] * len(row) for row in seen["loss_mask"]]
    report = supervision.check_tokens(**said, **{**seen, "loss_mask": nothing})
    assert ("label_alignment", "no consumed label to check") in reasons(report)
    assert [position for _, position, _ in failures(report)] == ["sample=0", "sample=1"]


@pytest.mark.parametrize(
    "mask,status,position,reason",
    [
        ([[True, 2, False]], "UNKNOWN", "index=1", "loss_mask is not a bool or exact 0/1"),
        ([[1, 0, None]], "UNKNOWN", "index=2", "loss_mask is not a number"),
        ([[float("nan"), 0, 1]], "FAIL", "index=0", "loss_mask is not finite"),
        ([[1, 0]], "UNKNOWN", "", LAYOUT),
        ([1, 0, 1], "UNKNOWN", "", LAYOUT),
    ],
)
def test_a_mask_that_cannot_be_read_judges_nothing(mask, status, position, reason):
    spans = [Span(0, 0, "prompt", [0]), Span(0, 1, "generated", [1, 2, 3])]
    report = supervision.check_tokens(
        source_spans=spans,
        train_on="generated",
        source_ids=[[1, 2, 3]],
        predicted_from=[[0, 1, 2]],
        loss_mask=mask,
    )
    first, second = report.findings
    assert (first.status, first.check, first.position, first.reason) == (
        status,
        "membership",
        position,
        reason,
    )
    assert (second.status, second.check) == ("UNKNOWN", "label_alignment")


SPAN = Span(0, 0, "generated", [0, 1])


@pytest.mark.parametrize(
    "spans,train,reason",
    [
        ([], "generated", "source_spans must be a nonempty list of Span records"),
        (SPAN, "generated", "source_spans must be a nonempty list of Span records"),
        ([SPAN, (0, 0, "generated", [2])], "generated", "source_spans must be a nonempty list"),
        ([Span(True, 0, "generated", [0])], "generated", "span 0 needs an integer sample and turn"),
        (
            [SPAN, Span(0, 1.0, "generated", [2])],
            "generated",
            "span 1 needs an integer sample and turn",
        ),
        ([Span(0, 0, "", [0])], "generated", "span 0 needs a source name"),
        ([Span(0, 0, 3, [0])], "generated", "span 0 needs a source name"),
        ([Span(0, 0, "generated", 5)], "generated", "span 0 needs one integer ID per token"),
        ([Span(0, 0, "generated", [0, 1.5])], "generated", "span 0 needs one integer ID per token"),
        (
            [Span(0, 0, "generated", [0, 1], [7])],
            "generated",
            "span 0 needs one integer token per ID",
        ),
        (
            [Span(0, 0, "generated", [0, 1], [7, "a"])],
            "generated",
            "span 0 needs one integer token",
        ),
        (
            [SPAN, Span(1, 0, "generated", [1, 2])],
            "generated",
            "id=1 appears twice in source_spans",
        ),
        ([SPAN], "", "train_on must name one source or several"),
        ([SPAN], [], "train_on must name one source or several"),
        ([SPAN], ["generated", 3], "train_on must name one source or several"),
        ([SPAN], None, "train_on must name one source or several"),
        ([SPAN], "generate", "no span has a source that train_on names"),
    ],
)
def test_a_record_or_a_declaration_that_cannot_be_used_is_unknown(spans, train, reason):
    report = supervision.check_tokens(
        source_spans=spans,
        train_on=train,
        source_ids=[1],
        predicted_from=[0],
        loss_mask=[True],
        allowed_ids=[1],
    )
    assert report.status == "UNKNOWN" and len(report.findings) == 3
    assert {f.check for f in report.findings} == {"membership", "label_alignment", "allowed"}
    assert all(f.status == "UNKNOWN" and reason in f.reason for f in report.findings)
    assert report.coverage["visible"] == "NOT_CHECKED"


def test_an_invalid_padding_id_is_unknown_and_a_missing_source_is_not():
    spans, samples = record(BOTH)
    seen = causal(samples, spans)
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **seen, pad_id=0.5)
    assert reasons(report) == [(name, "pad_id must be an integer") for name in REQUIRED]
    assert report.boundary == "loss, train_on=generated, samples=2"
    # This batch holds no tool call. Naming the source is still a valid declaration.
    both = supervision.check_tokens(source_spans=spans, train_on={"generated", "tool_call"}, **seen)
    both.assert_ok(require=REQUIRED)
    assert both.boundary == "loss, train_on=generated+tool_call, samples=2"


def test_spans_that_share_storage_with_the_batch_are_not_a_record():
    spans, _ = record([DIRECT])
    sampled = spans[1].ids  # the very list the loss reports as its labels
    seen = {
        "source_ids": [sampled],
        "predicted_from": [[key - 1 for key in sampled]],
        "loss_mask": [[True] * len(sampled)],
    }
    report = supervision.check_tokens(source_spans=spans, train_on="generated", **seen)
    reason = "record the spans independently of the IDs read from the batch"
    assert reasons(report) == [(name, reason) for name in REQUIRED]
    with pytest.raises(AssertionError, match="membership=UNKNOWN"):
        report.assert_ok(require=REQUIRED)
    copied = {**seen, "source_ids": [list(sampled)]}
    supervision.check_tokens(source_spans=spans, train_on="generated", **copied).assert_ok(
        require=REQUIRED
    )


def test_a_long_run_of_wrong_labels_is_one_finding():
    rollouts = [[("prompt", 50), ("generated", 30), ("tool", 5000), ("generated", 40)]] * 3
    said, seen, _ = multi_turn(rollouts, "attention")
    report = supervision.check_tokens(**said, **seen)
    assert failures(report) == [
        ("membership", f"sample={sample} turn=2 offset=0..4999", "extra uses, source=tool")
        for sample in range(3)
    ]
    assert report.note == "15000 extra and 0 missing labels. Extra by source: tool 15000."
    assert "more" not in str(report)


def test_spans_of_several_samples_may_alternate():
    spans = [
        Span(0, 0, "prompt", [0, 1]),
        Span(1, 0, "prompt", [10]),
        Span(0, 1, "generated", [2, 3]),
        Span(1, 1, "generated", [11, 12, 13]),
    ]
    rows = [[0, 1, 2, 3], [10, 11, 12, 13]]
    report = supervision.check_tokens(
        source_spans=spans, train_on="generated", **causal(rows, spans)
    )
    report.assert_ok(require=REQUIRED)
    assert "5 labels match" in str(report)


def test_the_example_separates_tool_output_from_what_the_model_sampled(capsys):
    example = Path(__file__).parents[1] / "examples/supervision/tool_tokens.py"
    data = runpy.run_path(str(example), run_name="__main__")
    printed = capsys.readouterr().out
    assert "Tool call  attention mask  FAIL" in printed
    assert "Tool call  response mask   PASS" in printed
    assert "No tool    attention mask  PASS" in printed
    assert "FAIL membership sample=0 turn=2 offset=0..5 expected=0 observed=6" in printed
    assert "The response mask alone: allowed=PASS membership=UNKNOWN" in printed
    data["audit"]([data["WITH_TOOL"]] * 3, "response mask").assert_ok(require=REQUIRED)
