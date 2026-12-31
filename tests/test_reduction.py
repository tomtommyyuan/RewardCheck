"""Offline records of one optimizer update: which elements it used and with what weight."""

import runpy
from pathlib import Path

import pytest

from rewardcheck import reduction
from rewardcheck.reduction import Part

REQUIRED = ("membership", "effective_weights")
SHORT, LONG = [1, 0], [2, 3, 4, 5, 6, 7]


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


def check(parts, rule="token_mean", ids=range(8), **options):
    return reduction.check_update(expected_ids=ids, reduction=rule, parts=parts, **options)


def split(short, long, **options):
    """Two backward calls with a local mean over two and six tokens."""
    return [
        Part(ids=list(SHORT), divisor=2, backward_scale=short, **options),
        Part(ids=list(LONG), divisor=6, backward_scale=long, **options),
    ]


def weights(report):
    return [(f.position, f.expected, f.observed) for f in report.findings if f.status == "FAIL"]


def test_equal_microbatch_scales_overweight_the_short_part_and_token_shares_repair_it():
    wrong = check(split(0.5, 0.5), name="policy", dp_size=1, dp_reduce="sum")
    assert wrong.status == "FAIL" and "policy, token_mean, parts=2" in wrong.boundary
    assert wrong.coverage == {"membership": "PASS", "effective_weights": "FAIL"}
    assert weights(wrong) == [
        *((f"rank=0 part=0 id={i}", 1 / 8, 1 / 4) for i in SHORT),
        *((f"rank=0 part=1 id={i}", 1 / 8, 1 / 12) for i in LONG),
    ]
    assert "2 heavier and 6 lighter than declared" in wrong.note
    assert "backward_scale" in wrong.note and "divisor" in wrong.next_probe
    assert str(wrong.findings[1]) == (
        "FAIL effective_weights rank=0 part=0 id=1 expected=0.125 observed=0.25 delta=+0.125"
    )
    with pytest.raises(AssertionError, match="effective_weights=FAIL"):
        wrong.assert_ok(require=REQUIRED)
    fixed = check(split(2 / 8, 6 / 8))
    fixed.assert_ok(require=REQUIRED)
    assert "not the gradient" in fixed.note and "8 weights match" in str(fixed)


@pytest.mark.parametrize(
    "parts,options",
    [
        ([Part(ids=range(8), divisor=8)], {}),
        (split(2 / 8, 6 / 8)[::-1], {}),
        ([Part(ids=range(i, i + 4), divisor=4, backward_scale=1 / 2) for i in (0, 4)], {}),
        ([Part(ids=[i], divisor=1, backward_scale=1 / 8) for i in (5, 0, 7, 2, 1, 6, 3, 4)], {}),
        ([Part(ids=SHORT, divisor=8), Part(ids=LONG, divisor=8, rank=1)], {"dp_size": 2}),
        (
            [
                Part(ids=LONG, divisor=6, backward_scale=2 * 6 / 8),
                Part(ids=SHORT, divisor=2, backward_scale=2 * 2 / 8, rank=1),
            ],
            {"dp_size": 2, "dp_reduce": "mean"},
        ),
        (
            [Part(ids=[0, 1, 2, 3], divisor=4, rank=r) for r in (0, 1)],
            {"dp_size": 2, "dp_reduce": "mean", "ids": [0, 1, 2, 3] * 2},
        ),
    ],
)
def test_one_logical_batch_keeps_its_target_across_splits_orders_and_ranks(parts, options):
    check(parts, **options).assert_ok(require=REQUIRED)


def test_uneven_ranks_that_average_local_means_fail_on_both_ranks():
    parts = [Part(ids=SHORT, divisor=2), Part(ids=LONG, divisor=6, rank=1)]
    wrong = check(parts, dp_size=2, dp_reduce="mean")
    assert weights(wrong) == [
        *((f"rank=0 part=0 id={i}", 1 / 8, 1 / 4) for i in SHORT),
        *((f"rank=1 part=1 id={i}", 1 / 8, 1 / 12) for i in LONG),
    ]
    # Summing the same local means is wrong on every element as well.
    assert len(weights(check(parts, dp_size=2))) == 8


def test_accumulation_on_two_ranks_names_only_the_parts_whose_size_is_not_the_average():
    chunks = [(0, [0]), (0, [1, 2]), (1, [3, 4, 5]), (1, [6, 7])]

    def update(scale):
        parts = [
            Part(ids=ids, divisor=len(ids), backward_scale=scale(len(ids)), rank=rank)
            for rank, ids in chunks
        ]
        return check(parts, dp_size=2, dp_reduce="mean")

    # Two accumulation steps per rank. The ranks then average their gradients.
    wrong = update(lambda count: 1 / 2)
    assert weights(wrong) == [
        ("rank=0 part=0 id=0", 1 / 8, 1 / 4),
        *((f"rank=1 part=2 id={i}", 1 / 8, 1 / 12) for i in (3, 4, 5)),
    ]
    assert "1 heavier and 3 lighter" in wrong.note
    update(lambda count: 2 * count / 8).assert_ok(require=REQUIRED)


def test_sequence_mean_accepts_the_split_that_token_mean_rejects():
    groups = ["a"] * 2 + ["b"] * 6
    by_sequence = {"rule": "sequence_mean", "ids": SHORT + LONG, "groups": groups}
    check(split(0.5, 0.5), **by_sequence).assert_ok(require=REQUIRED)
    wrong = check(split(2 / 8, 6 / 8), **by_sequence)
    assert weights(wrong)[0] == ("rank=0 part=0 id=1", 1 / 4, 1 / 8)
    assert weights(wrong)[-1] == ("rank=0 part=1 id=7", 1 / 12, 1 / 8)
    # One backward call can hold both sequences if it records the weight of each token.
    whole = Part(ids=SHORT + LONG, divisor=2, weights=[1 / 2] * 2 + [1 / 6] * 6)
    check([whole], **by_sequence).assert_ok(require=REQUIRED)


def test_a_short_last_window_fails_a_mean_and_passes_a_declared_fixed_divisor():
    # Four accumulation steps were configured and the epoch ended after two.
    window = [Part(ids=range(i, i + 4), divisor=4, backward_scale=1 / 4) for i in (0, 4)]
    short = check(window)
    assert {(expected, observed) for _, expected, observed in weights(short)} == {(1 / 8, 1 / 16)}
    assert len(weights(short)) == 8 and "0 heavier and 8 lighter" in short.note
    check(window, rule="fixed", expected_denominator=16).assert_ok(require=REQUIRED)
    assert check(window, rule="fixed", expected_denominator=8).status == "FAIL"


def test_declared_weights_follow_their_ids_through_any_order():
    target = {"ids": [10, 11, 12], "expected_weights": [1, 2, 1]}
    target.update(rule="fixed", expected_denominator=4)
    check([Part(ids=[12, 11, 10], divisor=4, weights=[1, 2, 1])], **target).assert_ok()
    swapped = check([Part(ids=[12, 11, 10], divisor=4, weights=[2, 1, 1])], **target)
    assert weights(swapped) == [
        ("rank=0 part=0 id=12", 0.25, 0.5),
        ("rank=0 part=0 id=11", 0.5, 0.25),
    ]
    assert "1 heavier and 1 lighter" in swapped.note


def test_repeated_sampling_is_legal_and_an_unplanned_repeat_names_its_parts():
    ids = [0, 0, 1]
    check([Part(ids=[0], divisor=3), Part(ids=[1, 0], divisor=3)], ids=ids).assert_ok()
    lighter = check([Part(ids=[0], divisor=3), Part(ids=[1, 0], divisor=6)], ids=ids)
    assert [position for position, _, _ in weights(lighter)] == [
        "rank=0 part=1 id=1",
        "rank=0 part=1 id=0",
    ]
    extra = check([Part(ids=SHORT, divisor=8), Part(ids=[2, 3, 4, 5, 6, 0], divisor=8)])
    assert extra.coverage == {"membership": "FAIL", "effective_weights": "UNKNOWN"}
    assert [(f.position, f.expected, f.observed, f.reason) for f in extra.findings[:2]] == [
        ("id=0", 1, 2, "extra uses, consumed in rank=0 part=0, rank=0 part=1"),
        ("id=7", 1, 0, "missing uses"),
    ]


def test_an_empty_part_still_takes_its_share_and_an_empty_update_never_passes():
    kept = Part(ids=[0, 1, 2, 3], divisor=4, backward_scale=0.5)
    masked = check([kept, Part(ids=[], divisor=1, backward_scale=0.5)], ids=range(4))
    assert {(expected, observed) for _, expected, observed in weights(masked)} == {(1 / 4, 1 / 8)}
    check([Part(ids=[0, 1, 2, 3], divisor=4), Part(ids=[])], ids=range(4)).assert_ok()
    nothing = check([Part(ids=[])], ids=[])
    assert nothing.coverage == {"membership": "UNKNOWN", "effective_weights": "UNKNOWN"}
    assert [f.reason for f in nothing.findings] == ["no uses to check", "no weights to compare"]
    # A recorded division by zero is a defect even where no element was left to weigh.
    zero = check([Part(ids=[0, 1, 2, 3], divisor=4), Part(ids=[], divisor=0)], ids=range(4))
    assert weights(zero) == [("rank=0 part=1", None, None)]
    assert "divisor must be positive" in str(zero) and zero.coverage["membership"] == "PASS"


def test_an_unrecorded_rank_is_unknown_and_a_recorded_empty_rank_is_a_missing_use():
    rank0 = Part(ids=SHORT, divisor=8)
    unseen = check([rank0], dp_size=2)
    assert unseen.coverage == {"membership": "UNKNOWN", "effective_weights": "UNKNOWN"}
    assert "UNKNOWN membership rank=1 no part recorded for 1 of 2 ranks" in str(unseen)
    with pytest.raises(AssertionError, match="membership=UNKNOWN"):
        unseen.assert_ok(require=REQUIRED)
    # What the recorded rank shows can still contradict the declaration.
    wrong = check([Part(ids=SHORT, divisor=2)], dp_size=2, dp_reduce="mean")
    assert wrong.coverage == {"membership": "UNKNOWN", "effective_weights": "FAIL"}
    assert len(weights(wrong)) == 2
    stray = check([Part(ids=[1, 99], divisor=8)], dp_size=2)
    assert stray.coverage["membership"] == "FAIL" and "id=99" in str(stray)
    complete = check([rank0, Part(ids=[], rank=1)], dp_size=2)
    assert complete.coverage["membership"] == "FAIL"
    missing = [f.position for f in complete.findings if f.status == "FAIL"]
    assert missing == [f"id={i}" for i in LONG]
    # A rank label decides which ranks are covered, never the weight of a use.
    outside = check([rank0, Part(ids=LONG, divisor=8, rank=2)], dp_size=2)
    assert outside.coverage == {"membership": "UNKNOWN", "effective_weights": "PASS"}
    assert "rank=2 part=1 rank must be a whole number below dp_size" in str(outside)
    for label in ("a", None, 0.0, False, -1):
        unplaced = check([Part(ids=range(8), divisor=8, rank=label)])
        assert unplaced.coverage == {"membership": "UNKNOWN", "effective_weights": "PASS"}


@pytest.mark.parametrize(
    "options,coverage",
    [
        ({"rule": "mean"}, "effective_weights"),
        ({"rule": None}, "effective_weights"),
        ({"rule": "fixed"}, "effective_weights"),
        ({"rule": "fixed", "expected_denominator": 0}, "effective_weights"),
        ({"rule": "fixed", "expected_denominator": float("inf")}, "effective_weights"),
        ({"expected_denominator": 8}, "effective_weights"),
        ({"groups": [0] * 8}, "effective_weights"),
        ({"rule": "sequence_mean"}, "effective_weights"),
        ({"rule": "sequence_mean", "groups": [0] * 7}, "effective_weights"),
        ({"rule": "sequence_mean", "groups": [0] * 7 + [None]}, "effective_weights"),
        ({"rule": "sequence_mean", "groups": [[0]] * 8}, "effective_weights"),
        ({"expected_weights": [1] * 7}, "effective_weights"),
        ({"expected_weights": [1] * 7 + [None]}, "effective_weights"),
        ({"expected_weights": [1] * 7 + [float("nan")]}, "effective_weights"),
        ({"expected_weights": [10**400] * 8}, "effective_weights"),
        (
            {"rule": "fixed", "expected_denominator": 5e-324, "expected_weights": [1e308] * 8},
            "effective_weights",
        ),
        ({"rtol": -1}, "effective_weights"),
        ({"atol": float("nan")}, "effective_weights"),
        ({"dp_size": 0}, "membership"),
        ({"dp_size": True}, "membership"),
        ({"dp_size": 1.0}, "membership"),
        ({"dp_reduce": "avg"}, "membership"),
        ({"dp_reduce": None}, "membership"),
    ],
)
def test_an_unusable_declaration_is_unknown_and_never_raises(options, coverage):
    report = check([Part(ids=range(8), divisor=8)], **options)
    assert report.status == "UNKNOWN" and report.coverage[coverage] == "UNKNOWN"
    assert report.coverage["effective_weights"] == "UNKNOWN" and report.next_probe


@pytest.mark.parametrize("parts", [None, [], "parts", [("ids", 1)], [Part(ids="tokens")]])
def test_records_that_cannot_be_read_leave_both_checks_unknown(parts):
    report = check(parts)
    assert report.coverage == {"membership": "UNKNOWN", "effective_weights": "UNKNOWN"}
    assert check(parts, ids="tokens").status == "UNKNOWN"


@pytest.mark.parametrize(
    "field,value,status,reason",
    [
        ("divisor", None, "UNKNOWN", "divisor is not a number"),
        ("divisor", True, "UNKNOWN", "divisor is not a number"),
        ("divisor", 0, "FAIL", "divisor must be positive"),
        ("divisor", float("nan"), "FAIL", "divisor is not finite"),
        ("backward_scale", None, "UNKNOWN", "backward_scale is not a number"),
        ("backward_scale", float("inf"), "FAIL", "backward_scale is not finite"),
        ("weights", [1, 1, 1], "UNKNOWN", "need one weight per ID"),
        ("weights", [1, 1, 1, None], "UNKNOWN", "id=7 weight is not a number"),
        ("weights", [1, 1, 1, float("nan")], "FAIL", "id=7 weight is not finite"),
    ],
)
def test_a_damaged_part_is_located_and_never_hides_a_wrong_weight_elsewhere(
    field, value, status, reason
):
    damaged = {"ids": range(4, 8), "divisor": 8, field: value}
    report = check([Part(ids=range(4), divisor=8), Part(**damaged)])
    assert report.coverage == {"membership": "PASS", "effective_weights": status}
    assert f"{status} effective_weights rank=0 part=1 {reason}" in str(report)
    assert [f.status for f in report.findings].count(status) == 1
    both = check([Part(ids=range(4), divisor=4), Part(**damaged)])
    assert both.status == "FAIL" and len(weights(both)) == 4 + (status == "FAIL")


def test_a_missing_id_leaves_its_weight_unknown_and_a_known_wrong_weight_fails():
    holed = check([Part(ids=[0, 1, 2, 3, 4, 5, 6, None], divisor=8)])
    assert holed.coverage == {"membership": "UNKNOWN", "effective_weights": "UNKNOWN"}
    assert "missing or invalid element IDs" in str(holed)
    wrong = check([Part(ids=[0, 1, 2, 3, 4, 5, 6, None], divisor=4)])
    assert wrong.coverage == {"membership": "UNKNOWN", "effective_weights": "FAIL"}
    assert len(weights(wrong)) == 7
    # One undeclared share leaves the other seven comparable.
    undeclared = check([Part(ids=range(8), divisor=4)], expected_weights=[1] * 7 + [None])
    assert undeclared.coverage == {"membership": "PASS", "effective_weights": "FAIL"}
    assert [position for position, _, _ in weights(undeclared)] == [
        f"rank=0 part=0 id={i}" for i in range(7)
    ]


def test_healthy_float_rounding_passes_and_one_padded_token_in_ten_thousand_fails():
    parts = [
        Part(ids=[0, 1, 2], divisor=3, backward_scale=3 / 5),
        Part(ids=[3, 4], divisor=2, backward_scale=2 / 5),
    ]
    assert (3 / 5) / 3 != 1 / 5
    check(parts, ids=range(5)).assert_ok(require=REQUIRED)
    assert check(parts, ids=range(5), rtol=0).coverage["effective_weights"] == "FAIL"
    count = 10_000
    padded = check([Part(ids=range(count), divisor=count + 1)], ids=range(count))
    assert padded.coverage["effective_weights"] == "FAIL" and "10000 lighter" in padded.note
    assert check([Part(ids=range(count), divisor=count + 1)], ids=range(count), rtol=1e-3).ok


def test_shared_id_storage_is_not_independent_evidence():
    ids = list(range(8))
    shared = check([Part(ids=ids, divisor=8)], ids=ids)
    assert shared.coverage == {"membership": "UNKNOWN", "effective_weights": "PASS"}
    assert "independently" in str(shared)
    check([Part(ids=list(ids), divisor=8)], ids=ids).assert_ok(require=REQUIRED)


def test_framework_values_are_read_once_and_composite_ids_keep_their_coordinates():
    keys = [(0, 0, sample, token) for sample, length in ((0, 2), (1, 6)) for token in range(length)]
    report = reduction.check_update(
        expected_ids=Array(list(keys)),
        reduction="sequence_mean",
        groups=Array([0] * 2 + [1] * 6),
        expected_weights=Array([1.0] * 8),
        parts=[
            Part(Array(keys[:2]), Array(2), Array(0.5), Array([1.0, 1.0]), Array(0)),
            Part(ids=Array(keys[2:]), divisor=6, backward_scale=0.5),
        ],
        dp_size=Array(1),
    )
    report.assert_ok(require=REQUIRED)
    wrong = check(
        [Part(ids=keys[:2], divisor=2, backward_scale=0.5), Part(ids=keys[2:], divisor=6)], ids=keys
    )
    assert weights(wrong)[0][0] == "rank=0 part=0 worker=0 env=0 episode=0 t=0"


def test_equal_split_moves_a_gradient_that_the_loss_value_cannot_show(capsys):
    example = Path(__file__).parents[1] / "examples/reduction/uneven_microbatches.py"
    data = runpy.run_path(str(example), run_name="__main__")
    printed = capsys.readouterr().out
    assert "Equal split    loss +0.000000   d loss / d theta +0.500000   FAIL" in printed
    assert "Token share    loss +0.000000   d loss / d theta -0.250000   PASS" in printed
    assert "FAIL effective_weights rank=0 part=0 id=0 expected=0.125 observed=0.25" in printed
    full = data["accumulate"]([(8, 1.0)])
    assert full(0.0) == 0 and data["slope"](full) == pytest.approx(-0.25)
    assert data["audit"]([(8, 1.0)]).ok
