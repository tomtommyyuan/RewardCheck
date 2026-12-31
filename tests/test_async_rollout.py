"""Controlled changes to a multi-version response and a checkpoint's work ledger."""

from dataclasses import replace

import pytest

from rewardcheck.async_rollout import Event, Span, Use, Work, check_resume, check_versions

STEPS = {"v10": 10, "v11": 11}
PREFIX = Span("r", 1, 0, 3, "v10", ready=10)
TAIL = Span("r", 1, 3, 5, "v11", ready=11)
USE = Use("r", 1, step=11, length=5)


def versions(spans=(TAIL, PREFIX), uses=(USE,), steps=STEPS):
    return check_versions(spans, steps, uses, max_age=1)


def test_age_is_per_segment_and_per_use_after_aligning_attempts():
    # The rejected attempt and the other request reuse offsets, never their clocks.
    other = Span("s", 1, 0, 2, "v11", ready=11)
    spans = [TAIL, replace(PREFIX, attempt=0), other, PREFIX]
    uses = [Use("s", 1, 12, 2), USE]
    versions(spans, uses).assert_ok(require=("intervals", "age", "availability"))
    late = versions(spans, [*uses, replace(USE, step=12)])
    faults = [f for f in late.findings if f.status == "FAIL"]
    assert len(faults) == 1
    assert faults[0].position == "request=r attempt=1 step=12 token=0 version=v10"
    assert (faults[0].check, faults[0].expected, faults[0].observed) == ("age", 1, 2)
    versions(spans, uses).assert_ok()


@pytest.mark.parametrize(
    ("spans", "reason", "token"),
    [
        ([replace(PREFIX, start=1), TAIL], "gap", 0),
        ([PREFIX, replace(TAIL, start=4)], "gap", 3),
        ([PREFIX, replace(TAIL, start=2)], "overlap", 2),
        ([PREFIX, replace(TAIL, start=0)], "overlap", 0),
        ([PREFIX, replace(TAIL, end=3)], "invalid", 3),
        ([PREFIX, replace(TAIL, end=6)], "length", 5),
        ([PREFIX, replace(TAIL, attempt=0)], "length", 3),
    ],
)
def test_continuation_offsets_use_independent_length(spans, reason, token):
    report = versions(spans)
    failure = next(f for f in report.findings if f.status == "FAIL")
    assert failure.check == "intervals" and reason in failure.reason
    assert f"token={token}" in failure.position
    with pytest.raises(AssertionError, match="intervals=FAIL"):
        report.assert_ok(require=("intervals",))


def test_future_revision_and_impossible_ready_times_are_separate():
    early = versions(uses=[replace(USE, step=10)])
    assert early.coverage == {"intervals": "PASS", "age": "FAIL", "availability": "FAIL"}
    assert "future" in str(early) and "token=3" in str(early)
    for ready in (10, 12):
        wrong = versions([PREFIX, replace(TAIL, ready=ready)])
        assert wrong.coverage == {"intervals": "PASS", "age": "PASS", "availability": "FAIL"}


def test_partial_capture_does_not_hide_a_stale_prefix():
    report = versions(steps={"v10": 10}, uses=[replace(USE, step=12)])
    assert report.coverage["age"] == "FAIL"
    assert any(f.status == "UNKNOWN" and "token=3" in f.position for f in report.findings)
    assert report.next_probe in str(report)


def test_availability_is_optional_but_incomplete_capture_cannot_pass():
    no_clock = versions([replace(p, ready=None) for p in (TAIL, PREFIX)])
    no_clock.assert_ok(require=("age", "intervals"))
    with pytest.raises(AssertionError, match="availability=NOT_CHECKED"):
        no_clock.assert_ok(require=("availability",))
    assert versions([replace(PREFIX, ready=None), TAIL]).coverage["availability"] == "UNKNOWN"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spans": []},
        {"uses": []},
        {"uses": [replace(USE, attempt=7)]},
        {"uses": [replace(USE, length=None)]},
        {"uses": [replace(USE, step=True)]},
        {"spans": [PREFIX, replace(TAIL, version=None)]},
        {"steps": None},
        {"steps": {"v10": False, "v11": 11}},
    ],
)
def test_incomplete_clocks_coordinates_or_lengths_are_unknown(kwargs):
    assert versions(**kwargs).status == "UNKNOWN"


PLAN = [
    Work("a", "committed", 1, updates=(9,)),
    Work("b", "retained", 2),
    Work("c", "regenerate", 1),
    Work("d", "discardable", 3),
]
EVENTS = [
    Event("c", 2, kind="attempt"),
    Event("c", 3, kind="attempt"),
    Event("c", 3, update=12),
    Event("b", 2, update=11),
]


def resume(events=EVENTS, plan=PLAN, reuse=1):
    return check_resume(plan, events, reuse=reuse, checkpoint_step=10)


def test_retries_do_not_commit_and_reuse_needs_distinct_updates():
    resume().assert_ok(require=("membership", "attempts", "commits", "boundary"))
    resume([*EVENTS, Event("d", 3, 11)]).assert_ok()
    more = [*EVENTS, Event("a", 1, 12), Event("b", 2, 12)]
    resume(more, reuse=2).assert_ok()
    stale = resume(more)
    assert stale.coverage["commits"] == "FAIL"
    assert "request=a" in str(stale) and "request=b" in str(stale)
    replay = resume([*EVENTS, Event("b", 2, 11)], reuse=2)
    assert "duplicate" in str(replay) and "update=11" in str(replay)


@pytest.mark.parametrize(
    ("replacement", "check", "key"),
    [
        ([], "membership", "b"),
        ([Event("x", 2, 11)], "membership", "x"),
        ([Event("b", 1, 11)], "attempts", "b"),
        ([Event("b", 2, 10)], "boundary", "b"),
        ([Event("b", 2, 11), Event("c", 4, 13)], "attempts", "c"),
    ],
)
def test_recovery_fault_and_repair(replacement, check, key):
    bad = resume(EVENTS[:-1] + replacement, reuse=2)
    assert any(
        f.status == "FAIL" and f.check == check and f"request={key}" in f.position
        for f in bad.findings
    )
    resume().assert_ok()


def test_regenerated_work_cannot_commit_the_cancelled_attempt():
    bad = resume([Event("c", 1, 12), EVENTS[-1]])
    assert "FAIL attempts request=c attempt=1" in str(bad)
    before = [replace(PLAN[0], updates=(11,)), *PLAN[1:]]
    assert resume(plan=before).coverage["boundary"] == "FAIL"


def test_missing_manifest_still_exposes_duplicate_commits():
    missing = resume(plan=None)
    assert missing.coverage["membership"] == missing.status == "UNKNOWN"
    double = resume([*EVENTS, Event("c", 2, 12)], plan=None, reuse=2)
    assert double.coverage["membership"] == "UNKNOWN"
    assert double.coverage["commits"] == "FAIL"
    assert "duplicate" in str(double)


def test_no_log_no_work_or_ambiguous_records_cannot_certify_resume():
    assert resume(events=None).status == "UNKNOWN"
    assert resume(events=[]).coverage["membership"] == "FAIL"
    assert resume(events=[], plan=[]).status == "UNKNOWN"
    assert resume(plan=[*PLAN, PLAN[0]]).status == "UNKNOWN"
    assert resume([*EVENTS, Event("b", 2, kind="other")]).status == "UNKNOWN"
    with pytest.raises(AssertionError, match="boundary=NOT_CHECKED"):
        check_resume(PLAN, EVENTS, reuse=1).assert_ok(require=("boundary",))


def test_partial_spans_still_expose_a_known_overlap_without_guessing_about_missing_tokens():
    hole = replace(TAIL, start=None, end=None)
    assert versions([PREFIX, hole]).status == "UNKNOWN"
    bad = versions([PREFIX, replace(TAIL, start=2, end=4), hole])
    faults = [f for f in bad.findings if f.status == "FAIL"]
    assert len(faults) == 1 and faults[0].reason == "overlap"
    assert "token=2" in faults[0].position


def test_regenerated_attempt_must_be_in_the_supplied_attempt_log():
    report = resume([*EVENTS[:2], Event("c", 99, 12), EVENTS[-1]])
    assert report.coverage["attempts"] == "FAIL"
    assert "request=c attempt=99" in str(report)
    resume(events=EVENTS[2:]).assert_ok()  # only commits were recorded


def test_permitted_drop_does_not_certify_unmeasured_attempts_or_update_numbers():
    result = resume(plan=[PLAN[-1]], events=[])
    result.assert_ok(require=("membership", "commits"))
    assert result.coverage["attempts"] == result.coverage["boundary"] == "NOT_CHECKED"
    with pytest.raises(AssertionError, match="boundary=NOT_CHECKED"):
        result.assert_ok(require=("boundary",))


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_clock_or_reuse_configuration(bad):
    with pytest.raises(ValueError, match="max_age"):
        check_versions([PREFIX], STEPS, [USE], max_age=bad)
    with pytest.raises(ValueError, match="reuse"):
        resume(reuse=bad)
    with pytest.raises(ValueError, match="checkpoint_step"):
        check_resume(PLAN, EVENTS, checkpoint_step=bad)


def test_duplicate_retry_ids_cannot_establish_which_attempt_was_committed():
    retry, commit = EVENTS[1:3]
    report = resume([retry, retry, commit], plan=[PLAN[2]])
    assert report.coverage == {
        "membership": "PASS",
        "attempts": "UNKNOWN",
        "commits": "PASS",
        "boundary": "PASS",
    }
    with pytest.raises(AssertionError, match="attempts=UNKNOWN"):
        report.assert_ok(require=tuple(report.coverage))
    assert "request=c attempt=3" in str(report)
    # Different requests may both use attempt 3.
    resume([*EVENTS, Event("d", 3, kind="attempt"), Event("d", 3, 12)]).assert_ok()


def test_incomplete_retry_ids_do_not_invalidate_the_commit_log():
    missing = replace(EVENTS[1], attempt="unknown")
    report = resume([EVENTS[0], missing, EVENTS[2]])
    assert report.coverage == {
        "membership": "FAIL",
        "attempts": "UNKNOWN",
        "commits": "PASS",
        "boundary": "PASS",
    }
    assert "FAIL membership request=b" in str(report)
    assert "unrecorded regeneration" not in str(report)
    # The unknown retry could be attempt 3. A known cancellation still fails.
    uncertain = resume([EVENTS[0], missing, *EVENTS[2:]])
    assert uncertain.status == "UNKNOWN"
    cancelled = resume([missing, Event("c", 1, 12), EVENTS[3]])
    assert "cancelled attempt committed" in str(cancelled)


def test_incomplete_retries_are_scoped_to_their_request():
    log = [Event("b", None, kind="attempt"), EVENTS[0], *EVENTS[2:]]
    report = resume(log)
    assert "FAIL attempts request=c attempt=3" in str(report)
    assert report.coverage["membership"] == "PASS"


def test_unidentified_span_may_fill_a_gap_only_on_a_compatible_attempt():
    unknown = replace(TAIL, attempt="unknown")
    report = versions([PREFIX, unknown])
    assert report.coverage == dict.fromkeys(("intervals", "age", "availability"), "UNKNOWN")
    assert "wrong response length" not in str(report)
    assert versions([PREFIX, replace(unknown, request="s")]).coverage["intervals"] == "FAIL"
    assert versions([PREFIX, replace(TAIL, attempt=2)]).coverage["intervals"] == "FAIL"
    assert versions([PREFIX, replace(TAIL, request=None)]).status == "UNKNOWN"
    # Already matched spans can prove an overlap even if another ID is missing.
    bad = versions([PREFIX, replace(TAIL, start=2), unknown])
    assert bad.coverage["intervals"] == "FAIL" and "overlap" in str(bad)


def test_ready_before_publication_is_impossible_even_without_a_learner_step():
    report = versions([replace(PREFIX, ready=9), TAIL], [replace(USE, step=None)])
    assert report.coverage == {"intervals": "PASS", "age": "UNKNOWN", "availability": "FAIL"}
    assert "ready before version" in str(report)
    assert versions(uses=[replace(USE, step=None)]).coverage["availability"] == "UNKNOWN"


@pytest.mark.parametrize(
    "part", [replace(TAIL, start=None, end=6), replace(TAIL, start=5, end=None)]
)
def test_a_single_known_offset_can_already_prove_overrun(part):
    report = versions([PREFIX, part])
    assert report.coverage["intervals"] == "FAIL"
    assert "token=5" in str(report)


def test_a_cancelled_attempt_id_cannot_identify_a_new_retry():
    old = Event("c", 1, kind="attempt")
    report = resume([old, *EVENTS])
    assert "repeated retry ID" in str(report)
    assert report.coverage["attempts"] == "UNKNOWN"
    assert report.coverage["commits"] == "PASS"


def test_missing_request_does_not_erase_other_retry_or_clock_evidence():
    unknown = replace(EVENTS[1], request=None)
    report = resume([EVENTS[0], unknown, *EVENTS[2:]])
    assert report.coverage["attempts"] == "UNKNOWN"
    assert report.coverage["commits"] == report.coverage["membership"] == "PASS"
    unrelated = resume([EVENTS[0], replace(unknown, attempt=4), *EVENTS[2:]])
    assert "unrecorded regeneration" in str(unrelated)
    report = resume([*EVENTS, Event("unknown", 1, 9)])
    assert report.coverage["boundary"] == "FAIL"
    assert report.coverage["membership"] == "UNKNOWN"


def test_uncertain_spans_can_only_explain_gaps_their_offsets_could_fill():
    first = replace(TAIL, attempt=None, end=4)
    last = replace(TAIL, attempt=None, start=4)
    # Neither single segment could fill [3, 5), even if it belongs to this attempt.
    for piece in (first, last):
        assert versions([PREFIX, piece]).coverage["intervals"] == "FAIL"
    assert versions([last, PREFIX, first]).coverage["intervals"] == "UNKNOWN"
    assert versions([replace(PREFIX, end=2), first, last]).coverage["intervals"] == "FAIL"


def test_a_retained_request_can_still_owe_a_use_after_an_earlier_commit():
    plan = [Work("a", "retained", 1, updates=(9,))]
    resume([Event("a", 1, 11)], plan=plan, reuse=2).assert_ok(
        require=("membership", "attempts", "commits", "boundary")
    )
    # The checkpoint kept this response for a second update, then the restore dropped it.
    lost = resume([], plan=plan, reuse=2)
    assert "FAIL membership request=a" in str(lost) and "missing commit" in str(lost)
    # An optional second use is a committed request, and dropping it is allowed.
    resume([], plan=[replace(plan[0], state="committed")], reuse=2).assert_ok()
    for events, reuse, check in (
        ([Event("a", 1, 11)], 1, "commits"),  # the plan leaves no use to spend
        ([Event("a", 1, 11), Event("a", 1, 12)], 2, "commits"),
        ([Event("a", 2, 11)], 2, "attempts"),
        ([Event("a", 1, 9)], 2, "boundary"),
    ):
        assert resume(events, plan=plan, reuse=reuse).coverage[check] == "FAIL"
    for state in ("regenerate", "discardable"):
        assert resume([], plan=[replace(plan[0], state=state)], reuse=2).status == "UNKNOWN"


def test_a_lost_regeneration_and_two_accepted_retries_are_faults():
    plan = [PLAN[2]]
    lost = resume(EVENTS[:2], plan=plan)
    assert lost.coverage["membership"] == "FAIL" and "request=c" in str(lost)
    both = resume([*EVENTS[:3], Event("c", 2, 11)], plan=plan, reuse=2)
    assert both.coverage["attempts"] == "FAIL"
    assert "multiple attempts committed" in str(both)
    assert both.coverage["membership"] == both.coverage["commits"] == "PASS"


def test_a_span_inside_another_does_not_hide_later_overlaps():
    outer = replace(PREFIX, end=5)
    report = versions([outer, replace(TAIL, start=1, end=2), TAIL])
    faults = [f for f in report.findings if f.status == "FAIL"]
    assert [f.reason for f in faults] == ["overlap", "overlap"]
    assert [f.position.split()[-1] for f in faults] == ["token=1", "token=3"]


def test_a_known_overrun_fails_even_if_another_span_has_no_offsets():
    unknown = replace(TAIL, attempt=None, start=None, end=None)
    report = versions([PREFIX, replace(TAIL, end=6), unknown])
    assert report.coverage["intervals"] == "FAIL"
    assert "wrong response length" in str(report)
