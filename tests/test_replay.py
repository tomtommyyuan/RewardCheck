"""Faults are injected in the sampled window, before the replay check."""

from dataclasses import replace

import pytest

from rewardcheck import replay, td

EVENTS = [
    replay.Event(0, 0, 10, 0, False, False, [0.1]),
    replay.Event(1, 0, 10, 1, False, False, [0.2]),
    replay.Event(2, 0, 10, 2, False, True, [0.3]),
    replay.Event(3, 0, 11, 0, True, False, [1.1]),
    replay.Event(4, 1, 10, 1, True, False, [2.1]),
]


def test_reordered_draws_and_repeated_starts_are_counted():
    draws = [
        replay.Draw([3], [1.1]),
        replay.Draw([0, 1, 2], [0.3]),
        replay.Draw([1, 2], [0.3]),
        replay.Draw([0, 1, 2], [0.3]),
    ]
    result = replay.check_windows(EVENTS[::-1], draws, n_steps=3, expected_starts=[0, 0, 1, 3])
    result.assert_ok(require=("continuity", "boundary", "successor", "counts"))
    assert dict(result.counts) == {0: 2, 1: 1, 3: 1}
    result = replay.check_windows(EVENTS, draws, n_steps=3, expected_starts=[0, 1, 3])
    assert result.coverage["counts"] == "FAIL"
    assert "id=0 expected=1 observed=2" in str(result)


def test_timeout_uses_the_final_frame_even_when_wrong_state_makes_a_consistent_target():
    def check(events, frame):
        return replay.check_windows(events, [replay.Draw([1, 2], frame)], n_steps=3)

    reset = [1.0]
    result = check(EVENTS, reset)
    assert result.coverage["successor"] == "FAIL"
    assert "draw=0 offset=1 id=2" in str(result)
    assert "expected=0.3 observed=1" in str(result)
    assert result.next_probe
    td.check_arrays(
        rewards=[[1, 1]], lengths=[2], bootstrap=reset, allowed=[True], gamma=0.5, targets=[1.75]
    ).assert_ok(require=("target",))
    for events, frame in (
        ([EVENTS[1], replace(EVENTS[2], successor=None)], reset),
        (EVENTS, None),
        (EVENTS, EVENTS[2].successor),  # aliased mutable storage
    ):
        missing = check(events, frame)
        assert missing.coverage["boundary"] == "PASS"
        with pytest.raises(AssertionError, match="successor=UNKNOWN"):
            missing.assert_ok(require=("successor",))
    fixed = check(EVENTS, [0.3])
    fixed.assert_ok()
    with pytest.raises(AssertionError, match="counts=NOT_CHECKED"):
        fixed.assert_ok(require=("counts",))


@pytest.mark.parametrize(
    "ids,n,check,offset",
    [
        ([0, 2], 3, "continuity", 1),
        ([1, 0], 2, "continuity", 1),
        ([0, 1], 1, "continuity", 1),
        ([0], 3, "boundary", 0),  # stopped too soon
        ([0, 4], 2, "boundary", 1),  # different environment
        ([2, 3], 3, "boundary", 1),  # continued after timeout
        ([3, 0], 2, "boundary", 1),  # continued after termination
    ],
)
def test_window_fails_even_without_the_actual_successor(ids, n, check, offset):
    result = replay.check_windows(EVENTS, [replay.Draw(ids)], n_steps=n)
    assert result.coverage[check] == "FAIL"
    assert f"draw=0 offset={offset} id={ids[offset]}" in str(result)
    assert result.coverage["successor"] == "UNKNOWN"


def test_flags_and_episode_identity_are_independent_checks():
    changed = replace(EVENTS[1], truncated=True)
    result = replay.check_windows([changed, EVENTS[2]], [replay.Draw([1, 2], [0.3])], n_steps=2)
    assert result.coverage["boundary"] == "FAIL"
    assert result.coverage["successor"] == result.coverage["continuity"] == "PASS"


@pytest.mark.parametrize(
    "events,draws,n",
    [
        (EVENTS, [], 1),
        (EVENTS, [replay.Draw([])], 1),
        (EVENTS, [replay.Draw([0], [0.1])], False),
        (EVENTS, [replay.Draw([9], [0.1])], 1),
        (EVENTS + [EVENTS[0]], [replay.Draw([0], [0.1])], 1),
        ([replace(EVENTS[0], truncated=None)], [replay.Draw([0], [0.1])], 1),
        (EVENTS, [replay.Draw([True], [0.2])], 1),
    ],
)
def test_incomplete_or_ambiguous_evidence(events, draws, n):
    result = replay.check_windows(events, draws, n_steps=n)
    assert result.status == "UNKNOWN" and result.next_probe


def test_missing_events_do_not_erase_a_known_failure():
    result = replay.check_windows(EVENTS, [replay.Draw([9]), replay.Draw([0], [2.0])], n_steps=1)
    assert result.status == "FAIL"
    assert "draw=1 offset=0 id=0" in str(result)


def test_tuple_id_and_dictionary_frame():
    key = (3, 0, 10, 2)
    event = replace(EVENTS[2], id=key, successor={"sensor": [1, 3]})
    result = replay.check_windows([event], [replay.Draw([key], {"sensor": [1, 4]})], n_steps=1)
    assert "draw=0 offset=0 worker=3 env=0 episode=10 t=2 field=sensor[1]" in str(result)
    assert result.coverage["successor"] == "FAIL"


def test_missing_horizon_cannot_establish_whether_the_draw_ended_early():
    result = replay.check_windows(EVENTS, [replay.Draw([0], [0.1])], n_steps=None)
    assert result.coverage["boundary"] == "UNKNOWN"
    assert result.coverage["successor"] == "PASS"


def test_missing_draw_log_differs_from_an_empty_batch():
    missing = replay.check_windows(EVENTS, None, n_steps=1, expected_starts=[0])
    empty = replay.check_windows(EVENTS, [], n_steps=1, expected_starts=[0])
    assert missing.coverage["counts"] == "UNKNOWN"
    assert empty.coverage["counts"] == "FAIL"


def test_local_coordinates_cannot_join_workers_in_one_window():
    first, remote = (1, 0, 10, 0), (2, 0, 10, 1)

    def check(second):
        events = [replace(EVENTS[0], id=first), replace(EVENTS[1], id=second)]
        draws = [replay.Draw([first, second], [0.2])]
        return replay.check_windows(events, draws, n_steps=2, expected_starts=[first])

    result = check(remote)
    assert result.coverage["boundary"] == "FAIL"
    assert "draw=0 offset=1 worker=2" in str(result)
    with pytest.raises(AssertionError, match="boundary=FAIL"):
        result.assert_ok(require=("boundary",))
    check((1, 0, 10, 1)).assert_ok(require=("continuity", "boundary", "successor", "counts"))
    assert check(1).coverage["boundary"] == "UNKNOWN"  # worker missing on the second ID


@pytest.mark.parametrize(
    "field,check", [("env", "boundary"), ("episode", "boundary"), ("step", "continuity")]
)
def test_composite_id_must_agree_with_event(field, check):
    key = (3, 0, 10, 0)
    event = replace(EVENTS[0], id=key, **{field: 7})
    result = replay.check_windows([event], [replay.Draw([key], [0.1])], n_steps=1)
    assert result.coverage[check] == "FAIL"
    assert "draw=0 offset=0" in str(result)
    assert "observed=7" in str(result)


@pytest.mark.parametrize(
    "changes,failed,missing",
    [
        ({"env": 1, "step": None}, "boundary", "continuity"),
        ({"episode": 11, "env": None}, "boundary", "boundary"),
        ({"step": 2, "episode": None}, "continuity", "boundary"),
    ],
)
def test_missing_coordinate_cannot_hide_a_contradiction(changes, failed, missing):
    events = [EVENTS[0], replace(EVENTS[1], **changes)]
    result = replay.check_windows(events, [replay.Draw([0, 1], [0.2])], n_steps=2)
    assert result.coverage[failed] == "FAIL"
    assert f"FAIL {failed} draw=0 offset=1" in str(result)
    assert f"UNKNOWN {missing} draw=0 offset=1" in str(result)


def test_reused_frame_mapping_is_not_an_independent_snapshot():
    frame = {"obs": (1, 2)}
    event = replace(EVENTS[2], successor=frame)
    snapshot = replace(event, successor=frame.copy())

    def check(source):
        return replay.check_windows([source], [replay.Draw([2], frame)], n_steps=1)

    check(snapshot).assert_ok(require=("successor",))
    frame["obs"] = (10, 20)
    with pytest.raises(AssertionError, match="successor=UNKNOWN"):
        check(event).assert_ok(require=("successor",))
    assert check(snapshot).coverage["successor"] == "FAIL"


def test_tuple_ids_expose_cross_worker_draw_even_without_an_event_log():
    keys = [(1, 0, 10, 0), (2, 0, 10, 1)]
    result = replay.check_windows(None, [replay.Draw(keys)], n_steps=2)
    assert result.coverage["boundary"] == "FAIL"
    assert result.coverage["successor"] == "UNKNOWN"
    assert "changed worker" in str(result)


OPEN = [replay.Event(i, 0, 4, i, False, False, [float(i)]) for i in range(4)]


@pytest.mark.parametrize(
    ("ids", "newest", "expected"),
    [
        ([2, 3], None, "UNKNOWN"),  # the write head or a premature stop
        ([2, 3], [3], "PASS"),
        ([3], [3], "PASS"),
        ([2, 3], [2], "FAIL"),  # the buffer ended elsewhere
        ([2, 3], [], "FAIL"),
        ([2, 3], [None], "UNKNOWN"),
        ([0, 1], None, "FAIL"),  # the log shows a next step
        ([0, 1], [3], "FAIL"),
        ([0, 1], [None], "FAIL"),
        ([0, 1], [1], "PASS"),  # the log continued after sampling
        ([1, 2, 3], None, "PASS"),
    ],
)
def test_a_window_may_stop_short_only_at_the_newest_stored_step(ids, newest, expected):
    draws = [replay.Draw(ids, [float(ids[-1])])]
    report = replay.check_windows(OPEN, draws, n_steps=3, newest_ids=newest)
    assert report.coverage["boundary"] == expected
    assert report.coverage["continuity"] == report.coverage["successor"] == "PASS"
    if expected == "UNKNOWN":
        assert "newest_ids" in str(report) and "newest stored step" in report.next_probe


def test_the_next_step_must_belong_to_the_same_worker_environment_and_episode():
    def report(following, newest=None):
        events = [replace(OPEN[0], id=(1, 0, 4, 0)), following]
        draws = [replay.Draw([(1, 0, 4, 0)], [0.0])]
        return replay.check_windows(events, draws, n_steps=2, newest_ids=newest)

    step = replace(OPEN[1], id=(1, 0, 4, 1))
    assert report(step).coverage["boundary"] == "FAIL"
    for other in (
        replace(step, id=(2, 0, 4, 1)),
        replace(step, id=(1, 1, 4, 1), env=1),
        replace(step, id=(1, 0, 5, 1), episode=5),
        replace(step, id=(1, 0, 4, 2), step=2),
        replace(step, step=None),
    ):
        assert report(other).coverage["boundary"] == "UNKNOWN"
    report(replace(step, id=(2, 0, 4, 1)), newest=[(1, 0, 4, 0)]).assert_ok()


@pytest.mark.parametrize("changes", [{"step": None}, {"env": [0]}, {"episode": "4"}])
def test_unreadable_coordinates_leave_a_short_window_open(changes):
    broken = replace(OPEN[0], **changes)
    for events, key in (([broken, OPEN[1]], 0), ([broken, OPEN[3]], 3)):
        report = replay.check_windows(events, [replay.Draw([key], [float(key)])], n_steps=2)
        assert report.coverage["boundary"] == "UNKNOWN"
        assert "newest stored step" in str(report)
