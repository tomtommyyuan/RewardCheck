import pytest

from rewardcheck._runner import Unsupported
from rewardcheck.trl import _capture, _record

pytestmark = pytest.mark.trl


def test_separate_columns():
    groups = {"题目\n": [" 1", "01"], "A": [" 1", "2\n"]}

    def primary(prompts, completions, **kwargs):
        assert set(prompts) == set(groups)
        return [None if c == " 1" else 2 for c in completions]

    def metric(completions, **kwargs):
        return [0 for _ in completions]

    cap = _capture(groups, primary, "none", metric)
    assert set(dict(cap.primary)) == {(p, a) for p, aa in groups.items() for a in aa}
    assert dict(cap.monitor) == dict.fromkeys(dict(cap.primary), 0)
    assert dict(cap.advantages) == {key: (1 if x else -1) for key, x in cap.primary}
    assert dict(cap.primary)["A", " 1"] is None


def test_calls_are_one_to_one():
    fn = _record(lambda **kw: [0, 1], [], {("p", "a"), ("p", "b")}, "metric")
    with pytest.raises(Unsupported):
        fn(["p"], ["a"])
    assert fn(["p", "p"], ["b", "a"]) == [0, 1]
    with pytest.raises(RuntimeError):
        fn(["p", "p"], ["a", "b"])


@pytest.mark.parametrize("scores", [[0], [True, 1], [None, float("nan")], [0, 1, 2]])
def test_invalid_column(scores):
    fn = _record(lambda **kw: scores, [], {("p", "a"), ("p", "b")}, "metric")
    with pytest.raises(ValueError):
        fn(["p", "p"], ["a", "b"])
