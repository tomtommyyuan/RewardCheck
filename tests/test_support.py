import pytest

from rewardcheck import support


def test_swapped_sampler_rows_can_hide_behind_legal_actions():
    ids = [("request-b", 0), ("request-a", 0)]
    legal = [[True, False], [False, True]]
    report = support.check_arrays(
        ids=ids,
        chosen=[0, 1],
        allowed=legal,
        applied_mask=[[0, 1], [1, 0]],
        probabilities=[[0.25, 0.75], [0.75, 0.25]],
    )
    assert report.coverage == {
        "chosen_legal": "PASS",
        "mask_match": "FAIL",
        "forbidden_mass": "FAIL",
    }
    assert [(f.check, f.position) for f in report.findings if f.status == "FAIL"] == [
        ("mask_match", "id=('request-b', 0) action=0"),
        ("forbidden_mass", "id=('request-b', 0)"),
        ("mask_match", "id=('request-a', 0) action=0"),
        ("forbidden_mass", "id=('request-a', 0)"),
    ]
    support.check_arrays(
        ids=ids[::-1],
        chosen=[1, 0],
        allowed=legal[::-1],
        applied_mask=[[0, 1], [1, 0]],
        probabilities=[[0, 1], [1, 0]],
    ).assert_ok(require=report.coverage.keys())


def test_empty_rule_needs_an_explicit_fallback():
    args = {"ids": ["episode"], "chosen": [1], "allowed": [[0, 0]]}
    failure = support.check_arrays(**args)
    assert failure.coverage["chosen_legal"] == "FAIL"
    assert "all actions are disabled" in str(failure)
    support.check_arrays(
        **args, fallback={"episode": 1}, applied_mask=[[0, 1]], probabilities=[[0, 1]]
    ).assert_ok(require=("chosen_legal", "mask_match", "forbidden_mass"))
    assert support.check_arrays(**args, fallback={"episode": 0}).status == "FAIL"


def test_missing_and_aliased_capture_block_required_coverage():
    allowed = [[1, 0]]
    args = {"ids": [1], "chosen": [0], "allowed": allowed}
    report = support.check_arrays(**args)
    report.assert_ok()
    assert report.coverage["mask_match"] == report.coverage["forbidden_mass"] == "NOT_CHECKED"
    with pytest.raises(AssertionError, match="mask_match=NOT_CHECKED"):
        report.assert_ok(require=("mask_match",))
    report = support.check_arrays(**args, applied_mask=allowed, probabilities=[None])
    assert report.coverage == {
        "chosen_legal": "PASS",
        "mask_match": "UNKNOWN",
        "forbidden_mass": "UNKNOWN",
    }


def test_bad_ids_do_not_hide_an_independent_action_failure():
    report = support.check_arrays(ids=[3, 3, 4], chosen=[0, 0, 1], allowed=[[1, 0]] * 3)
    assert report.status == "FAIL"
    assert any(f.position == "id=4 action=1" for f in report.findings if f.status == "FAIL")


@pytest.mark.parametrize("row", [[1, 0.1], [1.1, -0.1], [float("nan"), 0]])
def test_invalid_sampling_distribution_fails_even_for_legal_chosen_action(row):
    report = support.check_arrays(ids=[1], chosen=[0], allowed=[[1, 0]], probabilities=[row])
    assert report.coverage["forbidden_mass"] == "FAIL"


def test_precomputed_forbidden_mass_honors_declared_tolerance():
    args = {"ids": [1], "chosen": [0], "allowed": [[1, 0]], "forbidden_mass": [1e-7]}
    assert support.check_arrays(**args).coverage["forbidden_mass"] == "FAIL"
    support.check_arrays(**args, atol=1e-7).assert_ok(require=("forbidden_mass",))
