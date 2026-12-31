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


def test_mutable_probability_rows_cannot_double_as_rules():
    rule = [1, 0]
    args = {"ids": [1], "chosen": [0], "allowed": [rule], "applied_mask": [[1, 0]]}
    report = support.check_arrays(**args, probabilities=[rule])
    assert report.coverage == {
        "chosen_legal": "PASS",
        "mask_match": "PASS",
        "forbidden_mass": "UNKNOWN",
    }
    with pytest.raises(AssertionError, match="forbidden_mass=UNKNOWN"):
        report.assert_ok(require=("forbidden_mass",))
    support.check_arrays(**args, probabilities=[[1, 0]]).assert_ok(require=report.coverage.keys())


def test_partial_masks_and_probabilities_preserve_decisive_cells():
    report = support.check_arrays(
        ids=[3],
        chosen=[1],
        allowed=[[1, 0, None]],
        applied_mask=[[None, 1, 0]],
        probabilities=[[None, 0.1, 0]],
    )
    assert [(f.check, f.position) for f in report.findings if f.status == "FAIL"] == [
        ("chosen_legal", "id=3 action=1"),
        ("mask_match", "id=3 action=1"),
        ("forbidden_mass", "id=3"),
    ]
    assert all(status == "FAIL" for status in report.coverage.values())


def test_a_partial_rule_cannot_establish_whether_fallback_applied():
    args = {"ids": [0], "chosen": [0], "allowed": [[0, None]], "fallback": {0: 0}}
    report = support.check_arrays(**args, applied_mask=[[1, 0]], probabilities=[[1, 0]])
    assert set(report.coverage.values()) == {"UNKNOWN"}
    # When only the fallback bit is missing, that action is legal either way.
    args["fallback"] = {0: 1}
    report = support.check_arrays(**args, applied_mask=[[0, 0]])
    assert report.coverage["chosen_legal"] == report.coverage["mask_match"] == "FAIL"


@pytest.mark.parametrize("mask", [[0, None], [None, float("nan")]])
def test_partial_applied_mask_still_reports_a_known_error(mask):
    report = support.check_arrays(ids=[0], chosen=[0], allowed=[[1, 0]], applied_mask=[mask])
    assert report.coverage["mask_match"] == "FAIL"


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.01, 1.01])
def test_invalid_probability_is_visible_even_with_a_missing_cell_and_ambiguous_id(invalid):
    report = support.check_arrays(
        ids=[1, 1],
        chosen=[0, 1],
        allowed=[[1, 0], [0, 1]],
        probabilities=[[None, invalid], [0, 1]],
    )
    assert report.coverage["chosen_legal"] == "UNKNOWN"
    assert report.coverage["forbidden_mass"] == "FAIL"
    assert "row=0 id=1 action=1" in str(report)


@pytest.mark.parametrize(
    ("row", "status"),
    [([0.5, 0.5, None], "UNKNOWN"), ([0.7, 0.4, None], "FAIL"), ([None, None, 0.1], "FAIL")],
)
def test_known_probabilities_give_lower_bounds_when_other_cells_are_missing(row, status):
    report = support.check_arrays(ids=[1], chosen=[0], allowed=[[1, 1, 0]], probabilities=[row])
    assert report.coverage["forbidden_mass"] == status


@pytest.mark.sb3
def test_overlapping_tensor_views_block_only_the_affected_checks():
    import torch

    packed = torch.tensor([[1, 0, 0, 1, 0, 0]])
    rule = packed[:, :2]
    args = {"ids": [0], "allowed": rule, "chosen": packed[:, 2], "applied_mask": packed[:, 3:5]}
    support.check_arrays(**args, forbidden_mass=packed[:, 5]).assert_ok(
        require=("chosen_legal", "mask_match", "forbidden_mass")
    )
    report = support.check_arrays(**args, probabilities=rule.detach())
    assert report.coverage == {
        "chosen_legal": "PASS",
        "mask_match": "PASS",
        "forbidden_mass": "UNKNOWN",
    }
    report = support.check_arrays(
        ids=[0],
        allowed=rule,
        chosen=rule[:, 1],
        applied_mask=rule.detach(),
        forbidden_mass=rule[:, 1],
    )
    assert set(report.coverage.values()) == {"UNKNOWN"}
    report = support.check_arrays(
        ids=[0], allowed=rule, chosen=rule[:, 0], forbidden_mass=rule[:, 0]
    )
    assert report.coverage["chosen_legal"] == report.coverage["forbidden_mass"] == "FAIL"


@pytest.mark.sb3
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_probability_rounding_tolerance_does_not_relax_forbidden_mass(dtype):
    import torch

    logits = torch.tensor([[0, 0, 0, -torch.inf]])
    probabilities = torch.distributions.Categorical(logits=logits).probs.to(getattr(torch, dtype))
    args = {"ids": [0], "chosen": [0], "allowed": [[1, 1, 1, 0]], "probabilities": probabilities}
    uncertain = support.check_arrays(**args)
    assert uncertain.coverage["forbidden_mass"] == "UNKNOWN"
    assert "rounding could explain" in str(uncertain)
    with pytest.raises(AssertionError):
        uncertain.assert_ok(require=("forbidden_mass",))
    support.check_arrays(**args, sum_atol=0.002).assert_ok(require=("forbidden_mass",))
    probabilities[0, 3] = 2**-12
    assert support.check_arrays(**args).coverage["forbidden_mass"] == "FAIL"
    report = support.check_arrays(**args, sum_atol=0.003)
    assert report.coverage["forbidden_mass"] == "FAIL"
    assert "forbidden mass exceeds tolerance" in str(report)


def test_bad_normalization_and_forbidden_mass_are_both_reported():
    report = support.check_arrays(ids=[0], chosen=[0], allowed=[[1, 0]], probabilities=[[0.5, 0.1]])
    assert [f.reason for f in report.findings if f.status == "FAIL"] == [
        "probabilities must sum to one",
        "forbidden mass exceeds tolerance",
    ]


@pytest.mark.sb3
def test_gross_half_precision_normalization_failure_cannot_hide_behind_rounding():
    import torch

    row = torch.tensor([0.25, 0.25], dtype=torch.float16)
    report = support.check_arrays(ids=[0], chosen=[0], allowed=[[1, 1]], probabilities=[row])
    assert report.coverage["forbidden_mass"] == "FAIL"


@pytest.mark.sb3
def test_array_data_is_not_an_independent_sampler_mask():
    import numpy as np

    rules = np.array([[1, 0]], dtype=np.int32)
    args = {"ids": [0], "chosen": [0], "allowed": rules}
    for mask in (rules.data, rules.data.toreadonly()):
        report = support.check_arrays(**args, applied_mask=mask)
        assert report.coverage["chosen_legal"] == "PASS"
        assert report.coverage["mask_match"] == "UNKNOWN"
    support.check_arrays(**args, applied_mask=rules.copy().data).assert_ok(require=("mask_match",))
    conflict = support.check_arrays(**args, applied_mask=rules[:, ::-1].data)
    assert conflict.coverage["mask_match"] == "FAIL"


@pytest.mark.sb3
def test_unsupported_buffer_formats_cannot_certify_sampler_evidence():
    import numpy as np

    rules = np.array([[1, 0]], dtype=np.float16)
    report = support.check_arrays(
        ids=[0], chosen=[0], allowed=rules, applied_mask=rules.data, probabilities=rules.data
    )
    assert report.coverage == {
        "chosen_legal": "PASS",
        "mask_match": "UNKNOWN",
        "forbidden_mass": "UNKNOWN",
    }


@pytest.mark.sb3
def test_fallback_accepts_numpy_action_indices_but_never_coerces_invalid_ones():
    import numpy as np

    action = np.argmax([0.1, 0.9])
    args = {"ids": [2], "chosen": [action], "allowed": [[0, 0]]}
    support.check_arrays(
        **args, fallback={2: action}, applied_mask=[[0, 1]], probabilities=[[0, 1]]
    ).assert_ok(require=("chosen_legal", "mask_match", "forbidden_mass"))
    for invalid in (np.bool_(True), np.float32(1), np.int64(-1), np.uint64(2)):
        report = support.check_arrays(**args, fallback={2: invalid})
        assert report.coverage["chosen_legal"] == "FAIL"


@pytest.mark.sb3
def test_scalar_lists_retain_precision_and_still_expose_forbidden_mass():
    import numpy as np
    import torch

    thirds = np.full(3, 1 / 3, dtype=np.float16)
    bf16 = torch.full((3,), 1 / 3, dtype=torch.bfloat16)
    rows = [list(thirds), tuple(bf16), [thirds[0], bf16[1], 1 / 3]]
    for row in rows:
        args = {"ids": [0], "chosen": [0], "probabilities": [row]}
        report = support.check_arrays(**args, allowed=[[1, 1, 1]])
        assert report.coverage["forbidden_mass"] == "UNKNOWN"
        assert "rounding could explain" in str(report)
        leak = support.check_arrays(**args, allowed=[[1, 1, 0]])
        assert leak.coverage["forbidden_mass"] == "FAIL"
        assert "forbidden mass exceeds tolerance" in str(leak)


@pytest.mark.sb3
def test_only_rounded_cells_contribute_to_normalization_uncertainty():
    import numpy as np

    args = {"ids": [0], "chosen": [0], "allowed": [[1, 1]]}
    # FP16 at 0.25 allows a deficit of 2**-13. A plain float gets no FP16 allowance.
    for other, status in [(0.7499, "UNKNOWN"), (0.7498, "FAIL")]:
        report = support.check_arrays(**args, probabilities=[(np.float16(0.25), other)])
        assert report.coverage["forbidden_mass"] == status
