"""A one-unit perturbation reveals the coefficient on every term in a scalar target."""

import math
import random
import struct

import pytest

from rewardcheck import td


def check(**changes):
    batch = {
        "rewards": [[1.0, 2, 3], [4], [5, 6, float("nan")]],
        "lengths": [3, 1, 2],
        "bootstrap": [8, None, 4],
        "allowed": [True, False, True],
        "gamma": 0.5,
        "targets": [3.75, 4, 9],
    }
    return td.check_arrays(**{**batch, **changes})


def test_independent_discount_and_mask_evidence():
    result = check()
    result.assert_ok(require=("target",))
    assert result.discounts == (0.125, 0.5, 0.25)
    assert result.coefficients == (0.125, 0, 0.25)
    assert result.deltas == (0, 0, 0)
    with pytest.raises(AssertionError, match="discount=NOT_CHECKED"):
        result.assert_ok(require=("discount", "bootstrap_coefficient"))
    check(discounts=[0.125, 0.5, 0.25], coefficients=[0.125, 0, 0.25]).assert_ok(
        require=("discount", "bootstrap_coefficient", "target")
    )
    wrong = check(discounts=[0.125, 0.5, 0.125], coefficients=[0.125, 0.5, 0.25])
    assert wrong.coverage == {"discount": "FAIL", "bootstrap_coefficient": "FAIL", "target": "PASS"}
    assert "discount draw=2 expected=0.25 observed=0.125" in str(wrong)
    assert "bootstrap_coefficient draw=1 expected=0 observed=0.5" in str(wrong)


@pytest.mark.parametrize("j", range(3))
def test_reward_intervention(j):
    row = [1, 2, 3]
    row[j] += 1
    result = check(rewards=[row, [4], [5, 6]])
    assert result.deltas == (-(0.5**j), 0, 0)
    assert "FAIL target draw=0" in str(result)
    check(rewards=[row, [4], [5, 6]], targets=[3.75 + 0.5**j, 4, 9]).assert_ok()


def test_bootstrap_intervention():
    result = check(bootstrap=[9, 1, 5])
    assert result.deltas == (-0.125, 0, -0.25)
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["draw=0", "draw=2"]
    check(bootstrap=[9, 1, 5], targets=[3.875, 4, 9.25]).assert_ok()


@pytest.mark.parametrize("gamma", [0, 1])
def test_one_step_and_endpoint_discounts(gamma):
    td.check_arrays(
        rewards=[2.0, 3.0],
        lengths=[1, 1],
        bootstrap=[[4], [None]],
        allowed=[1, 0],
        gamma=gamma,
        targets=[[2 + 4 * gamma], [3.0]],
    ).assert_ok()


@pytest.mark.parametrize(
    "changes",
    [
        {"rewards": [[1], [4], [5, 6]]},
        {"lengths": [True, 1, 2]},
        {"lengths": [0, 1, 2]},
        {"lengths": []},
        {"bootstrap": [None, None, 4]},
        {"gamma": 1.5},
        {"atol": math.inf},
        {"allowed": [0.25, 0, 1]},
        {"targets": [0, 0]},
        {"targets": [[1, 2], [3, 4], [5, 6]]},
        {"targets": None},
    ],
)
def test_missing_or_ambiguous_evidence(changes):
    result = check(**changes)
    assert result.coverage["target"] == "UNKNOWN" and result.next_probe


def test_no_pass_for_shared_target_storage():
    readings = [1, 2]
    result = td.check_arrays(
        rewards=readings, lengths=[1, 1], bootstrap=None, allowed=[0, 0], gamma=1, targets=readings
    )
    assert result.status == "UNKNOWN"


def test_missing_and_nonfinite_inputs_do_not_hide_other_failures():
    result = check(rewards=[[1, math.nan, 3], [4], [5, 6]], targets=[3.75, None, 5])
    assert result.status == "FAIL"
    assert "draw=0 offset=1" in str(result)
    assert "UNKNOWN target draw=1" in str(result)
    assert "FAIL target draw=2 expected=9 observed=5" in str(result)


def test_bad_row_does_not_hide_other_rows_or_an_invalid_target():
    report = check(
        bootstrap=[[None], [None], [4]],
        targets=[[math.inf], [4, 5], [8]],
        coefficients=[[0.125], [0.5], [0.25]],
    )
    assert "FAIL target draw=0" in str(report)
    assert "UNKNOWN target draw=1" in str(report)
    assert "FAIL target draw=2 expected=9 observed=8" in str(report)
    assert "FAIL bootstrap_coefficient draw=1" in str(report)


def test_discount_does_not_need_a_boundary_or_value():
    result = check(allowed=None, bootstrap=None, discounts=[0.125, 0.5, 0.25])
    assert result.coverage["discount"] == "PASS"
    assert result.coverage["target"] == "UNKNOWN"
    assert result.deltas == (None, None, None)


@pytest.mark.parametrize(
    "changes",
    [
        {"allowed": None},
        {"gamma": None},
        {"rtol": -1},
        {"lengths": [2, 1, 2]},  # incomplete first row
    ],
)
def test_missing_inputs_cannot_hide_an_active_nonfinite_reward(changes):
    kwargs = {"lengths": [1, 1, 2], "rewards": [[math.nan], [4], [5, 6, math.nan]]}
    result = check(**{**kwargs, **changes})
    assert result.coverage["target"] == "FAIL"
    assert "FAIL target draw=0 offset=0 reward is not finite" in str(result)
    assert "draw=2 offset=2" not in str(result)  # padding
    assert result.deltas[0] is None


def test_invalid_gamma_does_not_hide_nonfinite_measurements():
    result = check(gamma=None, targets=[3, math.inf, 9], discounts=[math.nan, 0.5, 0.25])
    assert "FAIL target draw=1" in str(result)
    assert "FAIL discount draw=0" in str(result)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def trained(scale, size, draws=200, gamma=0.99):
    """Targets as a float32 trainer computes them, rounding after every operation."""
    rng = random.Random(size)
    rewards, values, targets = [], [], []
    for _ in range(draws):
        row = [f32(rng.gauss(0, scale / 20)) for _ in range(size)]
        value = f32(rng.gauss(scale, scale / 10))
        total, discount = 0.0, 1.0
        for reward in row:
            total = f32(total + f32(discount * reward))
            discount = f32(discount * f32(gamma))
        rewards.append(row)
        values.append(value)
        targets.append(f32(total + f32(discount * value)))
    return {
        "rewards": rewards,
        "lengths": [size] * draws,
        "bootstrap": values,
        "allowed": [True] * draws,
        "gamma": gamma,
        "targets": targets,
    }


@pytest.mark.parametrize("size", [1, 3, 10])
def test_float32_rounding_on_large_targets_is_not_a_mismatch(size):
    batch = trained(500, size)
    td.check_arrays(**batch).assert_ok(require=("target",))
    # The previous fixed limit is still available, and rejects the same healthy batch.
    assert td.check_arrays(**batch, atol=1e-5).status == "FAIL"
    assert td.check_arrays(**batch, rtol=0.0).status == "FAIL"
    td.check_arrays(**batch, rtol=1e-6).assert_ok()
    for scale in (5_000, 500_000):
        report = td.check_arrays(**trained(scale, size))
        assert not any(f.status == "FAIL" for f in report.findings), report


@pytest.mark.parametrize("size", [1, 3])
def test_small_mistakes_on_large_targets_are_still_found(size):
    batch = trained(500, size)
    batch["targets"][7] += 0.002
    report = td.check_arrays(**batch)
    assert [f.position for f in report.findings if f.status == "FAIL"] == ["draw=7"]
    # The wrong power of gamma, one of the smallest realistic mistakes.
    wrong = trained(500, size, gamma=0.9901)
    assert td.check_arrays(**{**wrong, "gamma": 0.99}).status == "FAIL"


def test_a_gap_between_the_cap_and_float32_rounding_is_inconclusive():
    def gap(delta):
        return td.check_arrays(
            rewards=[0.0],
            lengths=[1],
            bootstrap=[1e6],
            allowed=[True],
            gamma=1.0,
            targets=[1e6 + delta],
        )

    assert gap(0.0005).ok
    report = gap(0.1)
    assert report.status == "UNKNOWN" and "float32 rounding" in str(report)
    with pytest.raises(AssertionError, match="target=UNKNOWN"):
        report.assert_ok(require=("target",))
    assert gap(1.0).status == "FAIL"


class Half:
    dtype = "torch.bfloat16"

    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows


def test_half_precision_records():
    values = [97.5, 3.296875]  # exact in bfloat16
    wide = [1.1 + 0.99 * v for v in values]

    def run(**changes):
        batch = {
            "rewards": [1.1, 1.1],
            "lengths": [1, 1],
            "bootstrap": Half(values),
            "allowed": [True, True],
            "gamma": 0.99,
            "targets": wide,
        }
        return td.check_arrays(**{**batch, **changes})

    run().assert_ok()  # a critic under autocast, with a float32 target
    rounded = run(targets=Half([97.5, 4.375]))
    assert rounded.status == "UNKNOWN" and "bfloat16 is too coarse" in str(rounded)
    assert run(targets=[wide[0] + 0.3, wide[1]]).status == "UNKNOWN"
    # Clear contradictions and nonfinite values are visible at any precision.
    for targets in (Half([197.5, 4.375]), [wide[0] + 30, wide[1]], Half([97.5, math.inf])):
        assert run(targets=targets).status == "FAIL"
    assert run(bootstrap=Half([math.nan, 3.296875])).status == "FAIL"
    # The bootstrap is masked, so its format does not matter.
    run(allowed=[False, False], targets=[1.1, 1.1]).assert_ok()
    coarse = run(discounts=Half([0.98828125, 0.98828125]))
    assert coarse.coverage["discount"] == "UNKNOWN" and coarse.coverage["target"] == "PASS"
