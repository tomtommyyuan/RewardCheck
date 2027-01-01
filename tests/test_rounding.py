"""A tolerance may follow rounding, but it may not grow into a way to miss real errors."""

import math

import pytest

from rewardcheck._arrays import _logged
from rewardcheck._rounding import CAP, Noise, recorded, rounding, settle, total
from rewardcheck.gae import ATOL

EXACT = Noise()


class Stored:
    def __init__(self, value, dtype):
        self.value, self.dtype = value, dtype

    def tolist(self):
        return self.value


def half(value, dtype="torch.bfloat16"):
    return _logged(Stored(value, dtype))


def test_default_limit_follows_rounding_and_then_stops():
    def status(gap, size):
        return settle(0.0, gap, rounding(size), None)[0]

    assert status(0.9 * ATOL, 1) == "PASS" and status(1.1 * ATOL, 1) == "FAIL"
    # Four operations on 500 may lose 2.4e-4. The same gap on small numbers is an error.
    assert status(2e-4, 4 * 500) == "PASS" and status(3e-4, 4 * 500) == "FAIL"
    assert status(2e-4, 4 * 5) == "FAIL"
    # On 50,000 rounding reaches 0.024. Past the cap that is a reason to doubt, not to pass.
    for gap, expected in ((0.9 * CAP, "PASS"), (1.1 * CAP, "UNKNOWN"), (0.03, "FAIL")):
        assert status(gap, 4 * 50_000) == expected
    assert status(1.0, math.inf) == "UNKNOWN"


@pytest.mark.parametrize("atol", [0.0, 1e-7, 1e-5, 0.5])
def test_an_explicit_limit_is_final_at_any_magnitude(atol):
    for size in (1, 1e9):
        assert settle(0.0, atol, rounding(size), atol)[0] == "PASS"
        assert settle(0.0, 1.01 * atol + 1e-9, rounding(size), atol)[0] == "FAIL"


@pytest.mark.parametrize(("dtype", "spacing"), [("torch.bfloat16", 2**-7), ("float16", 2**-10)])
def test_a_half_precision_result_cannot_show_agreement_but_can_show_a_contradiction(dtype, spacing):
    result = half(4.5, dtype)
    status, reason = settle(4.5, result, EXACT, None)
    assert status == "UNKNOWN" and recorded(result) in reason
    assert settle(4.5 + 4 * spacing, result, EXACT, None)[0] == "UNKNOWN"
    assert settle(4.5 + 6 * spacing, result, EXACT, None)[0] == "FAIL"
    # A strict limit does not make the record finer. A loose one covers its rounding.
    assert settle(4.5, result, EXACT, 1e-5)[0] == "UNKNOWN"
    assert settle(4.5, result, EXACT, 0.1)[0] == "PASS"
    assert settle(0.0, half(0.0, dtype), EXACT, None)[0] == "PASS"


def test_half_precision_inputs_can_reproduce_a_wider_result():
    noise = rounding(3 * 100.0, recorded(half(100.0)))
    assert settle(100.0, 100.0, noise, None)[0] == "PASS"
    status, reason = settle(100.0, 101.0, noise, None)
    assert status == "UNKNOWN" and "bfloat16 rounding" in reason
    assert settle(100.0, 101.0, noise, 1e-5)[0] == "UNKNOWN"
    assert settle(100.0, 104.0, noise, None)[0] == "FAIL"


def test_the_coarsest_format_wins_and_parts_add_up():
    mixed = [half(1.0, "float16"), half(1.0), 1.0]
    assert recorded(*mixed) == recorded(*mixed[::-1]) == "bfloat16"
    assert recorded(1.0, 2) == "" and recorded() == ""
    both = total(rounding(8), rounding(8, "float16"), Noise(0.0, 1.0))
    assert both == Noise(2 * 8 * 2.0**-23, 8 * 2.0**-23 + 8 * 2.0**-10 + 1.0, "float16")
