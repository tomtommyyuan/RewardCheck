"""Independent probe scores, the trainer's loss inputs and the cache can disagree separately."""

import math
import random
import struct
from dataclasses import replace

import pytest

from rewardcheck import reference
from rewardcheck.reference import Probe, Score

CHOSEN = Probe((9, 8, 7), (0, 1, 2), (False, True, True), "chat", "raw", "v0", 42, "chosen")
REJECTED = replace(CHOSEN, tokens=(9, 6), positions=(0, 1), mask=(False, True), side="rejected")
PROBES = {2: CHOSEN, 7: REJECTED}


def scores(source, chosen=(0, -1, -2), rejected=(0, -4)):
    return {7: Score(REJECTED, rejected, source), 2: Score(CHOSEN, chosen, source)}


def check(observed=None, cached=None, **kwargs):
    return reference.check_scores(
        PROBES,
        scores("original"),
        observed if observed is not None else scores("trainer"),
        cached=cached,
        **kwargs,
    )


def test_same_frozen_probes_after_actor_update_and_cache_reordering():
    cached = scores("cache", -3, -4)
    for stage in ("init", "step 1"):
        observed = scores(stage, (-99, -1, -2))  # masked prompt
        check(observed, cached).assert_ok(require=("reference", "cache"))
    drift = check(scores("step 2", (0, -0.5, -2.5)), cached)
    assert drift.coverage["reference"] == "FAIL"  # unchanged total hides two errors
    assert drift.coverage["cache"] == "PASS"
    failure = next(f for f in drift.findings if f.status == "FAIL")
    assert failure.position == "probe=2 pair=42 side=chosen token=1"
    assert (failure.expected, failure.observed) == (-1, -0.5)
    assert drift.next_probe
    check(cached=cached).assert_ok()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tokens", (1, 2, 3)),
        ("positions", (1, 2, 3)),
        ("mask", (False, False, True)),
        ("template", "other template"),
        ("config", "different temperature"),
        ("version", "v1"),
        ("pair_id", 100),
        ("side", "rejected"),
    ],
)
def test_stale_binding_fails_even_with_equal_scores(field, value):
    row = replace(CHOSEN, **{field: value})
    cached = {**scores("cache"), 2: Score(row, -3, "cache")}
    report = check(cached=cached)
    assert report.coverage["reference"] == "PASS"
    assert report.coverage["cache"] == "FAIL"
    assert "probe=2 pair=42 side=chosen" in str(report)
    assert field in str(report)


def test_swapped_cache_rows_and_swapped_completion_values():
    cache = scores("cache")
    swapped = check(cached={2: cache[7], 7: cache[2]})
    assert swapped.status == "FAIL"
    assert "side" in str(swapped)
    corrupt = check(cached=scores("cache", -4, -3))
    assert corrupt.coverage["cache"] == "FAIL"
    assert "expected=-3 observed=-4" in str(corrupt)


def test_missing_cache_is_optional_but_incomplete_capture_blocks_ci():
    clean = check()
    clean.assert_ok(require=("reference",))
    with pytest.raises(AssertionError, match="cache=NOT_CHECKED"):
        clean.assert_ok(require=("cache",))
    assert check(cached={}).coverage["cache"] == "UNKNOWN"
    partial = check(observed={7: Score(REJECTED, -7, "trainer")})
    assert partial.status == "FAIL"
    assert "probe=2" in str(partial) and "probe=7" in str(partial)


def test_copies_of_one_cache_do_not_certify_the_reference():
    cache = scores("disk")
    report = reference.check_scores(PROBES, cache, scores("disk"), cached=cache)
    assert report.coverage["reference"] == "UNKNOWN"
    assert reference.check_scores(PROBES, None, cache).status == "UNKNOWN"
    data = [0, -1, -2]
    shared = reference.check_scores(PROBES, scores("base", data), scores("trainer", data))
    assert shared.status == "UNKNOWN"
    stale = {**cache, 7: replace(cache[7], probe=replace(REJECTED, version="old"))}
    assert reference.check_scores(PROBES, None, cache, cached=stale).coverage["cache"] == "FAIL"


def test_cache_write_needs_a_snapshot_even_if_the_lookup_is_now_correct():
    live = [0, -1, -7]
    snapshot = scores("cache", live.copy())
    aliased = scores("cache", live)
    live[2] = -2
    read = scores("cache", live)
    report = check(read, aliased)
    assert report.coverage["reference"] == "PASS"
    assert report.coverage["cache"] == report.coverage["cache_read"] == "UNKNOWN"
    with pytest.raises(AssertionError, match="cache_read=UNKNOWN"):
        report.assert_ok(require=("cache_read",))
    report = check(read, snapshot)
    assert report.coverage["reference"] == "PASS"
    assert report.coverage["cache"] == report.coverage["cache_read"] == "FAIL"
    check(read, scores("cache", live.copy())).assert_ok(require=("cache_read",))


@pytest.mark.parametrize("reuse", ["source", "buffer"])
@pytest.mark.parametrize("stage", ["read", "write"])
def test_baseline_must_be_independent_across_probe_ids(reuse, stage):
    # Repeat one probe. Each individual comparison uses different tags and buffers.
    probes = {0: CHOSEN, 1: CHOSEN}
    expected = {i: Score(CHOSEN, [0, -1, -2], f"capture-{i}") for i in probes}
    clean = {i: Score(CHOSEN, [0, -1, -2], "cache") for i in probes}
    crossed = {i: Score(CHOSEN, [0, -1, -2], "cache") for i in probes}
    other = expected[1]
    if reuse == "source":
        crossed[0] = replace(crossed[0], source=other.source)
    else:
        crossed[0] = replace(crossed[0], logprobs=other.logprobs)
    observed, cached = (crossed, clean) if stage == "read" else (clean, crossed)
    report = reference.check_scores(probes, expected, observed, cached=cached)
    assert report.coverage["reference"] == "UNKNOWN"
    assert report.coverage["cache"] == ("UNKNOWN" if stage == "write" else "PASS")
    assert report.coverage["cache_read"] == "PASS"


def test_stale_write_and_faithful_read_have_separate_verdicts():
    stale = replace(CHOSEN, version="v1")
    cache = {**scores("cache"), 2: Score(stale, -3, "cache")}
    read = {**scores("cache"), 2: Score(stale, [0, -1, -2], "cache")}
    report = check(read, cache)
    assert report.coverage["cache"] == report.coverage["reference"] == "FAIL"
    assert report.coverage["cache_read"] == "PASS"
    read[2] = Score(stale, -4, "cache")
    assert check(read, cache).coverage["cache_read"] == "FAIL"
    assert check(read, {}).coverage["cache_read"] == "UNKNOWN"


def test_known_binding_conflicts_survive_missing_metadata():
    stale = replace(CHOSEN, version="v1", config="")
    read = {**scores("trainer"), 2: Score(stale, -3, "trainer")}
    report = check(read, scores("cache"))
    assert report.coverage["cache"] == "PASS"
    assert report.coverage["reference"] == report.coverage["cache_read"] == "FAIL"
    assert "differs in version" in str(report)
    read[2] = Score(replace(CHOSEN, config=""), -3, "trainer")
    assert check(read).coverage["reference"] == "UNKNOWN"
    read[2] = Score(replace(CHOSEN, version="", side="rejected"), -3, "trainer")
    assert dpo(reference=read).coverage["pairs"] == "FAIL"


@pytest.mark.parametrize("tag", ["", "   ", " Unknown ", "default", "None", "N/A"])
def test_missing_origin_or_version_does_not_certify_the_reference(tag):
    assert check(observed=scores(tag)).coverage["reference"] == "UNKNOWN"
    cached = scores("cache")
    cached[7] = replace(cached[7], probe=replace(REJECTED, version=tag))
    assert check(cached=cached).coverage["cache"] == "UNKNOWN"


@pytest.mark.parametrize("policy", ["periodic", "ema"])
def test_each_snapshot_uses_its_own_independently_scored_version(policy):
    # Binary classifier. Rebuild the reference parameter from saved actor states.
    # Sync every two steps or blend 25% of each new parameter into the reference.
    probes, baseline, read = {}, {}, {}
    stored = {"periodic": (0, 0, -2), "ema": (0, 1, 0.25)}
    weight, version = 0, 0
    for step, actor in enumerate((0, 4, -2)):
        if policy == "ema":
            weight, version = 0.75 * weight + 0.25 * actor, step
        elif step % 2 == 0:
            weight, version = actor, step
        p = Probe((0, 1), (0, 1), (False, True), "plain", "raw", f"v{version}")
        probes[step] = p
        baseline[step] = Score(p, -math.log1p(math.exp(-weight)), "reconstructed")
        prob = 1 / (1 + math.exp(-stored[policy][step]))
        read[step] = Score(p, math.log(prob), "trainer")
    reference.check_scores(probes, baseline, read, policy=policy).assert_ok()
    assert reference.check_scores(probes, baseline, read).status == "FAIL"
    if policy == "ema":
        # Averaging log probabilities is a different rule.
        average = -0.75 * math.log(2) - 0.25 * math.log1p(math.exp(-4))
        read[1] = replace(read[1], logprobs=average)
    else:
        read[2] = read[1]  # missing sync
    assert reference.check_scores(probes, baseline, read, policy=policy).status == "FAIL"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_selected_scores_fail(value):
    assert check(scores("trainer", (0, value, -2))).status == "FAIL"


@pytest.mark.parametrize("value", [(), (0, True, -2), (0, None, -2)])
def test_incomplete_scores_are_unknown(value):
    assert check(scores("trainer", value)).status == "UNKNOWN"


def test_a_missing_token_does_not_hide_another_difference():
    report = check(scores("trainer", (0, None, -1)))
    assert report.status == "FAIL"
    assert "token=2 expected=-2 observed=-1" in str(report)


def test_no_usable_probe_or_invalid_configuration_cannot_pass():
    assert reference.check_scores({}, {}, {}).status == "UNKNOWN"
    masked = replace(CHOSEN, mask=(False,) * 3)
    observed = {2: Score(masked, 0, "trainer")}
    expected = {2: Score(masked, 0, "base")}
    assert reference.check_scores({2: masked}, expected, observed).status == "UNKNOWN"
    assert check(atol=math.inf).status == "UNKNOWN"
    assert check(policy="sampled").status == "UNKNOWN"
    assert check(scores("trainer", -3.001), atol=0.01).ok
    assert check(scores("trainer", -3.001), atol=0.0001).status == "FAIL"


def dpo(**kwargs):
    # Actor gap = -2 - (-5) = 3, reference gap = -3 - (-4) = 1.
    defaults = {
        "probes": PROBES,
        "policy": scores("actor", (-100, -1, -1), (-10, -5)),
        "reference": scores("trainer", -3, -4),
        "margins": {42: 2.0},
        "losses": {42: math.log1p(math.exp(-1))},
        "beta": 0.5,
    }
    return reference.check_dpo(**{**defaults, **kwargs})


def test_dpo_aligns_by_pair_id_and_sums_only_completion_tokens():
    dpo().assert_ok(require=("pairs", "margin", "loss"))
    report = dpo(margins={42: -2}, losses={42: 1.3})
    assert report.coverage["margin"] == report.coverage["loss"] == "FAIL"
    assert "pair=42" in str(report)
    assert dpo(margins=None).coverage["margin"] == "NOT_CHECKED"


def test_dpo_rejects_swapped_labels_even_when_loss_matches():
    actor = scores("actor")
    report = dpo(policy={7: actor[2], 2: actor[7]})
    assert report.coverage["pairs"] == "FAIL"
    assert "pair=42 side=chosen" in str(report)
    assert report.coverage["loss"] == "UNKNOWN"


def test_dpo_missing_duplicate_or_invalid_evidence_cannot_pass():
    assert dpo(probes={2: CHOSEN}).status == "UNKNOWN"
    assert dpo(probes={**PROBES, 3: CHOSEN}).status == "UNKNOWN"
    assert dpo(losses={}).status == "UNKNOWN"
    assert dpo(losses={42: math.nan}).status == "FAIL"
    assert dpo(beta=0).status == "UNKNOWN"


def test_dpo_stable_softplus_for_extreme_margins():
    dpo(policy=scores("actor", -2000, -1), margins={42: -2000}, losses={42: 1000}).assert_ok()
    dpo(policy=scores("actor", -1, -2002), margins={42: 2000}, losses={42: 0}).assert_ok()


def test_inconsistent_cache_read_is_visible_without_a_baseline():
    report = reference.check_scores(PROBES, None, scores("disk", -7), cached=scores("disk"))
    assert report.coverage["reference"] == "UNKNOWN"
    assert report.coverage["cache_read"] == "FAIL"
    assert "probe=2 pair=42 side=chosen expected=-3 observed=-7" in str(report)


def test_mixed_actor_versions_within_one_pair_are_visible():
    actor = scores("actor", -2, -5)
    actor[7] = replace(actor[7], probe=replace(REJECTED, version="v1"))
    report = dpo(policy=actor)
    assert report.coverage["pairs"] == "FAIL"
    assert "mixed versions" in str(report)


def test_score_conversion_exception_is_private(monkeypatch):
    class Broken:
        def tolist(self):
            raise RuntimeError("private data")

    monkeypatch.delenv("REWARDCHECK_DEBUG", raising=False)
    report = check(scores("trainer", Broken()))
    assert report.status == "ERROR"
    assert "private data" not in str(report)


def test_dpo_keeps_separate_pairs_when_rows_are_interleaved():
    c, r = replace(CHOSEN, pair_id=13), replace(REJECTED, pair_id=13)
    inputs = {
        "probes": {1: c, **PROBES, 3: r},
        "policy": {**scores("actor", -2, -5), 3: Score(r, -2, "actor"), 1: Score(c, -4, "actor")},
        "reference": {1: Score(c, -3, "base"), 3: Score(r, -3, "base"), **scores("base")},
        "margins": {13: -2, 42: 2},
    }
    good = {42: math.log1p(math.exp(-1)), 13: math.log1p(math.exp(1))}
    dpo(**inputs, losses=good).assert_ok()
    report = dpo(**inputs, losses={**good, 13: good[42]})
    assert report.status == "FAIL"
    assert "pair=13" in str(report)
    assert "pair=42" not in str(report)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def running_sum(values):
    """The least accurate sum a trainer is likely to use, rounding after every token."""
    out = 0.0
    for x in values:
        out = f32(out + x)
    return out


def completion(rng, count, mean, pair=0, side="chosen"):
    span = tuple(range(count + 1))
    p = Probe(span, span, (False, *[True] * count), "chat", "raw", "v0", pair, side)
    return p, [f32(-rng.expovariate(1 / mean)) for _ in range(count)]


@pytest.mark.parametrize("count", [2, 65, 500, 3000])
def test_adding_a_long_completion_in_float32_is_not_drift(count):
    rng = random.Random(count)
    for _ in range(5):
        p, logps = completion(rng, count, 1.0)
        base = {0: Score(p, [0.0, *logps], "original")}
        read = {0: Score(p, running_sum(logps), "trainer")}
        report = reference.check_scores({0: p}, base, read)
        assert report.status != "FAIL", report
        exact = {0: Score(p, f32(math.fsum(logps)), "trainer")}
        reference.check_scores({0: p}, base, exact, cached=exact).assert_ok(
            require=("reference", "cache", "cache_read")
        )
        # Per-token vectors keep the strict limit however long the completion is.
        moved = {0: Score(p, [0.0, logps[0] - 2e-5, *logps[1:]], "trainer")}
        report = reference.check_scores({0: p}, base, moved)
        assert "FAIL reference probe=0 pair=0 side=chosen token=1" in str(report)
        # A total can hide that much rounding, never a real change of the policy.
        moved = {0: Score(p, math.fsum(logps) - 0.05, "trainer")}
        assert reference.check_scores({0: p}, base, moved).status == "FAIL"


def test_a_sum_never_passes_beyond_the_cap_and_an_explicit_limit_is_final():
    p, logps = completion(random.Random(0), 3000, 1.0)
    base, exact = {0: Score(p, [0.0, *logps], "original")}, math.fsum(logps)

    def status(gap, **kwargs):
        read = {0: Score(p, exact + gap, "trainer")}
        return reference.check_scores({0: p}, base, read, **kwargs).status

    assert [status(x) for x in (0.0009, 0.0011, 0.1)] == ["PASS", "UNKNOWN", "FAIL"]
    assert [status(x, atol=1e-5) for x in (0, 2e-5)] == ["PASS", "FAIL"]
    assert status(0.1, atol=0.2) == "PASS"


def test_a_stored_sum_is_read_back_without_a_summation_allowance():
    p, _ = completion(random.Random(0), 3000, 1.0)
    base = {0: Score(p, -3000.0, "original")}
    cached = {0: Score(p, -3000.0, "cache")}
    # Two totals may differ by this much, but one stored number may only be cast.
    read = {0: Score(p, -3000.0006, "cache")}
    report = reference.check_scores({0: p}, base, read, cached=cached)
    assert report.coverage["reference"] == "PASS"
    assert report.coverage["cache_read"] != "PASS"


def trained_dpo(rng, beta, counts, drift):
    """One pair whose margin and loss are rounded to float32 after every operation."""
    probes, policy, ref, sums = {}, {}, {}, []
    for key, (side, count) in enumerate(zip(("chosen", "rejected"), counts, strict=True)):
        p, old = completion(rng, count, 1.0, pair=5, side=side)
        new = [f32(x * (1 + drift * rng.random())) for x in old]
        probes[key] = p
        policy[key], ref[key] = [0.0, *new], [0.0, *old]
        sums += [running_sum(new), running_sum(old)]
    pc, rc, pr, rr = sums
    routes = (
        f32(f32(pc - rc) - f32(pr - rr)),
        f32(f32(pc - pr) - f32(rc - rr)),
        f32(f32(beta * f32(pc - rc)) - f32(beta * f32(pr - rr))) / beta,
    )
    return probes, policy, ref, sums, routes


def dpo_loss(z):
    return f32(max(0.0, -z) + math.log1p(math.exp(-abs(z))))


@pytest.mark.parametrize("beta", [0.1, 1.0])
@pytest.mark.parametrize(
    ("counts", "drift"), [((40, 700), 0.0), ((40, 700), 1e-4), ((40, 700), 0.3), ((900, 900), 0.9)]
)
def test_a_small_margin_between_large_scores_is_not_a_mismatch(beta, counts, drift):
    rng = random.Random(3)
    for _ in range(8):
        probes, policy, ref, (pc, rc, pr, rr), routes = trained_dpo(rng, beta, counts, drift)
        consumed = (
            {0: Score(probes[0], pc, "actor"), 1: Score(probes[1], pr, "actor")},
            {0: Score(probes[0], rc, "ref"), 1: Score(probes[1], rr, "ref")},
        )
        tokens = tuple(
            {k: Score(probes[k], v, tag) for k, v in rows.items()}
            for rows, tag in ((policy, "actor"), (ref, "ref"))
        )
        for margin in routes:
            loss = dpo_loss(f32(beta * margin))
            results = {"margins": {5: margin}, "losses": {5: loss}, "beta": beta}
            reference.check_dpo(probes, *consumed, **results).assert_ok(
                require=("pairs", "margin", "loss")
            )
            # Only the trainer knows how it added these tokens.
            report = reference.check_dpo(probes, *tokens, **results)
            assert report.status != "FAIL", report
            wrong = {**results, "margins": {5: margin + 0.05}, "losses": {5: loss + 0.05}}
            report = reference.check_dpo(probes, *consumed, **wrong)
            assert report.coverage["margin"] == report.coverage["loss"] == "FAIL"


def test_a_swapped_near_zero_margin_cannot_hide_behind_large_scores():
    # Scores near -2048 are stored in steps of 2.4e-4, so this margin is exact.
    p, q = replace(CHOSEN, pair_id=5), replace(REJECTED, pair_id=5)
    probes, step = {0: p, 1: q}, 2.0**-12
    policy = {0: Score(p, -2100 + step, "actor"), 1: Score(q, -2100.0, "actor")}
    ref = {0: Score(p, -2100.0, "ref"), 1: Score(q, -2100.0, "ref")}

    def check(margin, policy=policy):
        z = 0.1 * margin
        losses = {5: math.log1p(math.exp(-z))}
        return reference.check_dpo(
            probes, policy, ref, beta=0.1, margins={5: margin}, losses=losses
        )

    check(step).assert_ok(require=("margin", "loss"))
    assert check(-step).coverage["margin"] == "UNKNOWN"
    assert "float32 rounding could explain" in str(check(-step))
    assert check(-40 * step).coverage["margin"] == "FAIL"
    # A total added up again outside the trainer differs in the last digits only.
    again = {**policy, 0: Score(p, -2100 + 1.4 * step, "actor")}
    assert check(step, again).coverage["margin"] == "UNKNOWN"


def test_a_saturated_loss_gets_no_allowance_from_its_large_scores():
    p, q = replace(CHOSEN, pair_id=5), replace(REJECTED, pair_id=5)
    policy = {0: Score(p, -100.0, "actor"), 1: Score(q, -4100.0, "actor")}
    ref = {0: Score(p, -100.0, "ref"), 1: Score(q, -4060.0, "ref")}

    def check(margin, loss):
        results = {"margins": {5: margin}, "losses": {5: loss}}
        return reference.check_dpo({0: p, 1: q}, policy, ref, beta=1.0, **results).coverage

    # At a margin of 40 the loss is flat, so an error in one cannot excuse the other.
    assert check(40.0005, 0.0) == {**check(40.0, 0.0), "margin": "PASS", "loss": "PASS"}
    assert check(40.0, 5e-4)["loss"] == "FAIL"


class Half:
    def __init__(self, rows, dtype="torch.bfloat16"):
        self.rows, self.dtype = rows, dtype

    def tolist(self):
        return self.rows


def test_half_precision_scores_are_too_coarse_to_certify_a_reference():
    stored = scores("cache", Half([0.0, -1.0, -2.0]), Half(-4.0))
    report = check(cached=stored)
    assert report.coverage["cache"] == "UNKNOWN" and "bfloat16 is too coarse" in str(report)
    assert report.coverage["reference"] == "PASS"
    # Reading back the same stored numbers is exact, and a cast in between is not.
    trainer = scores("cache", Half([0.0, -1.0, -2.0]), Half(-4.0))
    assert check(trainer, stored).coverage["cache_read"] == "PASS"
    assert check(scores("cache"), stored).coverage["cache_read"] == "UNKNOWN"
    other = scores("cache", Half([0.0, -1.0, -2.0078125]), Half(-4.0))
    assert check(other, stored).coverage["cache_read"] == "FAIL"
    # A baseline in half precision is no better than such a read.
    half = scores("original", Half([0.0, -1.0, -2.0]), Half(-4.0))
    report = reference.check_scores(PROBES, half, scores("trainer"))
    assert report.status == "UNKNOWN" and "UNKNOWN reference probe=2" in str(report)
    assert reference.check_scores(PROBES, half, scores("trainer", -3)).status == "UNKNOWN"
    # Neither hides a clear contradiction or a nonfinite score.
    wrong = check(scores("trainer", Half([0.0, -1.0, -2.5])))
    assert "FAIL reference probe=2 pair=42 side=chosen token=2" in str(wrong)
    assert check(scores("trainer", Half(-9.0))).status == "FAIL"
    assert check(scores("trainer", Half([0.0, math.nan, -2.0]))).status == "FAIL"


def test_half_precision_in_a_dpo_loss():
    exact = {"margins": {42: 2.0}, "losses": {42: math.log1p(math.exp(-1))}}
    policy = scores("actor", Half(-2.0), Half(-5.0))
    dpo(policy=policy, **exact).assert_ok()  # these inputs reproduce wider results
    report = dpo(policy=policy, margins={42: 2.01}, losses={42: 0.312})
    assert report.coverage["margin"] == report.coverage["loss"] == "UNKNOWN"
    assert dpo(policy=policy, margins={42: 3.0}).coverage["margin"] == "FAIL"
    # A bfloat16 trainer rounds log(2) itself, whatever format its loss is logged in.
    same = scores("actor", Half(-0.5), Half(-0.5)), scores("trainer", Half(-0.5), Half(-0.5))
    rounded = {"margins": {42: 0.0}, "losses": {42: 0.69140625}, "beta": 0.01}
    assert dpo(policy=same[0], reference=same[1], **rounded).coverage["loss"] == "UNKNOWN"
    report = dpo(margins={42: Half(2.0)}, losses={42: Half(0.3125)})
    assert report.coverage["margin"] == report.coverage["loss"] == "UNKNOWN"
    report = dpo(margins={42: Half(2.5)}, losses={42: Half(0.5)})
    assert report.coverage["margin"] == report.coverage["loss"] == "FAIL"


def test_a_repeated_side_makes_its_pair_ambiguous():
    probes = {**PROBES, 3: CHOSEN}
    policy = {**scores("actor", -2, -5), 3: Score(CHOSEN, -2, "actor")}
    ref = {**scores("trainer", -3, -4), 3: Score(CHOSEN, -3, "trainer")}
    report = dpo(probes=probes, policy=policy, reference=ref)
    assert report.coverage["pairs"] == "UNKNOWN" and "ambiguous side" in str(report)
    assert report.coverage["loss"] == "UNKNOWN"
