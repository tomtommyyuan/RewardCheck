"""Recheck the archived SB3 GAE batches with an independent scalar reference.

``residuals`` receives arrays, gamma and lambda only. Case names, expected sites and recorded
errors stay in the test-side ``meta`` dict.
"""

import gzip
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

EVIDENCE = Path(__file__).parent / "fixtures"
ARCHIVE = EVIDENCE / "gae.json.gz"
SUMMARY = EVIDENCE / "gae_expected.json"
ARCHIVE_SHA256 = "371482d470711fbbea25f8ea8a027015a2f840515709c4817ade4b46eaf7e982"
FAMILIES = ("sb3_ppo_single_batch", "sb3_a2c_single_batch")
CASES = ("untouched", "early", "stale", "recalc")
ARRAYS = ("buffer_reward", "V", "A", "episode_start", "last_done", "last_V")
TOL = 1e-5  # absolute tolerance on the archived batches
ERR_TOL = 1e-10  # archive stores unrounded values
Site = tuple[int, int]  # (t, env)
Row = list[float]  # [env]
Grid = list[Row]  # [time][env]


def evidence_pairs() -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield fresh (arrays, meta) per archived batch. Only ``arrays`` may reach an estimator."""
    raw = ARCHIVE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ARCHIVE_SHA256, "evidence archive digest changed"
    packed, summary = json.loads(gzip.decompress(raw)), json.loads(SUMMARY.read_bytes())
    for family in FAMILIES:
        rows = {(r["seed"], r["case"]): r for r in packed[family]}
        labels = {(s["seed"], s["case"]): s for s in summary[family]}
        assert len(rows) == len(packed[family]) and len(labels) == len(summary[family])
        assert rows.keys() == labels.keys()
        for (seed, case), label in labels.items():
            arrays = {name: rows[seed, case][name] for name in ARRAYS}
            arrays |= {"gamma": label["gamma"], "lam": label["lambda"]}
            meta = {"family": family, "seed": seed, "case": case, "length": label["length"]}
            meta["expected"] = {(t, env) for t, env in label["expected_stale_t_env"]}
            meta["max_abs_error"] = label["max_abs_error"]
            yield arrays, meta


def residuals(
    buffer_reward: Grid,
    V: Grid,
    A: Grid,
    episode_start: Grid,
    last_done: Row,
    last_V: Row,
    *,
    gamma: float,
    lam: float,
) -> dict[Site, float]:
    """A[t] - (r[t] - V[t] + gamma * m[t] * (V[t+1] + lam * A[t+1])), one scalar at a time."""
    steps, envs = len(A), len(last_V)
    grids = (buffer_reward, V, A, episode_start)
    assert steps and envs and len(last_done) == envs
    assert all(len(g) == steps and all(len(row) == envs for row in g) for g in grids)
    out: dict[Site, float] = {}
    for env in range(envs):
        for t in range(steps):
            last = t == steps - 1
            v_next = last_V[env] if last else V[t + 1][env]
            a_next = 0.0 if last else A[t + 1][env]
            m = 1.0 - float(last_done[env] if last else episode_start[t + 1][env])
            expected = buffer_reward[t][env] - V[t][env] + gamma * m * (v_next + lam * a_next)
            out[t, env] = A[t][env] - expected
    assert all(math.isfinite(x) for x in out.values())
    return out


def hits(res: dict[Site, float], tol: float = TOL) -> set[Site]:
    return {site for site, x in res.items() if abs(x) > tol}


def test_digest_checked_join_covers_96_configs_and_5760_positions() -> None:
    pairs = list(evidence_pairs())
    assert len({(m["family"], m["seed"], m["case"]) for _, m in pairs}) == len(pairs) == 96
    per_cell = Counter((m["family"], m["case"]) for _, m in pairs)
    assert per_cell == {(f, c): 12 for f in FAMILIES for c in CASES}
    assert all(a.keys() == {*ARRAYS, "gamma", "lam"} for a, _ in pairs)
    assert all(len(a["A"]) == m["length"] for a, m in pairs)
    assert sum(len(residuals(**a)) for a, _ in pairs) == 5760


def test_24_stale_sites_are_exact_and_72_controls_are_clean() -> None:
    tally: Counter[tuple[bool, int]] = Counter()
    for arrays, meta in evidence_pairs():
        res = residuals(**arrays)
        assert hits(res) == meta["expected"], meta
        assert abs(max(map(abs, res.values())) - meta["max_abs_error"]) <= ERR_TOL, meta
        tally[meta["case"] == "stale", len(hits(res))] += 1
    assert tally == {(True, 1): 24, (False, 0): 72}


def test_product_matches_independent_evidence() -> None:
    from rewardcheck.gae import check_batch

    for a, meta in evidence_pairs():
        report = check_batch(
            rewards=a["buffer_reward"],
            values=a["V"],
            advantages=a["A"],
            episode_starts=a["episode_start"],
            last_dones=a["last_done"],
            last_values=a["last_V"],
            gamma=a["gamma"],
            gae_lambda=a["lam"],
            n_steps=len(a["A"]),
            n_envs=len(a["last_V"]),
        )
        expected = {f"env={e} t={t}" for t, e in hits(residuals(**a))}
        assert report.ok == (not expected), (meta, report)
        assert report.status == ("FAIL" if expected else "PASS")
        assert {f.position for f in report.findings if f.status == "FAIL"} == expected
