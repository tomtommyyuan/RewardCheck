"""Bellman target check on the real SB3 2.7.0 DQN: reward and bootstrap interventions, CPU only."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rewardcheck import replay, td

pytestmark = [pytest.mark.sb3, pytest.mark.pinned]

GAMMA = 0.5
ATOL = 1e-6
ROWS = 5
IDX = [0, 1, 2, 3, 4, 2]  # row 2 is sampled twice
PERM = [5, 3, 0, 4, 1, 2]
DONE = [False, False, False, True, True]
TIMEOUT = [False, False, False, True, False]  # raw termination info, kept apart from the buffer
TABLE_3_STEP = {
    ("reward", True): [0.25, 0.5, 1, 0, 0, 1],
    ("reward", False): [0.25, 0.5, 1, 0, 0, 1],
    ("value", True): [0.125, 0.125, 0.25, 0.5, 0, 0.25],
    ("value", False): [0.125, 0, 0, 0, 0, 0],
}


class Sentinel(Exception):
    """Raised in place of the Huber loss so that no gradient step can follow."""


@pytest.fixture(autouse=True)
def _restore_global_rng() -> Iterator[None]:
    import numpy as np
    import torch as th

    states = random.getstate(), np.random.get_state(), th.get_rng_state()
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])
    th.set_rng_state(states[2])


def windows(n: int, timeout: bool) -> list[tuple[int, int, bool]]:
    """(start, last row, bootstrap allowed) for each sampled start, from the raw flags."""
    out = []
    for j in IDX:
        end = next((k for k in range(j, min(j + n, ROWS)) if DONE[k]), j + n - 1)
        out.append((j, end, not DONE[end] or (timeout and TIMEOUT[end])))
    return out


def expected_deltas(n: int, timeout: bool) -> dict[str, list[float]]:
    wins = windows(n, timeout)
    return {
        "reward": [GAMMA ** (2 - j) if j <= 2 <= end else 0.0 for j, end, _ in wins],
        "value": [GAMMA ** (end - j + 1) if boot else 0.0 for j, end, boot in wins],
    }


def _forbidden_step(*_: Any, **__: Any) -> None:
    raise AssertionError("optimizer.step must not be reached")


def observe(
    tmp_path: Path, n: int, timeout: bool, seed: int, variant: str = "base", perm: list[int] = IDX
) -> tuple[Any, Any]:
    """Build a fresh model, apply one intervention, return (targets, max target-Q of next obs)."""
    import numpy as np
    import torch as th
    from stable_baselines3 import DQN
    from stable_baselines3.common.logger import configure
    from stable_baselines3.dqn import dqn as dqn_module

    model = DQN(
        "MlpPolicy",
        "CartPole-v1",
        buffer_size=16,
        n_steps=n,
        gamma=GAMMA,
        device="cpu",
        seed=seed,
        replay_buffer_kwargs={"handle_timeout_termination": timeout},
    )
    try:
        model.set_logger(configure(str(tmp_path), []))
        buf = model.replay_buffer
        events = []
        for j in range(ROWS):
            obs = np.array([[j * 0.125, 0, 0, 0]], dtype=np.float32)
            successor = obs + np.float32(0.125)
            events.append(
                replay.Event(
                    j, 0, j // 4, j % 4, DONE[j] and not TIMEOUT[j], TIMEOUT[j], successor[0].copy()
                )
            )
            buf.add(
                obs,
                successor,
                np.array([[0]]),
                np.array([1.0], dtype=np.float32),
                np.array([j >= 3]),
                [{"TimeLimit.truncated": j == 3}],
            )
        if variant == "reward":
            buf.rewards[2, 0] += 1
        elif variant == "reset":
            buf.next_observations[3] = buf.observations[4]
        elif variant == "value":
            with th.no_grad():
                model.q_net_target.q_net[-1].bias.add_(1)

        rewards = buf.rewards.copy()
        timeouts = buf.timeouts.copy()
        params = {k: v.clone() for k, v in model.policy.state_dict().items()}
        captured: list[Any] = []

        def fake_loss(*args: Any, **_: Any) -> None:
            captured.append(args[1].detach().clone())
            raise Sentinel

        # This fixture never wraps the buffer, so row indices are stable action IDs.
        # Trace SB3's actual gather and the mask multiplied into the reward sequence.
        gathered, masks, batches = [], [], []

        class TracedRewards(np.ndarray):
            def __getitem__(self, key):
                gathered.append(key[0].copy().reshape(-1, n))
                return super().__getitem__(key)

            def __mul__(self, other):
                if other.dtype == np.bool_:
                    masks.append(other.copy())
                return super().__mul__(other)

        real = buf._get_samples

        def sample(_inds, env=None):
            batch = real(np.array(perm), env=env)
            batches.append(batch)
            return batch

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(buf, "rewards", buf.rewards.view(TracedRewards))
            mp.setattr(buf, "_get_samples", sample)
            mp.setattr(dqn_module.F, "smooth_l1_loss", fake_loss)
            mp.setattr(model.policy.optimizer, "step", _forbidden_step)
            with pytest.raises(Sentinel):
                model.train(gradient_steps=1, batch_size=len(perm))

        assert len(captured) == 1
        assert model._n_updates == 0
        assert buf.pos == ROWS and not buf.full
        assert np.array_equal(buf.rewards, rewards)
        assert np.array_equal(buf.timeouts, timeouts)
        for key, value in model.policy.state_dict().items():
            assert th.equal(value, params[key]), key

        with th.no_grad():
            next_q = model.q_net_target(th.as_tensor(buf.next_observations[:ROWS, 0]))
        bootstrap = next_q.max(dim=1).values.numpy().astype(np.float64)
        (batch,) = batches
        (indices,) = gathered
        (mask,) = masks if n > 1 else [np.ones_like(indices, dtype=bool)]
        ids = [row[active].tolist() for row, active in zip(indices, mask, strict=True)]
        draws = [
            replay.Draw(keys, frame)
            for keys, frame in zip(ids, batch.next_observations, strict=True)
        ]
        windows_report = replay.check_windows(events, draws, n_steps=n, expected_starts=IDX)
        if variant == "reset":
            assert windows_report.coverage["successor"] == "FAIL"
            assert "draw=1 offset=2 id=3" in str(windows_report)
        else:
            windows_report.assert_ok(require=("continuity", "boundary", "successor", "counts"))

        # The composition still matches if the network evaluated the wrong frame.
        ends = [row[-1] for row in ids]
        td.check_arrays(
            rewards=[rewards[row, 0] for row in ids],
            lengths=mask.sum(axis=1),
            bootstrap=bootstrap[ends],
            allowed=[not DONE[k] or (timeout and TIMEOUT[k]) for k in ends],
            gamma=GAMMA,
            targets=captured[0],
            discounts=batch.discounts,
        ).assert_ok(require=("discount", "target") if n > 1 else ("target",))
        return captured[0].numpy().reshape(-1).astype(np.float64), bootstrap
    finally:
        model.env.close()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("timeout", [True, False])
@pytest.mark.parametrize("n", [1, 3])
def test_bellman_target_interventions(tmp_path: Path, n: int, timeout: bool, seed: int) -> None:
    import numpy as np

    expected = expected_deltas(n, timeout)
    if n == 3:
        for variant, deltas in expected.items():
            assert deltas == TABLE_3_STEP[variant, timeout]

    base, next_q = observe(tmp_path, n, timeout, seed)
    baseline = [
        sum(GAMMA**i for i in range(end - j + 1)) + boot * GAMMA ** (end - j + 1) * next_q[end]
        for j, end, boot in windows(n, timeout)
    ]
    np.testing.assert_allclose(base, baseline, rtol=0, atol=1e-5)

    for variant, deltas in expected.items():
        changed, _ = observe(tmp_path, n, timeout, seed, variant)
        np.testing.assert_allclose(changed - base, deltas, rtol=0, atol=ATOL, err_msg=variant)

    reordered, _ = observe(tmp_path, n, timeout, seed, perm=[IDX[k] for k in PERM])
    np.testing.assert_allclose(reordered[np.argsort(PERM)], base, rtol=0, atol=ATOL)


def test_reward_only_intervention_misses_timeout_policy() -> None:
    for n in (1, 3):
        on, off = expected_deltas(n, True), expected_deltas(n, False)
        assert on["reward"] == off["reward"]
        assert on["value"] != off["value"]
    on, off = expected_deltas(3, True)["value"], expected_deltas(3, False)["value"]
    differing = [k for k in range(len(IDX)) if on[k] != off[k]]
    assert len(differing) == 4
    assert {IDX[k] for k in differing} == {1, 2, 3}


def test_timeout_reset_can_pass_the_bellman_equation(tmp_path: Path) -> None:
    observe(tmp_path, n=3, timeout=True, seed=0, variant="reset")


def test_large_targets_and_windows_cut_at_the_write_head_are_healthy(tmp_path: Path) -> None:
    """SB3 shortens the newest windows and rounds every target in float32."""
    import numpy as np
    import torch as th
    from stable_baselines3 import DQN
    from stable_baselines3.common.logger import configure
    from stable_baselines3.dqn import dqn as dqn_module

    size, gamma = 64, 0.99
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(size + 1, 1, 4)).astype(np.float32)
    model = DQN(
        "MlpPolicy", "CartPole-v1", buffer_size=80, n_steps=3, gamma=gamma, device="cpu", seed=0
    )
    try:
        model.set_logger(configure(str(tmp_path), []))
        buf = model.replay_buffer
        events = []
        for j in range(size):
            events.append(replay.Event(j, 0, 0, j, False, False, frames[j + 1, 0].copy()))
            reward = rng.normal(size=1).astype(np.float32)
            buf.add(frames[j], frames[j + 1], np.array([[0]]), reward, np.array([False]), [{}])
        with th.no_grad():
            model.q_net_target.q_net[-1].bias.add_(500)
        batches: list[Any] = []
        captured: list[Any] = []
        real = buf._get_samples

        def sample(_inds, env=None):
            batches.append(real(np.arange(size), env=env))
            return batches[-1]

        def fake_loss(*args: Any, **_: Any) -> None:
            captured.append(args[1].detach().clone())
            raise Sentinel

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(buf, "_get_samples", sample)
            mp.setattr(dqn_module.F, "smooth_l1_loss", fake_loss)
            mp.setattr(model.policy.optimizer, "step", _forbidden_step)
            with pytest.raises(Sentinel):
                model.train(gradient_steps=1, batch_size=size)
        (batch,) = batches
        with th.no_grad():
            bootstrap = model.q_net_target(batch.next_observations).max(dim=1).values
    finally:
        model.env.close()

    # SB3 reports the length of each window only through its discount.
    lengths = np.rint(np.log(batch.discounts.numpy()[:, 0]) / np.log(gamma)).astype(int)
    assert lengths.tolist() == [3] * (size - 2) + [2, 1]
    ids = [list(range(j, j + k)) for j, k in enumerate(lengths.tolist())]
    draws = [replay.Draw(*row) for row in zip(ids, batch.next_observations, strict=True)]
    report = replay.check_windows(events, draws, n_steps=3)
    assert report.coverage["boundary"] == report.status == "UNKNOWN"
    complete = replay.check_windows(events, draws, n_steps=3, newest_ids=[size - 1])
    complete.assert_ok(require=("continuity", "boundary", "successor"))
    assert replay.check_windows(events, draws, n_steps=3, newest_ids=[9]).status == "FAIL"

    inputs = {
        "rewards": [buf.rewards[row, 0] for row in ids],
        "lengths": lengths,
        "bootstrap": bootstrap,
        "allowed": [True] * size,
        "gamma": gamma,
        "targets": captured[0],
        "discounts": batch.discounts,
    }
    td.check_arrays(**inputs).assert_ok(require=("discount", "target"))
    # Below the spacing of float32 at 500, a fixed limit rejects these healthy targets.
    assert td.check_arrays(**inputs, atol=1e-5).coverage["target"] == "FAIL"
