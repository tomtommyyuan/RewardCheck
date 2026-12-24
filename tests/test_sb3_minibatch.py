"""The first real SB3 2.7.0 PPO minibatch under four reward-edit arms (-m sb3)."""

from typing import Any

import pytest

pytestmark = [pytest.mark.sb3, pytest.mark.pinned]

GAMMA, LAM, STEPS, LIMIT = 0.9, 0.8, 8, 4
CONFIG = {"n_steps": STEPS, "batch_size": STEPS, "n_epochs": 1, "gamma": GAMMA, "gae_lambda": LAM}
RAW = ("observations", "actions", "rewards", "values", "advantages", "returns", "episode_starts")
BATCH = {"values": "old_values", "advantages": "advantages", "returns": "returns"}


class Stop(Exception): ...  # local sentinel: first minibatch read, nothing optimized


class Blocked(Exception): ...  # raised by the independent optimizer guard


def run(seed: int, t: int, arm: str, wrap: bool = True) -> dict[str, Any]:
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    assert sb3.__version__ == "2.7.0"

    class Edit(BaseCallback):
        def _on_step(self) -> bool:
            if arm == "early" and self.n_calls - 1 == t:
                self.locals["rewards"][0] += 1  # the array SB3 stores right after this hook
            return True

        def _on_rollout_end(self) -> None:  # GAE has already been computed here
            buf = self.model.rollout_buffer
            if arm in ("late", "redo"):
                buf.rewards[t, 0] += 1
            if arm == "redo":
                buf.compute_returns_and_advantage(self.locals["values"], self.locals["dones"])

    env = gym.make("Pendulum-v1", max_episode_steps=LIMIT)
    model = sb3.PPO("MlpPolicy", env, seed=seed, device="cpu", **CONFIG)
    buf, original = model.rollout_buffer, model.rollout_buffer.get
    before = [p.detach().clone() for p in model.policy.parameters()]
    seen: list[Any] = []
    attempts: list[int] = []

    def get(batch_size: int | None = None) -> None:
        raw = {name: getattr(buf, name).copy() for name in RAW}  # still [time, env]
        seen.append((raw, next(original(batch_size))))  # the batch PPO.train would optimize
        raise Stop

    def block(*_: object) -> None:
        attempts.append(1)
        raise Blocked

    handle = model.policy.optimizer.register_step_pre_hook(block)
    buf.get = get if wrap else original
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with pytest.raises(Stop if wrap else Blocked):
            model.learn(total_timesteps=STEPS, callback=Edit())
    finally:
        del buf.get  # back to the class method
        handle.remove()
        model.env.close()
        torch.set_num_threads(threads)
    assert model.num_timesteps == STEPS and model._n_updates == 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.policy.parameters(), strict=True))
    if not wrap:
        return {"attempts": len(attempts)}
    assert len(seen) == 1 and not attempts
    raw, batch = seen[0]
    assert raw["episode_starts"].ravel().tolist() == [1, 0, 0, 0] * 2  # time limit applied
    keys = np.concatenate([raw["observations"], raw["actions"]], axis=-1).reshape(STEPS, -1)
    rows = torch.cat([batch.observations, batch.actions], dim=1).numpy()
    match = (keys[:, None] == rows[None]).all(-1)  # [original step, minibatch row]
    assert (match.sum(0) == 1).all() and (match.sum(1) == 1).all()  # unique identities
    out = raw | {"order": match.argmax(1)}
    for name, field in BATCH.items():
        out[name] = getattr(batch, field).numpy()[out["order"]]  # undo the shuffle
        assert np.array_equal(out[name], raw[name].ravel()), name
    return {name: value.ravel().tolist() for name, value in out.items()}


@pytest.mark.parametrize("t", [6, 4, 2])
@pytest.mark.parametrize("seed", [23, 41, 97])
def test_first_minibatch_arms(seed: int, t: int) -> None:
    base, early, late, redo = (run(seed, t, arm) for arm in ("base", "early", "late", "redo"))
    first = t - t % LIMIT  # the edit cannot propagate across the time limit
    expected = [(GAMMA * LAM) ** (t - i) if first <= i <= t else 0.0 for i in range(STEPS)]
    for arm in (early, late, redo):
        assert all(arm[k] == base[k] for k in ("order", "observations", "actions", "values"))
        assert arm["rewards"] == early["rewards"]
        bump = [a - b for a, b in zip(arm["rewards"], base["rewards"], strict=True)]
        assert bump == pytest.approx([float(i == t) for i in range(STEPS)], abs=1e-5)
    for name in ("advantages", "returns"):
        assert late[name] == base[name], name  # the late edit never reaches the minibatch
        assert redo[name] == early[name], name
        delta = [a - b for a, b in zip(early[name], base[name], strict=True)]
        assert delta == pytest.approx(expected, abs=1e-5), name


def test_optimizer_guard_blocks_without_the_sentinel() -> None:
    # The real get runs and train reaches the update; only the independent pre-hook stops it.
    assert run(23, 6, "base", wrap=False) == {"attempts": 1}
