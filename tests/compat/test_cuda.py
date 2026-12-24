"""Opt-in hardware checks. Run in a CUDA environment with SB3 and sb3-contrib installed."""

import pytest

from rewardcheck import gae, grpo
from rewardcheck.sb3 import check_gae

pytestmark = pytest.mark.compat


@pytest.mark.parametrize("algo", ["PPO", "A2C", "RecurrentPPO"])
def test_cuda_rollout_and_late_edit(algo):
    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    assert torch.cuda.is_available()
    trainer = {"PPO": PPO, "A2C": A2C, "RecurrentPPO": RecurrentPPO}[algo]

    def factory():
        env = make_vec_env("Pendulum-v1", n_envs=2, seed=23, env_kwargs={"max_episode_steps": 5})
        policy = "MlpLstmPolicy" if trainer is RecurrentPPO else "MlpPolicy"
        kwargs = {} if trainer is A2C else {"batch_size": 8}
        return trainer(policy, env, n_steps=8, seed=23, device="cuda", **kwargs)

    class Edit(BaseCallback):
        def _on_step(self):
            assert self.locals["values"].is_cuda
            return True

        def _on_rollout_end(self):
            self.model.rollout_buffer.rewards[3, 1] += 1

    clean = check_gae(factory)
    assert clean.ok and "CUDA" in clean.boundary, clean
    late = check_gae(factory, callbacks=[Edit()])
    assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=1 t=3"]


def test_cuda_evidence_and_precision():
    import torch

    scores = torch.tensor([0.0, 2.0], device="cuda", requires_grad=True)
    signal = scores - scores.mean()
    tokens = signal[:, None].expand(2, 3)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    data = {"rewards": scores, "groups": 2, "scale": "none", "eps": 0}
    assert grpo.check_arrays(**data, advantages=tokens, mask=mask).ok
    assert grpo.check_arrays(**data, advantages=tokens, mask=~mask).status == "UNKNOWN"
    for dtype in (torch.float16, torch.bfloat16):
        assert grpo.check_arrays(**data, advantages=list(signal.to(dtype))).status == "UNKNOWN"

    truncated = gae.check_arrays(
        rewards=torch.tensor([1e9], device="cuda"),
        values=scores[:1],
        advantages=scores[1:],
        terminated=[False],
        truncated=[True],
        truncation="zero",
        gamma=0.99,
        gae_lambda=0.95,
    )
    assert [f.position for f in truncated.findings if f.status == "FAIL"] == ["env=0 t=0"]
