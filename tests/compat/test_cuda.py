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


def test_cuda_masked_sampling_checks_independent_views():
    import torch

    from rewardcheck import support

    allowed = torch.eye(2, device="cuda")
    logits = torch.tensor([[0.0, -torch.inf], [-torch.inf, 0.0]], device="cuda")
    dist = torch.distributions.Categorical(logits=logits)
    args = {"ids": [1, 2], "chosen": dist.sample(), "allowed": allowed}
    masks, probs = torch.isfinite(logits), dist.probs
    report = support.check_arrays(**args, applied_mask=masks, probabilities=probs)
    report.assert_ok(require=("chosen_legal", "mask_match", "forbidden_mass"))
    assert support.check_arrays(**args, probabilities=allowed.detach()).status == "UNKNOWN"
    wrong = support.check_arrays(**args, applied_mask=masks.flip(0), probabilities=probs.flip(0))
    assert wrong.coverage["chosen_legal"] == "PASS"
    assert wrong.coverage["mask_match"] == wrong.coverage["forbidden_mass"] == "FAIL"


def test_cuda_amp_step_counts_and_frozen_snapshots():
    import torch

    from rewardcheck import optimizer

    model = torch.nn.Linear(2, 1, device="cuda")
    model.bias.requires_grad_(False)
    adam = torch.optim.Adam([model.weight])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    args = {
        "model": model,
        "optimizers": {"adam": adam},
        "expected_groups": {"adam": [("weight",)]},
    }
    for overflow in (False, True):
        before = model.bias.clone()
        weight = model.weight.detach().clone()
        initial = int(adam.state.get(model.weight, {}).get("step", 0))
        adam.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(torch.ones(2, 2, device="cuda")).sum()
        scaler.scale(loss).backward()
        if overflow:
            model.weight.grad.fill_(torch.inf)
        scaler.step(adam)
        scaler.update()
        delta = int(adam.state[model.weight]["step"]) - initial
        assert torch.equal(weight, model.weight) == overflow
        report = optimizer.check_parameters(
            **args,
            expected_steps={("adam", "weight"): int(not overflow)},
            observed_steps={("adam", "weight"): delta},
            before={"bias": before},
            after={"bias": model.bias.clone()},
        )
        report.assert_ok(require=("update_counts", "frozen_values"))

    shallow = model.state_dict()
    model.bias.add_(1)
    after = {"bias": model.bias.clone()}
    assert optimizer.check_parameters(**args, before=shallow, after=after).status == "UNKNOWN"
    drift = optimizer.check_parameters(**args, before={"bias": before}, after=after)
    assert drift.coverage["frozen_values"] == "FAIL"
