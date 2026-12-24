"""verl's own advantage estimators, called as plain functions on CPU."""

import pytest

from rewardcheck import gae, grpo

pytestmark = pytest.mark.compat
GROUPS, SIZE, WIDTH = 6, 5, 7


def batch(seed, lone=False):
    """Shuffled samples with one outcome score each, placed on the last response token."""
    import numpy as np
    import torch

    gen = torch.Generator().manual_seed(seed)
    count = GROUPS * SIZE
    scores = torch.rand(count, generator=gen) * 4 - 1
    lengths = torch.randint(1, WIDTH + 1, (count,), generator=gen)
    mask = (torch.arange(WIDTH)[None, :] < lengths[:, None]).float()
    token_rewards = torch.zeros(count, WIDTH)
    token_rewards[torch.arange(count), lengths - 1] = scores
    order = torch.randperm(count, generator=gen)
    uid = np.array([f"uid-{int(i) // SIZE}" for i in order])
    if lone:
        uid[0] = "uid-alone"
    return scores, token_rewards, mask, uid


@pytest.mark.parametrize("name", ["grpo", "grpo_vectorized"])
@pytest.mark.parametrize("normalize", [True, False])
def test_grpo_estimators(name, normalize):
    from verl.trainer.ppo import core_algos

    estimator = core_algos.get_adv_estimator_fn(name)
    scores, token_rewards, mask, uid = batch(1, lone=name == "grpo")
    advantages, _ = estimator(token_rewards, mask, uid, norm_adv_by_std_in_grpo=normalize)
    said = {"scale": "group" if normalize else "none", "eps": 1e-6, "singleton": "raw"}
    common = {"rewards": scores, "mask": mask, "groups": uid, "source": f"verl {name}"}
    report = grpo.check_arrays(advantages=advantages, **common, **said)
    assert report.ok and "30 advantages match" in str(report), report

    first, second = (int((uid == group).nonzero()[0][0]) for group in ("uid-1", "uid-2"))
    swapped = advantages.clone()
    swapped[first] = advantages[second, 0] * mask[first]
    swapped[second] = advantages[first, 0] * mask[second]
    broken = grpo.check_arrays(advantages=swapped, **common, **said)
    assert [f.position for f in broken.findings if f.status == "FAIL"] == sorted(
        [f"group=uid-1 sample={first}", f"group=uid-2 sample={second}"],
        key=lambda position: int(position.rsplit("=", 1)[1]),
    )

    other = "none" if normalize else "group"
    wrong = grpo.check_arrays(advantages=advantages, **common, **{**said, "scale": other})
    assert wrong.status == "FAIL" and f"scale={said['scale']}" in wrong.note, wrong


@pytest.mark.parametrize("name", ["rloo", "rloo_vectorized"])
def test_leave_one_out_estimators(name):
    from verl.trainer.ppo import core_algos

    scores, token_rewards, mask, uid = batch(2)
    advantages, _ = core_algos.get_adv_estimator_fn(name)(token_rewards, mask, uid)
    common = {"rewards": scores, "advantages": advantages, "mask": mask, "groups": uid}
    report = grpo.check_arrays(**common, scale="none", eps=0.0, baseline="leave_one_out")
    assert report.ok, report
    as_mean = grpo.check_arrays(**common, scale="none", eps=0.0)
    assert as_mean.status == "FAIL" and "baseline=leave_one_out" in as_mean.note


def test_token_level_gae_skips_masked_tokens():
    import torch
    from verl.trainer.ppo import core_algos

    gen = torch.Generator().manual_seed(3)
    rows, gamma, lam = 8, 0.99, 0.95
    rewards = torch.rand(rows, WIDTH, generator=gen) - 0.5
    values = torch.rand(rows, WIDTH, generator=gen) - 0.5
    lengths = torch.randint(3, WIDTH + 1, (rows,), generator=gen)
    mask = (torch.arange(WIDTH)[None, :] < lengths[:, None]).float()
    mask[:, 1] = 0.0  # an observation token inside the response
    ends = torch.zeros(rows, WIDTH)
    ends[torch.arange(rows), lengths - 1] = 1.0
    whitened, returns = core_algos.compute_gae_advantage_return(rewards, values, mask, gamma, lam)
    said = {"gamma": gamma, "gae_lambda": lam, "dones": ends, "mask": mask, "time_major": False}
    common = {"rewards": rewards, "values": values, **said, "source": "verl gae"}
    report = gae.check_arrays(returns=returns, **common)
    assert report.ok and f"{int(mask.sum())} coordinates match" in str(report), report
    standardized = gae.check_arrays(advantages=whitened, **common)
    assert standardized.status == "FAIL" and "standardized" in standardized.note
    assert gae.check_arrays(returns=returns, **{**common, "mask": None}).status == "FAIL"
    late = rewards.clone()
    late[5, 2] += 0.25
    edited = gae.check_arrays(returns=returns, **{**common, "rewards": late})
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=5 t=2"]


def test_values_from_an_autocast_critic_and_results_cast_to_half_precision():
    import torch
    from verl.trainer.ppo import core_algos

    gen = torch.Generator().manual_seed(4)
    rows, gamma, lam = 8, 1.0, 0.95
    rewards = torch.rand(rows, WIDTH, generator=gen) - 0.5
    values = (torch.rand(rows, WIDTH, generator=gen) - 0.5).to(torch.bfloat16)
    mask = torch.ones(rows, WIDTH)
    ends = torch.zeros(rows, WIDTH)
    ends[:, -1] = 1.0
    _, returns = core_algos.compute_gae_advantage_return(rewards, values, mask, gamma, lam)
    said = {"gamma": gamma, "gae_lambda": lam, "dones": ends, "mask": mask, "time_major": False}
    common = {"rewards": rewards, "values": values, **said, "source": "verl gae"}
    assert returns.dtype == torch.float32  # torch widens the estimate
    assert gae.check_arrays(returns=returns, **common).ok
    cast = gae.check_arrays(returns=returns.to(torch.bfloat16), **common)
    assert cast.status == "UNKNOWN" and "returns are bfloat16, too coarse" in str(cast), cast
