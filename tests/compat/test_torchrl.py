"""TorchRL's own collector and GAE module on CPU.

TorchRL is [env][time], keeps terminated and truncated apart and bootstraps a time limit
with the value of the true next observation.
"""

from importlib.metadata import version

import pytest

pytestmark = pytest.mark.compat

GAMMA, LAM, N, T = 0.97, 0.9, 4, 48


def rollout(seed):
    import torch
    from tensordict.nn import TensorDictModule
    from torch import nn
    from torchrl.collectors import Collector
    from torchrl.envs import GymEnv, SerialEnv, StepCounter, TransformedEnv
    from torchrl.objectives.value import GAE

    torch.manual_seed(seed)
    # CartPole terminates on its own and StepCounter adds a time limit, so both endings occur.
    env = TransformedEnv(SerialEnv(N, lambda: GymEnv("CartPole-v1")), StepCounter(max_steps=11))
    env.set_seed(seed)
    value = TensorDictModule(nn.Linear(4, 1), in_keys=["observation"], out_keys=["state_value"])
    collector = Collector(env, None, frames_per_batch=N * T, total_frames=N * T)
    data = next(iter(collector))
    collector.shutdown()
    with torch.no_grad():
        return GAE(gamma=GAMMA, lmbda=LAM, value_network=value, average_gae=False)(data)


def check(data, **swap):
    from rewardcheck.gae import check_arrays

    kwargs = {
        "rewards": data["next", "reward"],
        "values": data["state_value"],
        "advantages": data["advantage"],
        "terminated": data["next", "terminated"],
        "truncated": data["next", "truncated"],
        "next_values": data["next", "state_value"],
        "truncation": "bootstrap",
    } | swap
    source = f"TorchRL {version('torchrl')} GAE"
    return check_arrays(**kwargs, gamma=GAMMA, gae_lambda=LAM, time_major=False, source=source)


@pytest.mark.parametrize("seed", [3, 11])
def test_gae_module_output_is_consistent_and_a_late_edit_is_located(seed):
    data = rollout(seed)
    truncated = data["next", "truncated"].squeeze(-1)
    assert data["next", "terminated"].any() and truncated.any()
    report = check(data)
    assert report.ok, report
    assert f"steps={T}, envs={N}" in report.boundary

    reward = data["next", "reward"].clone()
    reward[2, 20] += 1.0
    late = check(data, rewards=reward)
    assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=2 t=20"]

    # value_target is advantage + state_value, so it can stand in for the advantage.
    assert check(data, advantages=None, returns=data["value_target"]).ok

    # Declaring that time limits do not bootstrap fails at exactly the steps that were cut
    # short without also being terminal.
    cut = check(data, truncation="cut")
    only_cut = truncated & ~data["next", "terminated"].squeeze(-1)
    hit = {f"env={e} t={t}" for e, t in only_cut.nonzero().tolist()}
    assert {f.position for f in cut.findings if f.status == "FAIL"} == hit
