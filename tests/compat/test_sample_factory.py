"""Sample Factory's learner in a real serial-mode run, and its GAE helper with inactive steps.

Sample Factory is [env][time] with one more value than rewards, marks the step that ended an
episode and, with value_bootstrap, folds the time-limit bootstrap into the reward.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.compat


def learner_call(tmp_path, bootstrap):
    script = Path(__file__).with_name("sample_factory_run.py")
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(bootstrap)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("CALL ")]
    assert len(lines) == 1, done.stderr[-2000:]
    result = json.loads(lines[0][5:])
    assert result["status"] == 0
    return result["first"]


def check(call, **swap):
    from rewardcheck.gae import check_arrays

    said = {
        "rewards": call["rewards"],
        "values": [row[:-1] for row in call["values"]],
        "last_values": [row[-1] for row in call["values"]],
        "dones": call["dones"],
        "advantages": call["advantages"],
        "gamma": call["gamma"],
        "gae_lambda": call["gae_lambda"],
        "time_major": False,
        "source": "Sample Factory APPO",
    }
    return check_arrays(**{**said, **swap})


@pytest.mark.parametrize("bootstrap", [True, False])
def test_a_real_run_passes_and_a_late_reward_is_located(tmp_path, bootstrap):
    call = learner_call(tmp_path, bootstrap)
    assert sum(map(sum, call["dones"])) >= 8  # 15-step time limits inside 32-step rollouts
    report = check(call)
    assert report.ok and "128 coordinates match" in str(report), report
    late = [list(row) for row in call["rewards"]]
    late[2][9] += 0.5
    edited = check(call, rewards=late)
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=2 t=9"]


def test_steps_of_an_inactive_agent_follow_a_different_relation():
    import torch
    from sample_factory.algo.utils.rl_utils import gae_advantages

    gen = torch.Generator().manual_seed(2)
    rewards, values = torch.rand(3, 12, generator=gen), torch.rand(3, 13, generator=gen)
    dones, valids = torch.zeros(3, 12), torch.ones(3, 13)
    valids[1, 5:8] = 0  # the agent of environment 1 sits out three steps
    rewards = rewards * valids[:, :-1]
    gamma, lam = 0.99, 0.95
    stored = gae_advantages(rewards, dones, values, valids, gamma, lam)
    call = {"rewards": rewards, "values": values, "dones": dones, "advantages": stored}
    report = check({**call, "gamma": gamma, "gae_lambda": lam}, mask=valids[:, :-1])
    # Skipping the gap would bootstrap step 4 with gamma * V[8]. Sample Factory discounts that
    # value once more, by gamma * lambda. The check does not paper over the difference.
    assert [f.position for f in report.findings if f.status == "FAIL"] == ["env=1 t=4"]
    theirs = rewards[1, 4] - values[1, 4] + gamma * lam * (gamma * values[1, 8] + stored[1, 8])
    assert abs(float(stored[1, 4] - theirs)) < 1e-5
