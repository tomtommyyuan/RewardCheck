"""Upstream CleanRL PPO scripts, run as published plus the lines a user would add.

Set CLEANRL_DIR to a checkout of vwxyzjn/cleanrl. CleanRL's `dones[t]` says that step t began
an episode, which is the episode_starts layout.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import rewardcheck

pytestmark = pytest.mark.compat

ANCHOR = "returns = advantages + values"
STARTS = "episode_starts=dones, last_dones=next_done"
WIRING = """\
from rewardcheck.gae import check_arrays
report = check_arrays(rewards=rewards, values=values, advantages=advantages, {layout},
                      last_values=next_value, gamma=args.gamma, gae_lambda=args.gae_lambda)
print("REWARDCHECK", report.status, [f.position for f in report.findings if f.status == "FAIL"])
print("NOTE", report.note)
raise SystemExit(0)
"""
CASES = [
    ("ppo.py", "CartPole-v1", 4, 32),
    ("ppo.py", "Acrobot-v1", 8, 128),
    ("ppo_continuous_action.py", "HalfCheetah-v4", 2, 64),
    ("ppo_continuous_action.py", "Hopper-v4", 4, 256),
    ("rpo_continuous_action.py", "Pendulum-v1", 2, 64),
]


def run(tmp_path, script, env_id, envs, steps, layout=STARTS, late=False):
    source = Path(os.environ["CLEANRL_DIR"]) / "cleanrl" / script
    lines, hits = [], 0
    for line in source.read_text().splitlines(keepends=True):
        lines.append(line)
        if line.strip() == ANCHOR:
            hits += 1
            pad = line[: len(line) - len(line.lstrip())]
            block = WIRING.format(layout=layout)
            if late:  # a bonus applied after GAE was computed
                block = "rewards[6, 0] += 1\n" + block
            lines += [pad + text + "\n" for text in block.splitlines()]
    assert hits == 1, f"{script}: anchor found {hits} times"
    patched = tmp_path / script
    patched.write_text("".join(lines))
    args = ["--env-id", env_id, "--no-cuda", "--num-envs", str(envs), "--num-steps", str(steps)]
    args += ["--total-timesteps", str(envs * steps)]
    env = {**os.environ, "PYTHONPATH": str(Path(rewardcheck.__file__).parents[1])}
    done = subprocess.run(
        [sys.executable, str(patched), *args],
        cwd=tmp_path,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    found = [line for line in done.stdout.splitlines() if line.startswith(("REWARDCHECK", "NOTE"))]
    assert len(found) == 2, done.stderr[-2000:]
    return found[0].removeprefix("REWARDCHECK "), found[1].removeprefix("NOTE ")


@pytest.mark.parametrize("script,env_id,envs,steps", CASES)
def test_published_script_passes_and_a_late_bonus_is_located(tmp_path, script, env_id, envs, steps):
    assert run(tmp_path, script, env_id, envs, steps)[0] == "PASS []"
    late = run(tmp_path, script, env_id, envs, steps, late=True)
    assert late[0] == "FAIL ['env=0 t=6']"


def test_passing_cleanrl_dones_as_dones_is_caught_and_explained(tmp_path):
    status, note = run(tmp_path, "ppo.py", "CartPole-v1", 4, 32, layout="dones=dones")
    assert status.startswith("FAIL") and "pass episode_starts" in note
