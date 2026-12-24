"""PureJaxRL's feedforward and recurrent PPO put the done flag on different steps.

Run each pinned _calculate_gae and Transition on synthetic JAX trajectories. The nested
estimator needs only JAX and the trainer's discount settings.
"""

import ast
import os
from pathlib import Path
from typing import NamedTuple

import pytest

from rewardcheck.gae import check_arrays

pytestmark = pytest.mark.compat
T, N, GAMMA, LAM = 32, 4, 0.99, 0.95


def estimator(script):
    import jax
    import jax.numpy as jnp

    source = Path(os.environ["PUREJAXRL_DIR"]) / "purejaxrl" / script
    definitions = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.ClassDef | ast.FunctionDef)
        and node.name in ("Transition", "_calculate_gae")
    ]
    config = {"GAMMA": GAMMA, "GAE_LAMBDA": LAM}
    scope = {"jax": jax, "jnp": jnp, "NamedTuple": NamedTuple, "config": config}
    exec(compile(ast.Module(definitions, []), str(source), "exec"), scope)  # noqa: S102
    return scope["Transition"], scope["_calculate_gae"]


@pytest.mark.parametrize("script", ["ppo.py", "ppo_rnn.py"])
def test_done_layout_and_late_reward_edit(script):
    import jax.numpy as jnp
    import numpy as np

    transition, compute = estimator(script)
    rng = np.random.default_rng(41)
    values = jnp.asarray(rng.normal(size=(T + 1, N)), dtype=jnp.float32)
    rewards = jnp.asarray(rng.normal(size=(T, N)), dtype=jnp.float32)
    ends = jnp.arange(1, T + 1)[:, None] % jnp.arange(4, 4 + N) == 0
    recurrent = script == "ppo_rnn.py"
    flags = jnp.roll(ends, 1, axis=0).at[0].set(False) if recurrent else ends
    batch = transition(flags, None, values[:-1], rewards, None, None, {})
    stored = compute(batch, values[-1], ends[-1]) if recurrent else compute(batch, values[-1])
    starts = {"episode_starts": flags, "last_dones": ends[-1]}
    dones = {"dones": flags}
    right, wrong = (starts, dones) if recurrent else (dones, starts)
    data = {
        "values": values[:-1],
        "last_values": values[-1],
        "gamma": GAMMA,
        "gae_lambda": LAM,
        "source": f"PureJaxRL {script}",
    }
    hint = "pass episode_starts and last_dones" if recurrent else "pass dones"
    for name, signal in zip(("advantages", "returns"), stored, strict=True):
        args = {**data, name: signal}
        report = check_arrays(**args, **right, rewards=rewards)
        assert report.ok and f"{T * N} coordinates match" in str(report), report
        late = check_arrays(**args, **right, rewards=rewards.at[14, 1].add(1.0))
        assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=1 t=14"]
        shifted = check_arrays(**args, **wrong, rewards=rewards)
        assert shifted.status == "FAIL" and hint in shifted.note, shifted
