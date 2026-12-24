"""One real RLlib PPO training iteration on the new API stack, local runner and learner.

RLlib lines up all episode chunks in one row and appends an artificial step to each, whose
value is the bootstrap for a truncated chunk. It stores value targets, so the raw signal is
targets - values.
"""

import pytest

pytestmark = pytest.mark.compat


@pytest.fixture(scope="module")
def call(tmp_path_factory):
    """Arguments and result of the GAE call that the learner connector makes."""
    with pytest.MonkeyPatch.context() as patch:
        # Ray keeps results and a token under the home directory, read when it is imported.
        patch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
        yield iteration()


def iteration():
    import shutil

    import numpy as np
    import ray
    import ray.rllib.connectors.learner.general_advantage_estimation as module
    from ray.rllib.algorithms.ppo import PPOConfig

    session = ray.init(num_cpus=1, include_dashboard=False).address_info["session_dir"]
    seen, real = [], module.compute_value_targets

    def record(**kwargs):
        targets = real(**kwargs)
        seen.append({name: np.array(x) for name, x in kwargs.items()} | {"targets": targets})
        return targets

    module.compute_value_targets = record
    config = (
        PPOConfig()
        .environment("CartPole-v1")
        .env_runners(num_env_runners=0, num_envs_per_env_runner=2, rollout_fragment_length=64)
        .learners(num_learners=0)
        .training(train_batch_size_per_learner=128, minibatch_size=64, num_epochs=1)
        .training(gamma=0.97, lambda_=0.9)
        .debugging(seed=4)
    )
    algo = config.build_algo()
    try:
        algo.train()
    finally:
        module.compute_value_targets = real
        algo.stop()
        ray.shutdown()
        shutil.rmtree(session, ignore_errors=True)
    return seen[0]


def check(call, **swap):
    import numpy as np

    from rewardcheck.gae import check_arrays

    ends = call["terminateds"].astype(bool) | call["truncateds"].astype(bool)
    real_step = np.ones(len(ends), dtype=bool)
    real_step[1:] = ~ends[:-1]  # the step after each chunk is the artificial one
    said = {
        "rewards": call["rewards"],
        "values": call["values"],
        "returns": call["targets"],
        "terminated": call["terminateds"],
        "truncated": call["truncateds"],
        "truncation": "bootstrap",
        "next_values": np.append(call["values"][1:], 0.0),
        "mask": real_step,
        "gamma": float(call["gamma"]),
        "gae_lambda": float(call["lambda_"]),
        "source": "RLlib PPO",
    }
    return check_arrays(**{k: v for k, v in {**said, **swap}.items() if v is not None})


def test_a_real_iteration_passes_and_a_late_reward_is_located(call):
    import numpy as np

    assert call["terminateds"].sum() >= 2 and call["truncateds"].sum() >= 2
    real_steps = len(call["rewards"]) - int(call["terminateds"].sum() + call["truncateds"].sum())
    report = check(call)
    assert report.ok and f"{real_steps} coordinates match" in str(report), report
    assert check(call, mask=None).ok  # the artificial steps obey the same recursion
    late = call["rewards"].astype(np.float64)
    late[7] += 0.5
    edited = check(call, rewards=late)
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=0 t=7"]


def test_the_bootstrap_value_of_a_truncated_chunk_must_be_named(call):
    report = check(call, next_values=None)
    assert report.status == "UNKNOWN" and "pass next_values or last_values" in str(report)
