"""rsl_rl's own OnPolicyRunner and PPO on CPU, before and across optimizer steps.

rsl_rl marks the step that ended an episode, folds the time-limit bootstrap into the reward
and keeps only standardized advantages, so the raw signal is returns - values.
"""

from hashlib import sha256
from importlib.metadata import version
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.compat


class Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def isolate_cpu_rng():
    import torch

    with torch.random.fork_rng(devices=[]):
        yield


def make_runner(num_envs, steps, seed, *, reuse=False, recurrent_rnd=False, checked=None):
    import torch
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    class Env(VecEnv):
        """Random observations and rewards. Odd environments time out, even ones terminate."""

        def __init__(self):
            self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, 7
            self.episode_length_buf = torch.arange(num_envs) % 7  # staggered endings
            self.device, self.cfg = "cpu", {}
            self.frame = torch.empty(num_envs, 5)
            self.t, self.step_dt = 0, 0.02

        @property
        def unwrapped(self):
            return self

        def get_observations(self):
            policy = self.frame.normal_() if reuse else torch.randn(num_envs, 5)
            obs = {"policy": policy}
            if recurrent_rnd:
                # A test-only ID channel for RND. A real terminal policy input can also be zero.
                obs["row"] = torch.arange(num_envs).float()[:, None] * steps + self.t + 1
                if self.t == 1:
                    policy[0].zero_()
            return TensorDict(obs, batch_size=[num_envs])

        def step(self, actions):
            self.t += 1
            self.episode_length_buf += 1
            dones = self.episode_length_buf >= self.max_episode_length
            self.episode_length_buf[dones] = 0
            time_outs = dones & (torch.arange(num_envs) % 2 == 1)
            extras = {"time_outs": time_outs.float()}
            return self.get_observations(), torch.randn(num_envs), dones.float(), extras

    model = {"class_name": "MLPModel", "hidden_dims": [32, 32], "activation": "elu"}
    if recurrent_rnd:
        model.update(class_name="RNNModel", rnn_type="gru", rnn_hidden_dim=8)
    cfg = {
        "num_steps_per_env": steps,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2},
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution"}},
        "critic": model,
    }
    if recurrent_rnd:
        cfg["obs_groups"]["rnd_state"] = ["policy", "row"]
        cfg["algorithm"].update(
            num_mini_batches=1,
            rnd_cfg={
                "weight": 0.1,
                "num_outputs": 4,
                "predictor_hidden_dims": [8],
                "target_hidden_dims": [8],
            },
        )
    if checked is not None:
        cfg["algorithm"].update(class_name="rewardcheck.rsl_rl:CheckedPPO", **checked)
    torch.random.default_generator.manual_seed(seed)
    return OnPolicyRunner(Env(), cfg, log_dir=None, device="cpu")


def first_rollout(runner, edit=None):
    """The whole integration: wrap compute_returns, read the storage, stop before update()."""
    seen = {}
    original = runner.alg.compute_returns

    def compute_returns(obs):
        def save_last_values(module, inputs, output):
            seen["last_values"] = output.clone()

        with runner.alg.critic.register_forward_hook(save_last_values):
            original(obs)
        st = runner.alg.storage
        if edit:
            st.rewards[edit] += 1.0  # a bonus applied after the returns were computed
        seen.update(rewards=st.rewards, values=st.values, returns=st.returns, dones=st.dones)
        seen.update(stored=st.advantages)
        raise Stop

    with patch.object(runner.alg, "compute_returns", compute_returns), pytest.raises(Stop):
        runner.learn(1)
    return seen


def digest(runner):
    h = sha256()
    for module in (runner.alg.actor, runner.alg.critic):
        for p in module.parameters():
            h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def check(runner, seen, **swap):
    from rewardcheck.gae import check_arrays

    kwargs = {k: v for k, v in seen.items() if k != "stored"} | swap
    return check_arrays(
        **kwargs,
        gamma=runner.alg.gamma,
        gae_lambda=runner.alg.lam,
        source=f"rsl_rl {version('rsl-rl-lib')} PPO before update",
    )


@pytest.mark.parametrize("num_envs,steps", [(4, 24), (512, 24)])
def test_first_rollout_is_consistent_and_a_late_bonus_is_located(num_envs, steps):
    runner = make_runner(num_envs, steps, seed=1)
    before = digest(runner)
    seen = first_rollout(runner)
    report = check(runner, seen)
    assert report.ok, report
    assert f"steps={steps}, envs={num_envs}" in report.boundary
    assert seen["dones"].sum() > 0 and before == digest(runner)

    t, env = steps // 2, num_envs // 3
    late = check(runner, first_rollout(make_runner(num_envs, steps, seed=1), edit=(t, env)))
    assert [f.position for f in late.findings if f.status == "FAIL"] == [f"env={env} t={t}"]


def test_stored_advantages_are_standardized_and_the_report_says_so():
    runner = make_runner(8, 24, seed=2)
    seen = first_rollout(runner)
    swapped = {"returns": None, "advantages": seen["stored"]}
    report = check(runner, seen, **swapped)
    assert report.status == "FAIL" and "standardized" in report.note


def test_reading_dones_as_episode_starts_is_caught_and_explained():
    runner = make_runner(8, 24, seed=3)
    seen = first_rollout(runner)
    zeros = [0.0] * 8
    report = check(runner, seen, dones=None, episode_starts=seen["dones"], last_dones=zeros)
    assert report.status == "FAIL" and "pass dones" in report.note


@pytest.mark.parametrize("drop_timeout", [False, True])
def test_storage_matches_external_rnd_and_timeout_before_gae(drop_timeout):
    import torch

    from rewardcheck import terms

    runner = make_runner(2, 8, seed=4, recurrent_rnd=True)
    alg = runner.alg
    process = alg.process_env_step
    parts = {"env": [], "rnd": [], "timeout": []}

    def capture(obs, rewards, dones, extras):
        # RSL-RL uses the current transition's value for the timeout adjustment.
        parts["env"].append(rewards.clone())
        value = alg.transition.values.squeeze(-1)
        parts["timeout"].append(alg.gamma * value * extras["time_outs"])
        if drop_timeout:
            extras = {**extras, "time_outs": torch.zeros_like(extras["time_outs"])}
        result = process(obs, rewards, dones, extras)
        parts["rnd"].append(result["Rnd/mean_intrinsic_reward"].clone())
        return result

    with patch.object(alg, "process_env_step", capture):
        seen = first_rollout(runner)
    assert check(runner, seen).ok  # even the corrupted reward is consistent with these returns
    amounts = {name: torch.stack(rows) for name, rows in parts.items()}
    assert amounts["timeout"].nonzero().tolist() == [[5, 1]]
    report = terms.check_arrays(terms=amounts, rewards=seen["rewards"], time_major=True)
    if drop_timeout:
        assert [f.position for f in report.findings if f.status == "FAIL"] == ["env=1 t=5"]
    else:
        assert report.ok, report


@pytest.mark.parametrize("fault", ["none", "shift", "swap", "reuse"])
def test_frozen_actor_inputs_match_observations_stored_with_each_action(fault):
    import torch

    from rewardcheck import rollout

    runner = make_runner(2, 8, seed=5, reuse=fault == "reuse")
    frames, actions, resets = [], [], []

    def capture(module, inputs):
        frames.append(inputs[0]["policy"].clone())  # before env.step can overwrite the frame
        resets.append((runner.env.episode_length_buf == 0) & (runner.env.t > 0))

    actor = runner.alg.actor
    with (
        actor.register_forward_pre_hook(capture),
        actor.register_forward_hook(lambda module, inputs, output: actions.append(output.clone())),
    ):
        first_rollout(runner)
    st = runner.alg.storage
    # Match by action, independently of observation values. These seeded samples are unique.
    episodes = torch.stack(resets).cumsum(0).tolist()
    assert episodes[-1] == [1, 1]
    keys = [(0, e, ep, t) for t, row in enumerate(episodes) for e, ep in enumerate(row)]
    by_action = dict(zip(map(tuple, torch.cat(actions).tolist()), keys, strict=True))
    assert len(by_action) == len(keys)
    stored_ids = [by_action[tuple(a)] for a in st.actions.flatten(0, 1).tolist()]
    stored = st.observations["policy"].clone()
    if fault == "shift":
        stored[2, 1] = stored[3, 1]
    elif fault == "swap":
        stored[2] = stored[2].flip(0)
    elif fault == "reuse":
        assert torch.equal(stored[:-1], torch.stack(frames[1:]))
    # Reverse the stored records, including the first actions after each reset.
    report = rollout.check_observations(
        {"policy": torch.cat(frames)},
        {"policy": stored.flatten(0, 1).flip(0)},
        actor_ids=keys,
        stored_ids=stored_ids[::-1],
    )
    if fault == "none":
        assert report.ok, report
    else:
        env, step = {"shift": (1, 2), "swap": (0, 2), "reuse": (0, 0)}[fault]
        assert report.status == "FAIL", report
        assert (
            report.findings[0].position == f"worker=0 env={env} episode=0 t={step} field=policy[0]"
        )


@pytest.fixture
def recurrent_rollout():
    import torch

    runner = make_runner(2, 6, seed=6, recurrent_rnd=True)
    runner.env.episode_length_buf[:] = torch.tensor([5, 0])  # segments [2, 4] and [6]
    seen = first_rollout(runner)
    assert seen["dones"].squeeze(-1).nonzero().tolist() == [[1, 0]]
    return runner


def test_recurrent_batch_round_trips_action_ids(recurrent_rollout):
    from rsl_rl.utils import unpad_trajectories

    from rewardcheck import rollout

    storage = recurrent_rollout.alg.storage
    (batch,) = storage.recurrent_mini_batch_generator(1, 1)
    assert batch.actions.shape[:2] == batch.advantages.shape[:2] == (6, 2)
    mask, obs = batch.masks, batch.observations
    assert mask.shape == (6, 3) and mask.sum() == 12
    assert mask[1, 0] and not obs["policy"][1, 0].any()  # real terminal zero

    def check_batch(marks):
        restored = unpad_trajectories(obs, marks)
        return rollout.check_padding(
            marks,
            lengths=[2, 4, 6],
            expected_ids=range(1, 13),
            padded_ids=obs["row"].squeeze(-1).long(),
            restored_ids=restored["row"].squeeze(-1).T.flatten().long(),
        )

    report = check_batch(mask)
    assert report.ok and report.coverage["loss"] == "NOT_CHECKED", report
    wrong = mask.clone()
    wrong[1, 0], wrong[2, 0] = False, True  # drop a terminal, include padding
    bad = check_batch(wrong)
    assert bad.expected == bad.observed == 12
    assert [(f.check, f.position) for f in bad.findings if f.status == "FAIL"] == [
        ("padding", "trajectory=0 t=1"),
        ("padding", "trajectory=0 t=2"),
        ("restored_ids", "index=1"),
    ]


@pytest.mark.parametrize("fault", ["none", "unmasked", "swap"])
def test_recurrent_rnd_uses_only_real_rows_after_masking(recurrent_rollout, fault):
    import torch

    from rewardcheck import rollout

    alg = recurrent_rollout.alg
    rnd = alg.rnd
    compute_loss = rnd.compute_loss
    rows, embeddings = {}, {}

    def capture(module, inputs, output):
        rows[module] = inputs[0][..., -1].long().flatten().tolist()
        embeddings[module] = output.detach()

    def loss(obs, masks):
        assert obs.batch_size == masks.shape == (6, 3)
        if fault == "unmasked":  # reproduce the behavior fixed by RSL-RL #314
            masks = None
        elif fault == "swap":
            masks = masks.clone()
            masks[1, 0], masks[2, 0] = False, True
        with (
            rnd.predictor.register_forward_hook(capture),
            rnd.target.register_forward_hook(capture),
        ):
            value = compute_loss(obs, masks)
        assert torch.isfinite(value) and value.requires_grad
        assert rows[rnd.predictor] == rows[rnd.target]
        error = embeddings[rnd.predictor] - embeddings[rnd.target]
        torch.testing.assert_close(value.detach(), error.square().mean())
        raise Stop  # after the actual loss, before backward or any optimizer step

    with patch.object(rnd, "compute_loss", loss), pytest.raises(Stop):
        alg.update()
    # MSE averages all four embedding components per action, including any padded rows.
    report = rollout.check_loss(
        "rnd",
        expected_ids=range(1, 13),
        consumed_ids=rows[rnd.predictor],
        expected_denominator=12 * 4,
        denominator=embeddings[rnd.predictor].numel(),
    )
    assert report.coverage["denominator"] == ("FAIL" if fault == "unmasked" else "PASS")
    assert report.observed == (18 if fault == "unmasked" else 12)
    if fault == "none":
        assert report.ok, report
    else:
        wrong = {f.position for f in report.findings if f.check == "loss" and f.status == "FAIL"}
        assert wrong == ({"id=0"} if fault == "unmasked" else {"id=0", "id=2"})


@pytest.mark.parametrize("reuse", [False, True])
def test_recurrent_training_checks_each_rollout_before_storage_is_reused(reuse):
    import torch

    from rewardcheck import rollout

    runner = make_runner(5, 13, seed=31, reuse=reuse, recurrent_rnd=True)
    alg = runner.alg
    alg.num_mini_batches = 3  # uneven partitions of one, two and two environments
    before, update = digest(runner), alg.update
    frames, steps = [], 0

    def freeze(module, inputs):
        if not torch.is_grad_enabled():  # exclude PPO's training forwards
            frames.append(inputs[0].detach().clone())

    def count_step(*args):
        nonlocal steps
        steps += 1

    def checked_update():
        actor = torch.cat(frames)
        frames.clear()
        stored = alg.storage.observations.flatten(0, 1)
        ids = actor["row"].flatten().long()
        report = rollout.check_observations(
            actor, stored, actor_ids=ids, stored_ids=stored["row"].flatten().long()
        )
        if reuse:
            assert report.status == "FAIL", report
            assert report.findings[0].position == f"id={int(ids[0])} field=policy[0]"
        else:
            assert report.ok, report
        batches = []

        def capture(module, inputs):
            batches.append(inputs[0][:, -1].long())  # after RND selects valid frames

        with alg.rnd.predictor.register_forward_pre_hook(capture):
            result = update()
        assert [len(batch) for batch in batches] == [13, 26, 26] * alg.num_learning_epochs
        loss = rollout.check_loss(
            "rnd", expected_ids=ids.repeat(alg.num_learning_epochs), consumed_ids=torch.cat(batches)
        )
        assert loss.ok, loss
        return result

    with (
        patch.object(alg, "update", checked_update),
        alg.actor.register_forward_pre_hook(freeze),
        alg.optimizer.register_step_post_hook(count_step),
    ):
        runner.learn(2)
    assert steps == 2 * alg.num_mini_batches * alg.num_learning_epochs
    assert digest(runner) != before


def _run_updates(runner):
    import torch

    steps = []
    forwards = []
    with (
        runner.alg.optimizer.register_step_pre_hook(lambda *args: steps.append(1)),
        runner.alg.critic.register_forward_hook(lambda *args: forwards.append(1)),
    ):
        runner.learn(2)
    return digest(runner), torch.get_rng_state().tolist(), runner.env.t, len(steps), len(forwards)


def test_live_first_ppo_update_has_no_extra_step_forward_or_rng_draw(capsys):
    baseline = _run_updates(make_runner(20, 8, seed=17))
    runner = make_runner(20, 8, seed=17, checked={})
    assert runner.alg.report is None
    assert _run_updates(runner) == baseline
    report = runner.alg.report
    assert report.ok, report
    assert "envs=16/20" in report.boundary and "obs_fields=1" in report.boundary
    assert {f.check for f in report.findings} == {
        "actions",
        "actions_log_prob",
        "advantages",
        "observations",
        "values",
        "dones",
        "time_outs",
        "reward_sum",
        "gae_local",
    }
    assert not runner.alg._rows and not runner.alg.critic._forward_hooks
    assert capsys.readouterr().out.count("RewardCheck RSL-RL PASS") == 1


@pytest.mark.parametrize("per_batch", [False, True])
@pytest.mark.parametrize("field", ["advantages", "actions_log_prob"])
@pytest.mark.parametrize("value", [321.0, float("nan")])
def test_ppo_loss_input_corrupted_between_returns_and_update(field, value, per_batch):
    from rewardcheck import RewardCheckError

    runner = make_runner(
        2,
        8,
        seed=17,
        checked={"rewardcheck_strict": True, "normalize_advantage_per_mini_batch": per_batch},
    )
    alg = runner.alg
    compute = alg.compute_returns
    before = digest(runner)
    steps = []

    def corrupt(obs):
        compute(obs)
        getattr(alg.storage, field)[3, 1] = value

    with (
        patch.object(alg, "compute_returns", corrupt),
        alg.optimizer.register_step_pre_hook(lambda *args: steps.append(1)),
        pytest.raises(RewardCheckError, match=f"FAIL {field} env=1 t=3"),
    ):
        runner.learn(1)
    assert not steps and digest(runner) == before


@pytest.mark.parametrize("drop", ["time_outs", "dones"])
def test_strict_ppo_blocks_internally_consistent_storage_faults_before_update(drop):
    from rsl_rl.algorithms import PPO

    from rewardcheck import RewardCheckError

    runner = make_runner(2, 8, seed=4, checked={"rewardcheck_strict": True})
    alg = runner.alg
    process = PPO.process_env_step
    before = digest(runner)
    steps = []

    def corrupt(self, obs, rewards, dones, extras):
        # Destroy the original in place. A shared view would show the same value on both sides.
        if drop == "time_outs":
            extras["time_outs"].zero_()
        elif self.storage.step == 6:
            dones.zero_()
        return process(self, obs, rewards, dones, extras)

    with (
        patch.object(PPO, "process_env_step", corrupt),
        alg.optimizer.register_step_pre_hook(lambda *args: steps.append(1)),
    ):
        with pytest.raises(RewardCheckError) as error:
            runner.learn(2)
        assert error.value.report is alg.report
        with pytest.raises(RewardCheckError):
            alg.update()  # catching the failure cannot turn the next attempt into a PASS
    assert not steps and digest(runner) == before and not alg._rows
    failed = [(f.check, f.position) for f in alg.report.findings if f.status == "FAIL"]
    expected = ("reward_sum", "env=1 t=5") if drop == "time_outs" else ("dones", "env=0 t=6")
    assert failed == [expected]
    assert any(f.check == "gae_local" and f.status == "PASS" for f in alg.report.findings)
    assert alg.report.coverage["timeouts"] != "PASS"


@pytest.mark.parametrize(
    "fault, check_name",
    [
        ("reuse", "observations"),
        ("actions", "actions"),
        ("values", "values"),
        ("returns", "gae_local"),
        ("rewards", "reward_sum"),
    ],
)
def test_observe_ppo_reads_storage_after_returns_and_keeps_training(fault, check_name, capsys):
    runner = make_runner(2, 8, seed=5, checked={}, reuse=fault == "reuse")
    alg = runner.alg
    compute = alg.compute_returns

    def corrupt(obs):
        compute(obs)
        if fault != "reuse":
            getattr(alg.storage, fault)[3, 1] += 0.5

    with patch.object(alg, "compute_returns", corrupt):
        _, _, env_steps, optim_steps, _ = _run_updates(runner)
    assert (env_steps, optim_steps) == (16, 8)
    assert alg.report.status == "FAIL"
    where = "env=0 t=0 field=policy" if fault == "reuse" else "env=1 t=3"
    failures = [(f.check, f.position) for f in alg.report.findings if f.status == "FAIL"]
    assert (check_name, where) in failures
    assert not alg._rows and capsys.readouterr().err.count("RewardCheck RSL-RL") == 1


@pytest.mark.parametrize("signals", ["absent", "sparse", "zero"])
def test_timeout_summary_only_counts_declared_events(signals, capsys):
    runner = make_runner(2, 8, seed=13, checked={"rewardcheck_strict": True})
    step = runner.env.step

    def signal(actions):
        obs, reward, dones, info = step(actions)
        if signals == "absent" or (signals == "sparse" and not info["time_outs"].any()):
            info = {}
        elif signals == "zero":
            info["time_outs"].zero_()
        return obs, reward, dones, info

    with patch.object(runner.env, "step", signal):
        runner.learn(1)
    report = runner.alg.report
    assert report.ok, report
    count = {"absent": "unreported", "sparse": "1", "zero": "0"}[signals]
    assert f"declared_timeouts={count}" in report.boundary
    assert report.coverage["timeouts"] == ("PASS" if signals == "sparse" else "UNKNOWN")
    assert f"observations=PASS timeouts={report.coverage['timeouts']}" in capsys.readouterr().out


def test_ppo_refuses_unsupported_configuration():
    from rewardcheck.rsl_rl import CheckedPPO

    runner = make_runner(2, 8, seed=5, checked={})
    with pytest.raises(ValueError, match="uncompiled"):
        runner.alg.compile("default")
    with pytest.raises(ValueError, match="single-process"):
        alg = runner.alg
        CheckedPPO(
            alg.actor, alg.critic, alg.storage, multi_gpu_cfg={"global_rank": 0, "world_size": 2}
        )
    with pytest.raises(ValueError, match="RND"):
        make_runner(2, 8, seed=5, checked={}, recurrent_rnd=True)
    with (
        patch("rewardcheck.rsl_rl.version", return_value="6.2.0"),
        pytest.raises(ValueError, match="6.1.0"),
    ):
        make_runner(2, 8, seed=5, checked={})


def test_ppo_missing_rollout_evidence_blocks_only_in_strict_mode():
    from rewardcheck import RewardCheckError

    alg = make_runner(2, 8, seed=5, checked={"rewardcheck_strict": True}).alg
    with pytest.raises(RewardCheckError, match="incomplete rollout"):
        alg.update()
    assert alg.report.status == "UNKNOWN" and not alg._rows


def test_ppo_failed_capture_in_observe_does_not_hide_training_errors(capsys):
    from rsl_rl.algorithms import PPO

    runner = make_runner(2, 8, seed=5, checked={})
    with patch.object(
        runner.alg.critic, "register_forward_hook", side_effect=ValueError("private")
    ):
        runner.learn(1)
    assert runner.alg.report.status == "ERROR"
    assert "private" not in capsys.readouterr().err
    assert not runner.alg._rows

    runner = make_runner(2, 8, seed=5, checked={})
    with (
        patch.object(PPO, "compute_returns", side_effect=ValueError("training failed")),
        pytest.raises(ValueError, match="training failed"),
    ):
        runner.learn(1)
    assert runner.alg.report is None and not runner.alg.critic._forward_hooks


@pytest.mark.parametrize("flag", [1, -1, 0.5, float("inf"), float("nan")])
def test_invalid_timeout_cannot_pass_even_if_ppo_folds_it_into_rewards(flag):
    from rewardcheck import RewardCheckError

    runner = make_runner(2, 8, seed=5, checked={"rewardcheck_strict": True})
    alg = runner.alg
    process = alg.process_env_step

    def invalid(obs, rewards, dones, extras):
        flags = extras["time_outs"].clone()
        if alg.storage.step == 0:  # neither environment ended
            flags[1] = flag
        return process(obs, rewards, dones, {**extras, "time_outs": flags})

    with patch.object(alg, "process_env_step", invalid), pytest.raises(RewardCheckError):
        runner.learn(1)
    assert alg.report.status == "FAIL"
    assert ("time_outs", "env=1 t=0") in [(f.check, f.position) for f in alg.report.findings]


def test_half_precision_in_one_ppo_step_does_not_disappear_on_stack():
    runner = make_runner(2, 8, seed=14, checked={})
    step = runner.env.step

    def cast(actions):
        obs, rewards, dones, extras = step(actions)
        if runner.env.t == 1:
            rewards = rewards.half()
        return obs, rewards, dones, extras

    with patch.object(runner.env, "step", cast):
        runner.learn(1)
    assert runner.alg.report.status == "UNKNOWN"
    assert "float16" in str(runner.alg.report)


def test_unidentified_final_critic_call_keeps_independent_contradictions():
    from rsl_rl.algorithms import PPO

    from rewardcheck import RewardCheckError

    runner = make_runner(2, 8, seed=4, checked={"rewardcheck_strict": True})
    original = PPO.compute_returns

    def changed(self, obs):
        original(self, obs)
        self.critic(obs)
        self.storage.rewards[4, 1] += 1

    with patch.object(PPO, "compute_returns", changed), pytest.raises(RewardCheckError):
        runner.learn(1)
    statuses = {(f.check, f.status) for f in runner.alg.report.findings}
    assert {("bootstrap", "UNKNOWN"), ("reward_sum", "FAIL")} <= statuses


def test_failed_sensor_snapshot_stops_collecting_and_clears_existing_copies():
    runner = make_runner(2, 8, seed=2, checked={})
    alg = runner.alg
    alg._fields += ("missing",)
    runner.learn(2)
    assert alg.report.status == "ERROR" and not alg._rows


def test_observation_capture_budget_and_sampling_scope():
    import torch

    from rewardcheck.rsl_rl import CheckedPPO

    runner = make_runner(20, 8, seed=17, checked={})
    alg = runner.alg
    st = alg.storage
    st.observations["image"] = torch.zeros(1).expand(8, 20, 2**19)
    with patch.object(alg.actor, "obs_groups", ["image"]):
        assert not CheckedPPO(alg.actor, alg.critic, st)._fields
    del st.observations["image"]
    compute = alg.compute_returns

    def outside_sample(obs):
        compute(obs)
        st.rewards[1, 16] += 0.5

    with patch.object(alg, "compute_returns", outside_sample):
        runner.learn(1)
    assert alg.report.ok and "envs=16/20" in alg.report.boundary


@pytest.mark.parametrize("envs", [1, 2, 20])
def test_strict_timeout_requires_actual_compensation_for_the_right_environment(envs):
    import torch

    runner = make_runner(
        envs,
        4,
        seed=5,
        checked={"rewardcheck_strict": True, "rewardcheck_require": ["timeouts"]},
    )
    step = runner.env.step
    expected = []

    def simultaneous(actions):
        obs, reward, done, extras = step(actions)
        # Every episode ends, but only env 0 should receive a bootstrap reward.
        done.fill_(1)
        flags = torch.arange(envs) == 0
        corrected = reward.clone()
        corrected[0] += runner.alg.gamma * runner.alg.transition.values[0, 0]
        expected.append(corrected)
        return obs, reward, done, {**extras, "time_outs": flags}

    with patch.object(runner.env, "step", simultaneous):
        runner.learn(1)
    assert torch.equal(torch.stack(expected), runner.alg.storage.rewards[..., 0])
    assert runner.alg.report.coverage["timeouts"] == "PASS"
    assert runner.alg.report.ok


@pytest.mark.parametrize(
    "envs,shape", [(2, (1,)), (2, ()), (2, None), (2, (2, 1)), (20, (16,)), (20, (21,))]
)
def test_strict_refuses_incomplete_timeout_vectors_before_broadcast_or_sampling(envs, shape):
    import torch

    from rewardcheck import RewardCheckError

    runner = make_runner(envs, 4, seed=5, checked={"rewardcheck_strict": True})
    step = runner.env.step
    attempted = []
    before = digest(runner)

    def incomplete(actions):
        obs, reward, done, extras = step(actions)
        done.fill_(1)
        # The first case used to credit *both* environments with a single timeout.
        extras["time_outs"] = None if shape is None else torch.ones(shape, dtype=torch.bool)
        return obs, reward, done, extras

    with (
        patch.object(runner.env, "step", incomplete),
        runner.alg.optimizer.register_step_pre_hook(lambda *args: attempted.append(1)),
        pytest.raises(RewardCheckError, match="time_outs.*shape"),
    ):
        runner.learn(1)
    assert not attempted and digest(runner) == before
    assert runner.alg.report.status == "FAIL" and not runner.alg._rows
    assert runner.alg.report.coverage["timeouts"] == "FAIL"


@pytest.mark.parametrize("field", ["dones", "rewards"])
def test_strict_rejects_incomplete_vec_env_inputs(field):
    from rewardcheck import RewardCheckError

    runner = make_runner(20, 4, seed=5, checked={"rewardcheck_strict": True})
    step = runner.env.step

    def short(actions):
        obs, rewards, dones, extras = step(actions)
        if field == "dones":
            dones = dones[:16]
        else:
            rewards = rewards[:16]
        return obs, rewards, dones, extras

    with patch.object(runner.env, "step", short), pytest.raises(RewardCheckError, match=field):
        runner.learn(1)
    key = "dones" if field == "dones" else "reward_sum"
    assert runner.alg.report.coverage[key] == "FAIL"


@pytest.mark.parametrize(
    "field,key",
    [
        ("returns", "returns"),
        ("actions", "policy_inputs"),
        ("actions_log_prob", "policy_inputs"),
        ("advantages", "policy_inputs"),
        ("observations", "observations"),
    ],
)
def test_strict_checks_storage_layout_outside_sample(field, key):
    from rewardcheck import RewardCheckError

    runner = make_runner(20, 4, seed=5, checked={"rewardcheck_strict": True})
    alg = runner.alg
    compute = alg.compute_returns

    def incomplete(obs):
        compute(obs)
        setattr(alg.storage, field, getattr(alg.storage, field)[:, :16])

    with (
        patch.object(alg, "compute_returns", incomplete),
        pytest.raises(RewardCheckError, match=field),
    ):
        runner.learn(1)
    assert alg.report.coverage[key] == "FAIL"


@pytest.mark.parametrize("gamma", [0.0, 1e-15])
def test_required_timeout_without_resolvable_compensation_does_not_authorize_update(gamma):
    from rewardcheck import RewardCheckError

    runner = make_runner(
        2,
        8,
        seed=5,
        checked={"rewardcheck_strict": True, "rewardcheck_require": ("timeouts",), "gamma": gamma},
    )
    attempted = []
    with (
        runner.alg.optimizer.register_step_pre_hook(lambda *args: attempted.append(1)),
        pytest.raises(RewardCheckError),
    ):
        runner.learn(1)
    assert not attempted and "declared_timeouts=1" in runner.alg.report.boundary
    assert runner.alg.report.coverage["timeouts"] == "UNKNOWN"


@pytest.mark.parametrize("key", ["observations", "timeouts"])
def test_ppo_required_but_unobserved_coverage_blocks_first_update(key):
    from rewardcheck import RewardCheckError

    runner = make_runner(
        2, 4, seed=5, checked={"rewardcheck_strict": True, "rewardcheck_require": [key]}
    )
    runner.alg._fields = ()  # no actor snapshot, and neither environment reaches a timeout
    with pytest.raises(RewardCheckError, match=key):
        runner.learn(1)
    report = runner.alg.report
    assert report.status == "UNKNOWN" and report.coverage["policy_inputs"] == "PASS"
    assert report.coverage["observations"] == "NOT_CHECKED"
    assert report.coverage["timeouts"] == "UNKNOWN"


def test_gru_values_are_independent_after_episode_reset():
    import torch
    from tensordict import TensorDict

    from rewardcheck import isolation

    @torch.inference_mode()
    def run(prefix, target):
        runner = make_runner(1, 4, seed=3, recurrent_rnd=True)
        alg = runner.alg
        before = digest(runner)
        frames = torch.cat((prefix, target, target[-1:]))
        obs = [
            TensorDict({"policy": frame[None], "row": torch.tensor([[t + 1.0]])}, [1])
            for t, frame in enumerate(frames)
        ]
        inputs, values = [], []
        for t, current in enumerate(obs[:-1]):
            alg.act(current)
            inputs.append(alg.transition.observations["policy"].clone())
            values.append(alg.transition.values.item())
            # Drop a done flag to leave both GRUs carrying memory across the episode.
            done = torch.tensor([reset and t + 1 == len(prefix)])
            alg.process_env_step(obs[t + 1], torch.zeros(1), done, {})
        assert digest(runner) == before
        seen, n = torch.cat(inputs), len(prefix)
        ids = [(0, 0, 1, i) for i in range(len(target))]
        return isolation.Capture(seen[:n], seen[n:], ids, range(len(target)), values[n:], before)

    inputs = {
        "run": run,
        "prefix": torch.ones(2, 5),
        "alternate_prefix": -torch.ones(2, 5),
        "target": torch.zeros(2, 5),
    }
    reset = True
    isolation.check(**inputs, boundary="independent").assert_ok(require=("target_isolation",))
    reset = False
    report = isolation.check(**inputs, boundary="independent")
    assert "FAIL target_isolation worker=0 env=0 episode=1 t=0" in str(report)
    isolation.check(**inputs, boundary="continuation").assert_ok()
