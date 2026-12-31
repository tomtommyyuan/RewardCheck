# Use RewardCheck with your trainer

[Quickstart](../README.md#quickstart) · [Trainer examples](README.md) · [Engine and trainer parity](parity.md) · [How the checks work](how-it-works.md) · [Validation](validation/README.md) · [Run the upstream tests](../CONTRIBUTING.md#check-against-upstream-code)

Choose the check by what you can record. A single trainer can use several checks.

- [First-rollout integrations](integration.md) read live SB3 and RSL-RL training data before the first update. [Pytest templates](../examples/integration/README.md) exercise your project on each PR.
- [Reward terms and parallel rollouts](robotics.md) check additive totals, observations and loss samples. The guide includes SB3, RSL-RL, Brax, MuJoCo and CUDA examples.
- [GAE and λ-returns](#advantages-from-a-value-function) use rewards and a value estimate at each step.
- [Group baselines](#advantages-from-a-group-baseline) compare each sample's score with the scores of its peers.
- [Log probabilities](#log-probabilities-from-engine-and-trainer) compare an inference engine with the trainer that learns from its tokens.
- [Labels of a chat batch](#labels-of-a-chat-batch) trace the tokens a loss learns back to their messages.
- [Read a finding](#reading-the-result) or [check the limits](#not-covered) before changing your training loop.

Capture a batch before the trainer standardizes, rescales or overwrites advantages. The array checks run in plain Python and accept lists, NumPy and JAX arrays, and Torch tensors on CPU, MPS or CUDA. Host comparison can synchronize the device and uses memory proportional to batch size.

## Advantages from a value function

This two-step rollout hits a time limit. The final observation has value 3, so with both rates set to 1 the last return is `2 + 3 = 5`. The first return is `1 + 5 = 6`.

```python
from rewardcheck.gae import check_arrays

report = check_arrays(
    rewards=[1, 2],
    values=[0.5, 1],
    returns=[6, 5],
    terminated=[False, False],
    truncated=[False, True],
    truncation="bootstrap",
    next_values=[1, 3],
    gamma=1.0,
    gae_lambda=1.0,
)
assert report.ok, report
```

### Match the rollout layout

Use the trainer's `gamma` and `gae_lambda`. Pass exactly one of raw `advantages` or `returns`. Use `returns` if advantages are standardized. RewardCheck then checks `returns - values`.

| Input | What to pass |
|---|---|
| Axes | `[time, env]` by default, `time_major=False` for `[env, time]`, or `[time]` for one environment. A trailing singleton dimension is fine. |
| Episode boundaries | Use `dones` if a flag marks the last step of an episode, `episode_starts` with `last_dones` if it marks the first step, or `terminated` with optional `truncated` for separate flags. |
| Time limits | Use `truncation="cut"` (default) if the trainer skips bootstrapping or already added it to the reward. Use `"bootstrap"` with `next_values` for the actual next observation before reset. Use `"zero"` for zero advantage at the limit. Both nondefault modes require `terminated` and `truncated`. |
| End of rollout | Pass `last_values` for the value after the final step of each continuing environment. A full grid of `next_values` supplies these values directly. |
| Padding | Pass a boolean or exact 0/1 `mask` with `dones` or `terminated`. The check skips masked steps and follows the next visible step. |

### GAE by trainer

Follow a test link to see where to capture the arrays.

| Trainer | Arguments | Upstream test |
|---|---|---|
| Stable-Baselines3, sb3-contrib | [`check_rollout`](integration.md#stable-baselines3) for standard PPO or A2C, [`check_gae`](../src/rewardcheck/sb3.py) for the wider on-policy family | [12 releases](../tests/test_sb3_configs.py), [107 RL Zoo configs](../tests/compat/test_zoo.py) |
| CleanRL `ppo*.py` | `episode_starts=dones, last_dones=next_done, last_values=next_value` | [3 published scripts](../tests/compat/test_cleanrl.py) |
| PureJaxRL | Pass `last_values` and either `advantages` or `returns`. In `ppo.py` use `dones=traj_batch.done`. In `ppo_rnn.py` use `episode_starts=traj_batch.done, last_dones=last_done`. | [Both JAX scans](../tests/compat/test_purejaxrl.py) |
| MAPPO | Flatten threads and agents into columns. Use `returns=returns[:-1], values=value_preds[:-1], last_values=value_preds[-1]` and the [mask rules](#mappo-episode-boundaries). | [SharedReplayBuffer with and without ValueNorm](../tests/compat/test_mappo.py) |
| rl_games | From `discount_values` use `episode_starts=mb_fdones, last_dones=fdones, last_values=last_extrinsic_values`. | [A2C agent](../tests/compat/test_rl_games.py) |
| rsl_rl | [CheckedPPO](integration.md#rsl-rl) or `returns=storage.returns, dones=storage.dones` and the actual final critic output as `last_values` | [OnPolicyRunner](../tests/compat/test_rsl_rl.py) |
| skrl | Use `returns` (first output of `compute_gae`) and `last_values`. Pass `dones=terminated` with the default `time_limit_bootstrap=False`, which ignores time limits. Otherwise pass `terminated` and `truncated` with `truncation="cut"`. | [PPO agent](../tests/compat/test_skrl.py) |
| Sample Factory | `time_major=False, values=values[:, :-1], last_values=values[:, -1], dones=dones` | [APPO run](../tests/compat/test_sample_factory.py) |
| TorchRL | Use `time_major=False`, both `terminated` and `truncated`, and `truncation="bootstrap", next_values=data["next", "state_value"]`. | [Collector and GAE](../tests/compat/test_torchrl.py) |
| Tianshou | For a flat sequence of transitions, pass `terminated`, `truncated=truncated \| unfinished` and `truncation="bootstrap", next_values=critic(batch.obs_next)`. | [PPO preprocessing](../tests/compat/test_tianshou.py) |
| RLlib, new API stack | For concatenated episode chunks, pass `terminated`, `truncated`, `returns=value_targets, truncation="bootstrap", next_values=np.append(values[1:], 0), mask=real_steps`. Exclude the artificial step after each chunk from the mask. | [PPO iteration](../tests/compat/test_rllib.py) |
| Brax, MuJoCo Playground | Pass `terminated` and `truncated` with `returns=vs, truncation="zero", last_values=bootstrap_value`. | [Brax compute_gae](../tests/compat/test_brax.py) |
| rlax | `values=values[:-1], last_values=values[-1], dones=discounts == 0` | [GAE and λ-returns](../tests/compat/test_rlax.py) |
| verl, OpenRLHF token GAE | Use `time_major=False, mask=response_mask` and set `dones` on the last response token. Pass `returns` or raw `advantages`. | [verl](../tests/compat/test_verl.py), [OpenRLHF](../tests/compat/test_openrlhf.py) |

### MAPPO episode boundaries

With ValueNorm, denormalize the stored predictions using the same statistics as the return calculation. For `T` steps, reshape each grid to `[T, threads * agents]`. A finding at `env=e` maps back to `thread, agent = divmod(e, agents)`.

```python
def grid(array):
    return array.reshape(array.shape[0], -1)


timeout = grid(buffer.bad_masks[1:]) == 0
terminated = (grid(buffer.masks[1:]) == 0) & ~timeout
rule = "zero" if buffer._use_proper_time_limits else "cut"
```

Pass `terminated=terminated, truncated=timeout, truncation=rule`. An individual agent can die while team rewards continue to enter its returns. Keep those steps in GAE even when `active_masks` excludes them from the loss.

## Advantages from a group baseline

Here the batch is shuffled. Passing an ID for each sample keeps the two groups together. Group A has mean 2 and group B has mean 8.

```python
from rewardcheck.grpo import check_arrays

report = check_arrays(
    rewards=[1, 10, 3, 6],
    advantages=[-1, 2, 1, -2],
    groups=["A", "B", "A", "B"],
    scale="none",
    eps=0,
)
assert report.ok, report
```

- **Scores.** Pass one reward per sample or trajectory. Use `None` for an unscored row. Its visible advantage must be zero.
- **Groups.** For equal-sized, consecutive groups, `groups` can be the group size. Use `groups=len(scores)` for a single batch-wide baseline.
- **Tokens.** Pass one advantage per sample, or `[sample, token]` advantages with a same-shaped boolean or exact 0/1 `mask`. All visible tokens in a sample must share its advantage. A fully masked sample still contributes its score to the baseline.

### Match the normalization

The expected advantage is `(reward - baseline) / divisor`. The default `baseline="mean"` uses the group mean. Use `baseline="leave_one_out"` to exclude the current sample from that mean.

| `scale` | Divisor |
|---|---|
| `"none"` | 1 |
| `"group"` | Group standard deviation + `eps` |
| `"batch"` | Standard deviation of all scores + `eps` |
| `"pooled"` | Batch standard deviation after centering each group separately, plus `eps` |
| `"leave_one_out"` | Standard deviation of the other group members + `eps`. Requires `baseline="leave_one_out"`. If only one peer remains or all peers have the same score, use 1. |

Match the trainer's `eps` and use `ddof=1` (default) for sample or `ddof=0` for population standard deviation. A singleton gets zero advantage by default. With `singleton="raw"` the baseline is zero and the group standard deviation is one.

### Group baselines by trainer

| Trainer | Arguments | Upstream test |
|---|---|---|
| TRL `GRPOTrainer` | [`check_grpo`](../src/rewardcheck/trl.py) runs a local trainer with your scorer. For stored arrays, use `scale="group", eps=1e-4` or change the scale to `"batch"` or `"none"`. | [17 release pairs](../tests/test_trl_inputs.py) |
| verl `grpo` | `scale="group", eps=1e-6, singleton="raw", mask=response_mask`. Use `scale="none"` without `norm_adv_by_std_in_grpo`. | [Estimators](../tests/compat/test_verl.py) |
| verl and OpenRLHF `rloo` | `scale="none", eps=0, baseline="leave_one_out"` | [verl](../tests/compat/test_verl.py), [OpenRLHF](../tests/compat/test_openrlhf.py) |
| OpenRLHF `group_norm` | `scale="group", eps=1e-9, mask=action_mask` | [Experience maker](../tests/compat/test_openrlhf.py) |
| OpenRLHF `dr_grpo` | `scale="none", eps=0`. For `flash_reinforce` also set `groups=len(scores)`. | [Experience maker](../tests/compat/test_openrlhf.py) |
| NVIDIA NeMo RL | For a leave-one-out mean and standard deviation, use `baseline="leave_one_out", scale="leave_one_out", eps=1e-6`. With `full_group_std=True` use `scale="group"`. With normalization off use `scale="none", eps=0`. | [GRPOAdvantageEstimator and prompt statistics](../tests/compat/test_nemo_rl.py) |
| ART | `scale="group", eps=0, ddof=0`. Use `scale="none"` without `normalize_advantages`. | [compute_advantages](../tests/compat/test_agents.py) |
| Tinker cookbook | `scale="none", eps=0` | [Cookbook function](../tests/compat/test_agents.py) |
| AReaL `reward_norm` | For group mean and standard deviation, use `scale="group", eps=cfg.eps` and set `ddof=0` if `std_unbiased` is off. For group mean and batch deviation use `scale="pooled"`. Without scaling use `scale="none", eps=0`, adding `baseline="leave_one_out"` for a leave-one-out mean. | [Normalization](../tests/compat/test_agents.py) |

## Log probabilities from engine and trainer

Capture both scores of the old policy before rollout correction. [The parity guide](parity.md) explains the evidence each capture needs.

| Trainer | Capture | Upstream test |
|---|---|---|
| verl | [`parity.from_verl`](parity.md#verl) reads `rollout_log_probs` and `old_log_probs` from a `DataProto`, a nested `TensorDict` or a dictionary. | [Release 0.10.0](../tests/compat/test_verl.py), [main and the capture patch](../tests/compat/test_verl_capture.py) |
| slime | [`parity.from_slime`](parity.md#slime) pairs the two files of `--dump-details`. | [Conversion, split and dump code](../tests/compat/test_slime.py) |
| Another trainer | [`parity.from_arrays`](parity.md#another-trainer) takes one row of scores per response. | [Array tests](../tests/test_parity_adapters.py) |

## Labels of a chat batch

Record the source of every token from the raw messages or the sampler's events. [The supervision guide](token-supervision.md) explains the arrays to read at the loss. Both tests give every token its own vocabulary ID, so the token that reaches the loss is its ID.

| Trainer | Arrays at the loss | Upstream test |
|---|---|---|
| TRL `SFTTrainer` | From the batch that `compute_loss` receives, `source_ids=input_ids[:, 1:]`, `predicted_from=input_ids[:, :-1]`, `loss_mask=labels[:, 1:] != -100` and `target_ids=labels[:, 1:]`. `allowed_ids` are the IDs under `assistant_masks`. | [TRL 1.20.0](../tests/test_trl_sft.py), [packing in 0.19.1](../tests/compat/test_trl_packing.py) |
| verl Megatron actor with `ToolAgentLoop` | With `width = responses.size(1)`, `source_ids=responses`, `predicted_from=input_ids[:, -width - 1 : -1]` and `loss_mask` is the `response_mask` that `loss_func` passes to the policy loss. `allowed_ids` are `responses[response_mask]` of the batch. | [Before and after the mask fix](../tests/compat/test_verl_tools.py) |

## Reading the result

On **FAIL**, inspect the reported step and environment or sample and group. Check `report.note` for clues.

| Note | What to check |
|---|---|
| `advantages look standardized` | Capture raw advantages or pass returns. |
| `consistent when dones are read as episode starts` | Check which side of the episode boundary carries the flag. |
| `consistent with scale=..., eps=..., baseline=..., ddof=...` | Compare the suggested convention with the trainer's settings. An `eps` range means this batch cannot distinguish the constants. |

**UNKNOWN** means the evidence is insufficient. Supply missing bootstrap values and copy advantages or returns before casting them to float16 or bfloat16. Half-precision critic values are accepted. Large, nearly equal scores can exceed float32 resolution, especially when NeMo RL estimates variance by subtracting the squared mean from the mean of squares.

For group arrays, **PASS** needs at least two visible scores in one group whose expected advantages differ enough to resolve. A fully masked batch returns **UNKNOWN**. Even one visible sample can reveal a contradiction and produce **FAIL**.

## Not covered

- Importance-weighted estimators such as V-trace, including Sample Factory's per-minibatch V-trace advantages.
- [Inactive agents in Sample Factory](../tests/compat/test_sample_factory.py), where the estimator discounts the next value an extra time.
- Brax's second output, the one-step policy advantage against the next λ-return.
- Token-count-weighted statistics such as AReaL's token-level `adv_norm`, or per-row changes of normalization within a batch.
- Off-policy targets. DQN is a [test-only counterexample](../tests/test_dqn.py).
