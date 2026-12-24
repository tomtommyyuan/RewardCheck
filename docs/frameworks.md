# Use RewardCheck with your trainer

[Quickstart](../README.md) · [中文](quickstart.zh-CN.md) · [How the lanes run](../CONTRIBUTING.md#check-against-upstream-code)

Two functions take the arrays your training loop already stores. They need no framework and accept lists, NumPy and JAX arrays and Torch tensors. Torch inputs can stay on CPU, MPS or CUDA at the call site. The checker copies values to the host for comparison. Each row below links to a test that runs the trainer's own code.

Copy the arrays right where the trainer computes its advantages, before the first optimizer step. Later the trainer may standardize, rescale or overwrite them.

## Advantages from a value function

```python
from rewardcheck.gae import check_arrays

report = check_arrays(
    rewards=rewards, values=values, advantages=advantages,
    dones=dones, last_values=last_values, gamma=0.99, gae_lambda=0.95,
)
assert report.ok, report
```

Grids are `[time][env]`. Four choices describe a rollout.

| Choice | Arguments |
|---|---|
| The signal | `advantages` before any standardization, or `returns` when the trainer keeps only standardized advantages |
| How an episode ends | `dones` if the flag sits on the step that ended it. `episode_starts` with `last_dones` if the flag sits on the first step of the next episode. `terminated` with `truncated` if the trainer tells the two apart |
| What a time limit does | `truncation="cut"` when the trainer does not bootstrap there or has added the bootstrap to the reward. `"bootstrap"` with `next_values` when it uses the value of the true next observation. `"zero"` when it gives truncated steps no advantage |
| The layout | `time_major=False` for `[env][time]`. `mask` for token sequences where only some positions count. `last_values` for the value after the final step |

| Trainer | Arguments | Runs against |
|---|---|---|
| Stable-Baselines3, sb3-contrib | Use [check_gae](../README.md#put-the-exam-in-your-project), it captures the rollout for you | [12 releases](../tests/test_sb3_configs.py), [107 RL Zoo configs](../tests/compat/test_zoo.py) |
| CleanRL `ppo*.py` | `episode_starts=dones, last_dones=next_done, last_values=next_value` | [3 published scripts](../tests/compat/test_cleanrl.py) |
| PureJaxRL | Pass `last_values` and either `advantages` or `returns`. In `ppo.py` use `dones=traj_batch.done`. In `ppo_rnn.py` use `episode_starts=traj_batch.done, last_dones=last_done` | [Both JAX scans](../tests/compat/test_purejaxrl.py) |
| MAPPO | Flatten rollout threads and agents into columns. Pass `returns=returns[:-1]`, `values=value_preds[:-1]` and `last_values=value_preds[-1]`. See the mask rules below | [SharedReplayBuffer with and without ValueNorm](../tests/compat/test_mappo.py) |
| rl_games | Arguments of `discount_values`: `episode_starts=mb_fdones, last_dones=fdones, last_values=last_extrinsic_values` | [A2C agent](../tests/compat/test_rl_games.py) |
| rsl_rl | `returns=storage.returns, dones=storage.dones, last_values=critic(obs)` | [OnPolicyRunner](../tests/compat/test_rsl_rl.py) |
| skrl | Inputs and first output of `compute_gae`: `returns`, `last_values`, and `terminated` with `truncated`. With the default `time_limit_bootstrap=False` skrl does not cut at a time limit, pass `dones=terminated` to state that | [PPO agent](../tests/compat/test_skrl.py) |
| Sample Factory | `time_major=False, values=values[:, :-1], last_values=values[:, -1], dones=dones` | [APPO run](../tests/compat/test_sample_factory.py) |
| TorchRL | `time_major=False, terminated, truncated, truncation="bootstrap", next_values=data["next", "state_value"]` | [Collector and GAE](../tests/compat/test_torchrl.py) |
| Tianshou | One row of transitions: `next_values=critic(batch.obs_next), terminated, truncated=truncated \| unfinished, truncation="bootstrap"` | [PPO preprocessing](../tests/compat/test_tianshou.py) |
| RLlib, new API stack | One row of episode chunks: `returns=value_targets, terminated, truncated, truncation="bootstrap", next_values=append(values[1:], 0), mask=real_steps` | [PPO iteration](../tests/compat/test_rllib.py) |
| Brax, MuJoCo Playground | `returns=vs, terminated, truncated, truncation="zero", last_values=bootstrap_value` | [compute_gae](../tests/compat/test_brax.py) |
| rlax | `values=values[:-1], last_values=values[-1], dones=discounts == 0` | [GAE and λ-returns](../tests/compat/test_rlax.py) |
| verl, OpenRLHF token GAE | `time_major=False, mask=response_mask, dones` set on the last response token, `returns` or raw `advantages` | [verl](../tests/compat/test_verl.py), [OpenRLHF](../tests/compat/test_openrlhf.py) |

### MAPPO episode boundaries

With ValueNorm, denormalize the stored predictions using the same statistics as the return calculation. For `T` steps, reshape each grid to `[T, threads * agents]`. A finding at `env=e` maps back to `divmod(e, agents)`.

```python
def grid(array):
    return array.reshape(array.shape[0], -1)


timeout = grid(buffer.bad_masks[1:]) == 0
terminated = (grid(buffer.masks[1:]) == 0) & ~timeout
rule = "zero" if buffer._use_proper_time_limits else "cut"
```

Pass `terminated=terminated, truncated=timeout, truncation=rule`. An individual agent can die while team rewards continue to enter its returns. Keep those steps in GAE even when `active_masks` excludes them from the loss.

## Advantages from a group baseline

```python
from rewardcheck.grpo import check_arrays

report = check_arrays(
    rewards=scores, advantages=advantages, groups=prompt_ids, scale="group", eps=1e-6
)
assert report.ok, report
```

`rewards` holds one score per sample or trajectory and `None` where none was given. `groups` is an id per sample, or a group size when samples of a group sit next to each other. `advantages` holds one value per sample, or `[sample][token]` values with a `mask` of the response tokens.

Use booleans or exact 0/1 values for the mask. A scored row with no visible tokens still enters the baseline. For a PASS, at least one group must have two visible scores whose expected advantages can be distinguished at the available precision. A fully masked batch returns UNKNOWN. A visible contradiction can still produce FAIL even when only one sample is visible.

The checked relation is `(reward - baseline) / divisor`. `baseline` is the group mean or `"leave_one_out"`. `scale` picks the divisor: `"none"`, `"group"` for the group's standard deviation plus `eps`, `"batch"` for the standard deviation of all scores, `"pooled"` for the deviation from each group's own mean over the whole batch. `ddof=0` selects the population standard deviation. `singleton="raw"` keeps the score of a group of one.

| Trainer | Arguments | Runs against |
|---|---|---|
| TRL `GRPOTrainer` | Use [check_grpo](../README.md#put-the-exam-in-your-project), it runs the real trainer on your scorer. For stored arrays: `scale="group", eps=1e-4`, or `"batch"`, `"none"` | [17 release pairs](../tests/test_trl_inputs.py) |
| verl `grpo` | `scale="group", eps=1e-6, singleton="raw", mask=response_mask`. `scale="none"` without `norm_adv_by_std_in_grpo` | [estimators](../tests/compat/test_verl.py) |
| verl `rloo`, OpenRLHF `rloo` | `scale="none", eps=0, baseline="leave_one_out"` | [verl](../tests/compat/test_verl.py), [OpenRLHF](../tests/compat/test_openrlhf.py) |
| OpenRLHF `group_norm` | `scale="group", eps=1e-9, mask=action_mask` | [experience maker](../tests/compat/test_openrlhf.py) |
| OpenRLHF `dr_grpo` | `scale="none", eps=0` | same |
| NVIDIA NeMo RL | For a leave-one-out mean and standard deviation, use `baseline="leave_one_out", scale="leave_one_out", eps=1e-6`. With `full_group_std=True` use `scale="group"`. With normalization off use `scale="none"` | [GRPOAdvantageEstimator and prompt statistics](../tests/compat/test_nemo_rl.py) |
| ART | `scale="group", eps=0, ddof=0`. `scale="none"` without `normalize_advantages` | [compute_advantages](../tests/compat/test_agents.py) |
| Tinker cookbook | `scale="none", eps=0` | same |
| AReaL `reward_norm` | Mean and std by group: `scale="group", eps=cfg.eps`, `ddof=0` without `std_unbiased`. Std by batch: `scale="pooled"`. No std: `scale="none"`. Leave-one-out mean without std: `baseline="leave_one_out"` | [Normalization](../tests/compat/test_agents.py) |

For a baseline over the whole batch, pass `groups=len(scores)`.

With `scale="leave_one_out"` each response gets its own divisor. If the other scores are identical or only one remains, keep the raw difference. NeMo RL can lose precision when subtracting the squared mean from the mean of squares. Highly offset scores with little variation can therefore return UNKNOWN.

## Reading the result

A FAIL names the environment and step, or the group and sample. Three notes point at the usual causes.

- `advantages look standardized`: pass the raw advantages or the returns.
- `consistent when dones are read as episode starts`: the done flag sits one step away from where the call says.
- `consistent with scale=..., eps=..., baseline=..., ddof=...`: the stored values follow another convention than the declared one. An `eps` range means the scores cannot tell those constants apart.

UNKNOWN means the batch cannot decide. Typical reasons are a missing bootstrap value, groups whose scores are all equal, values too large for float32 to resolve, and advantages or returns stored as float16 or bfloat16. Copy those before the cast. Half-precision values from an autocast critic are fine.

## Not covered

- Importance-weighted estimators such as V-trace, and the per-minibatch advantages of Sample Factory's V-trace mode.
- Steps of an inactive agent in Sample Factory. Its estimator discounts the next value once more there, see the [test](../tests/compat/test_sample_factory.py).
- Brax's second output, the one-step policy advantage against the next λ-return.
- Statistics weighted by token count, such as AReaL's `adv_norm` over tokens, and per-row changes of normalization within one batch.
- Off-policy targets. DQN stays a [counterexample](../tests/test_dqn.py).

Both functions run in plain Python. Copy one representative batch before the first update. Device synchronization and host memory costs grow with the number of cells.
