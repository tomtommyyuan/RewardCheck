# Changelog

## Unreleased

### Token supervision and label alignment

- [Check which tokens a loss learns](docs/token-supervision.md) with `supervision.check_tokens`. Record the source of every token before the batch exists, then read the label IDs, the IDs of the inputs behind their logits and the mask where the loss is reduced. A failure names the sample, the message and the token offsets, for example a tool result inside a policy loss.
- `label_alignment` checks that each label is the recorded token and is predicted from the token before it in its own sample, from whichever of the two is recorded. IDs under an upstream mask or the attention mask are compared on their own and leave `membership` at `UNKNOWN`.
- The [SFT tests](tests/test_trl_sft.py) trace the labels of TRL's `SFTTrainer` through padding, truncation and packing. Two opt-in lanes run fixed upstream bugs. [TRL 0.19.1](tests/compat/test_trl_packing.py) dropped the assistant mask when it packed a dataset, and [verl's Megatron actor](tests/compat/test_verl_tools.py) trained on tool results before its mask fix.

### Action support and optimizer ownership

- [Check accepted actions](docs/action-support-and-optimizer.md#check-the-mask-used-to-sample-an-action) against independent rules, sampler masks and forbidden probability mass with `support.check_arrays`.
- [Check optimizer groups](docs/action-support-and-optimizer.md#check-which-optimizer-owns-each-parameter) by parameter identity with `optimizer.check_parameters`. Optional checks compare per-owner step counts and frozen values across an update.

### First-rollout checks and project tests

- Check raw GAE and returns in an existing SB3 PPO or A2C run with [FirstRollout](docs/integration.md#stable-baselines3). The original rollout callbacks run before the final comparison.
- Enable [CheckedPPO](docs/integration.md#rsl-rl) through the standard RSL-RL 6.1.0 algorithm configuration. Both live adapters report once and can block the first update in strict mode.
- Use `sb3.check_rollout` to run the same buffer checks in pytest. Both paths read masked values consumed by SB3 and preserve the bootstrap before callbacks can rewrite it.
- Inspect `report.coverage` or [require evidence](docs/integration.md#require-evidence-for-a-particular-check) in live runs. RSL-RL validates full tensor shapes before sampling and reports whether a timeout adjustment was observed and verified.
- Call `report.assert_ok()` in tests and optionally require named coverage. [Downstream templates](examples/integration/README.md) cover SB3, TRL, reward terms and a CleanRL training loop.

### Reward terms and parallel rollouts

- Inspect signed contributions and compare each step with the recorded total using [`terms`](docs/robotics.md). Independent event flags can catch a missing payment even when the total and its components agree.
- Measure how removing each term changes raw advantages on a fixed rollout with `sensitivity.check_arrays`.
- Match actor and buffer observations by action ID, check right padding against trajectory lengths and audit the IDs, weights and denominator a loss consumed with `rollout`.

### Array checks

- Check GAE and returns directly with [`rewardcheck.gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function). Pass time limits, bootstrap values and padding masks for single-agent, multi-agent and token rollouts.
- Check group baselines with [`rewardcheck.grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline). Use `baseline="leave_one_out", scale="leave_one_out"` to compute both the mean and standard deviation over each sample's peers.
- Both checks accept lists, NumPy arrays, JAX arrays and Torch tensors without importing a trainer.

### Log probability parity

- Replay a paired Qwen3 example offline with `rewardcheck parity demo`. Reports separate score agreement, sampling evidence and loss correction. A mean-ratio shift alone now gives UNKNOWN. Use `selected=True` for responses retained by outcome.
- Rebuild calibrated limits with distinct `run_id` values to detect reused captures. Old limits remain readable. Use `baseline --holdout` to check new healthy data before saving or `check --max-gap` with manual limits to bound a single token.
- Repeat `check` and `plan` to migrate previous worklists. Plan format 2 binds the recorded inputs, pre-update evidence, repeats and limits. Python plans also check in-memory captures and repeats against the saved measurements. Contradictory repeats block replay certification even when they affect only one slice, stretch or bucket.
- Require both score columns, compare the full verl forward including missing prompts, check active weight versions and preserve anonymous token equality when sharing. Review retained evidence before posting a case.
- Accept NumPy integer prompt lengths and update counts when checking and saving parity captures.
- Correction checks compare `keep` in the ratio domain and verl’s `inverse_keep` in the log domain. A single correction precision must explain the full batch. Invalid masks and weights fail, and small weights use relative error.

- Compare the inference engine's log probability of every sampled token with the trainer's using [`rewardcheck.parity`](docs/parity.md) or `rewardcheck parity check`. The report names the first token out of limits in each response and the next measurement to take.
- A pass needs evidence. Missing weight versions, copied scores, sampling options that are not raw, uncalibrated limits, too few prompts and a mask that hides disagreeing tokens return `UNKNOWN`.
- Read batches from verl, slime or plain arrays. An [opt-in patch](patches/verl-capture.patch) lets verl's own diagnostic script save a capture.
- `rewardcheck parity plan` proposes the experiments that would separate the remaining causes, and `verify` judges recorded trials. A routing replay recipe is written only after it passed every constraint, including a reversal and a real update. The limits are fixed before the first trial. No command starts a process.
- Raw scores can be compared with those after temperature and filters. Only that shows tokens which the engine drew from another policy than the one it recorded.
- `parity.check_correction` recomputes truncated importance weights and rejection masks from the scores and compares them with what the loss received.
- `rewardcheck parity share` copies a case without token IDs, options and your names for samples, prompts and buckets. The copy gives the same verdict.
- A run whose options differ from those of the job says so in its report.
- Tested on upstream code from before and after [70 real fixes](docs/validation/parity-bugs.md), on a [live vLLM engine](docs/validation/parity.md#a-live-engine) and on injected faults.

### Trainer adapters

- [Stable-Baselines3](docs/README.md#stable-baselines3) now captures the bootstrap arguments used by the trainer. This covers releases before 2.2 and RecurrentPPO. The adapter accepts fresh, trained and loaded on-policy models with the standard rollout computation. Tested releases span 2.0.0 to 2.9.2.
- [TRL](docs/README.md#trl) now accepts chat prompts, asynchronous scorers, weighted reward functions, extra columns, batch scaling and fields up to 8,192 UTF-8 bytes. The tested combinations span TRL 1.6.0 to 1.20.0 and Transformers 4.56.2 to 5.27.1.
- Other trainer releases can run with a version warning. The TRL report flags a known difference in how 1.5.1 handles rows with no score.

### Numerical checks and reports

- A fully masked group batch returns `UNKNOWN`. A pass requires at least one visible contrast above the numerical tolerance.
- GAE checks a zero target at a time limit independently of the reward magnitude and bootstrap value. Ignored rewards cannot inflate the rounding allowance at other steps.
- The checks account for float32 rounding and return `UNKNOWN` when precision is insufficient. The array checks also detect float16 and bfloat16 results inside lists.
- Printed reports show at most 20 findings. Use `report.findings` for the full list and `REWARDCHECK_DEBUG=1` to investigate an exception locally.

### Testing and packaging

- Added [upstream checks](CONTRIBUTING.md#check-against-upstream-code) for PureJaxRL, MAPPO and NVIDIA NeMo RL, and [opt-in CUDA tests](CONTRIBUTING.md#cuda-checks) for PPO, A2C, RecurrentPPO and tensor inputs.
- The package now installs a `rewardcheck` command. Separate Python source budgets allow 2,100 lines for core and CLI and 4,150 for parity.
- Tested the base package on Python 3.10 through 3.14. The optional dependencies start at `stable-baselines3>=2.0.0` and `trl>=1.6.0`.
- Adopted the [Apache License 2.0](LICENSE). Both the wheel and source distribution include the license and README metadata.
- Added a [trainer guide](docs/README.md), [security guidance](SECURITY.md) and issue forms for bug reports and framework requests.

### Initial implementation

- Check a disposable PPO or A2C rollout for inconsistent advantages at specific environments and time steps.
- Compare fixed GRPO scores with actual loss inputs, test a zero-weight metric and check a declared preference.
- Use the same pytest assertion and four report states across both adapters.
- Record [internal blind cases](docs/validation/README.md) and [installed CPU timings](docs/benchmarks/README.md).
