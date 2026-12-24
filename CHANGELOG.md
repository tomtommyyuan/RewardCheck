# Changelog

## Unreleased

- A fully masked GRPO batch returns UNKNOWN. A PASS requires a visible group contrast above the numerical tolerance. Both array checks ignore padding and recognize half-precision results inside lists.
- GAE checks a zero target at a time limit independently of reward magnitude and bootstrap values. Ignored time-limit rewards cannot enlarge another step's precision budget.
- Added pinned upstream checks for PureJaxRL, MAPPO and NVIDIA NeMo RL. Use `baseline="leave_one_out", scale="leave_one_out"` for a mean and standard deviation computed over each response's peers.
- Added [opt-in CUDA tests](CONTRIBUTING.md#cuda-checks) for PPO, A2C, RecurrentPPO and tensor inputs.
- Check arrays from any training loop. `rewardcheck.gae.check_arrays` covers advantages from a value function, including token-level GAE with a mask. `rewardcheck.grpo.check_arrays` covers group baselines. Neither needs a framework. See [Find your trainer](docs/frameworks.md).
- `check_gae` accepts SB3 2.0.0 to 2.9.2 and any on-policy algorithm with the standard rollout buffer, with any policy, vector environment or wrapper, fresh, trained or loaded. It reads the bootstrap arguments SB3 itself used, so releases before 2.2 and RecurrentPPO are judged on the right values.
- `check_grpo` accepts TRL 1.6.0 to 1.20.0 with transformers 4.56.2 to 5.27.1, chat prompts, async scorers, several weighted scorers, extra dataset columns, `scale_rewards="batch"` and texts up to 8,192 bytes.
- TRL 1.5.1 and older score a row without any score as zero. A scorer that abstains fails there, and the report names that reading.
- A release outside the tested set runs and is labelled in the report. It is no longer refused.
- The numerical checks adapt to float32 rounding and return UNKNOWN when precision is insufficient. Advantages stored as float16 or bfloat16 give UNKNOWN.
- `REWARDCHECK_DEBUG=1` shows the exception behind an ERROR. A printed report lists at most 20 findings.
- [Upstream lanes](scripts/compat.py) run the checks against released trainers and pinned source checkouts.
- The package runs on Python 3.10 to 3.14. The trainer extras name a lower bound, `stable-baselines3>=2.0.0` and `trl>=1.6.0`.

### Initial implementation

- Check a disposable PPO or A2C rollout for inconsistent GAE at specific environments and time steps.
- Compare fixed GRPO scores with actual loss inputs, measure a zero-weight metric's effect, and optionally check a declared preference.
- Use the same pytest assertion and four report states across both entry points.
- Reproduce the tests, two repairs, blind cases and CPU benchmarks locally.

See [validation results](docs/validation/README.md) and [CPU measurements](docs/benchmarks/README.md).
