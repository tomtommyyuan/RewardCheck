# Changelog

## Unreleased

### Array checks

- Check GAE and returns directly with [`rewardcheck.gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function). Pass time limits, bootstrap values and padding masks for single-agent, multi-agent and token rollouts.
- Check group baselines with [`rewardcheck.grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline). Use `baseline="leave_one_out", scale="leave_one_out"` to compute both the mean and standard deviation over each sample's peers.
- Both checks accept lists, NumPy arrays, JAX arrays and Torch tensors without importing a trainer.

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
- Tested the base package on Python 3.10 through 3.14. The optional dependencies start at `stable-baselines3>=2.0.0` and `trl>=1.6.0`.
- Adopted the [Apache License 2.0](LICENSE). Both the wheel and source distribution include the license and README metadata.
- Added a [trainer guide](docs/README.md), [security guidance](SECURITY.md) and issue forms for bug reports and framework requests.

### Initial implementation

- Check a disposable PPO or A2C rollout for inconsistent advantages at specific environments and time steps.
- Compare fixed GRPO scores with actual loss inputs, test a zero-weight metric and check a declared preference.
- Use the same pytest assertion and four report states across both adapters.
- Record [internal blind cases](docs/validation/README.md) and [installed CPU timings](docs/benchmarks/README.md).
