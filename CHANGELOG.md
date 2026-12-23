# Changelog

## Unreleased

- Check a disposable PPO or A2C rollout for inconsistent GAE at specific environments and time steps.
- Compare fixed GRPO scores with actual loss inputs, measure a zero-weight metric's effect, and optionally check a declared preference.
- Use the same pytest assertion and four report states across both entry points.
- Reproduce the tests, two repairs, blind cases and CPU benchmarks locally.

See [validation results](docs/validation/README.md) and [CPU measurements](docs/benchmarks/README.md).
