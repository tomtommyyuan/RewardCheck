"""Check the first rollout of a disposable SB3 on-policy model."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from ._state import preserve_state
from .gae import check_arrays
from .report import Finding, Report, debugging

# Releases on which the SB3 lane ran. Other releases still run and the report says so.
TESTED = (
    *("2.0.0", "2.1.0", "2.2.1", "2.3.2", "2.4.1", "2.5.0"),
    *("2.6.0", "2.7.0", "2.7.1", "2.8.0", "2.9.0", "2.9.2"),
)
_DEBUG = "set REWARDCHECK_DEBUG=1 to see it"


def _stop(reason: str, status: str = "ERROR") -> Report:
    return Report((Finding(status, "rollout", reason=reason),), "SB3 preflight")


def _digest(model: Any) -> bytes:
    digest = sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.digest()


def check_gae(make_model: Callable[[], Any], *, callbacks: Sequence[Any] = ()) -> Report:
    """Run exactly one rollout and check the stored, unnormalized GAE.

    Provide a factory for a short local simulation. We close its environment
    even on failure. The supplied callbacks run before the final observer.
    This stops before training, so on_training_end hooks may not run.
    Covers PPO, A2C and the other on-policy algorithms that keep the standard
    GAE of the rollout buffer, with any policy, vectorized environment and wrapper.
    """
    try:
        release = version("stable-baselines3")
        import stable_baselines3  # noqa: F401
    except (ImportError, PackageNotFoundError):
        return _stop("check the optional SB3 dependencies")
    try:
        with preserve_state(), ExitStack() as lifetime:
            if any(getattr(cb, "n_calls", 0) for cb in callbacks):
                return _stop("provide fresh callbacks")
            model = make_model()
            env = model.get_env()
            if env is None:
                return _stop("missing simulation environment", "UNKNOWN")
            lifetime.callback(_close, model, env)
            return _collect(model, callbacks, lifetime, release)
    except Exception as error:
        if debugging():
            raise
        where = "the model factory, callbacks or environment cleanup"
        return _stop(f"{type(error).__name__} in {where}, {_DEBUG}")


def _close(model: Any, original: Any) -> None:
    from stable_baselines3.common.vec_env import VecEnvWrapper

    current = model.get_env()
    parent = current
    while isinstance(parent, VecEnvWrapper) and parent is not original:
        parent = parent.venv
    try:
        if current is not None:
            current.close()
    finally:
        if parent is not original:
            original.close()


def _collect(model: Any, callbacks: Sequence[Any], lifetime: ExitStack, release: str) -> Report:
    from stable_baselines3.common.buffers import RolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    buffer = getattr(model, "rollout_buffer", None)
    if not isinstance(model, OnPolicyAlgorithm) or not isinstance(buffer, RolloutBuffer):
        return _stop("requires an on-policy SB3 algorithm with a rollout buffer", "UNKNOWN")
    name = "compute_returns_and_advantage"
    if getattr(type(buffer), name) is not getattr(RolloutBuffer, name) or name in vars(buffer):
        return _stop("custom advantage computation, standard GAE does not apply", "UNKNOWN")
    if buffer.gamma != model.gamma or buffer.gae_lambda != model.gae_lambda:
        return _stop("the rollout buffer does not share the model's gamma and lambda", "UNKNOWN")

    env = model.get_env()
    settings = (model.gamma, model.gae_lambda, model.n_envs, model.n_steps)
    protected = {id(p) for p in model.policy.parameters()}
    # The bootstrap inputs are read from the computation itself. Callback locals are stale
    # in SB3 before 2.2 and in RecurrentPPO. calls[:own[0]] are the calls SB3 made on its
    # own, before any rollout-end callback could recompute with other inputs.
    calls: list[tuple[list[float], list[bool]]] = []
    own: list[int] = []
    compute = buffer.compute_returns_and_advantage

    def record(last_values: Any, dones: Any) -> None:
        compute(last_values=last_values, dones=dones)
        final = last_values.detach().cpu().flatten().tolist()
        calls.append((final, [bool(done) for done in dones]))

    class Captured(Exception):
        pass

    class Mark(BaseCallback):  # type: ignore[misc]
        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            own.append(len(calls))

    class Observer(BaseCallback):  # type: ignore[misc]
        result: Report | None = None

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            # SB3 ignores this callback's return value. Leave before train().
            if self.result is not None:
                raise RuntimeError("repeated rollout callback")
            self.result = _snapshot(model, env, buffer, settings, calls[: sum(own[:1])])
            raise Captured

    attempts = 0

    def block(opt: Any, *args: Any) -> None:
        nonlocal attempts
        if not any(id(p) in protected for group in opt.param_groups for p in group["params"]):
            return
        attempts += 1
        raise RuntimeError("optimizer step blocked")

    observer = Observer()
    before = _digest(model), model._n_updates, getattr(model.policy, "optimizer", None)
    guard = register_optimizer_step_pre_hook(block)
    setattr(buffer, name, record)
    try:
        model.learn(model.n_steps * model.n_envs, callback=[Mark(), *callbacks, observer])
    except Captured:
        pass
    except Exception as error:
        if debugging():
            raise
        if attempts:
            return _stop("optimizer step blocked")
        return _stop(f"rollout interrupted by {type(error).__name__}, {_DEBUG}")
    else:
        return _stop("rollout ended before the observer ran")
    finally:
        vars(buffer).pop(name, None)
        try:
            lifetime.close()
        finally:
            guard.remove()
    after = _digest(model), model._n_updates, getattr(model.policy, "optimizer", None)
    if attempts or before[:2] != after[:2] or before[2] is not after[2]:
        return _stop("cannot verify zero parameter updates")
    if observer.result is None or observer.n_calls != settings[3]:
        return _stop("expected one complete rollout")
    label = f"SB3 {release} {type(model).__name__} {model.device.type.upper()}"
    if release not in TESTED:
        label += ", release outside the tested set"
    return Report(observer.result.findings, f"{observer.result.boundary}, {label}")


def _snapshot(
    model: Any,
    env: Any,
    buffer: Any,
    settings: tuple[Any, ...],
    calls: list[tuple[list[float], list[bool]]],
) -> Report:
    if model.get_env() is not env or settings != (
        model.gamma,
        model.gae_lambda,
        model.n_envs,
        model.n_steps,
    ):
        return _stop("environment or rollout configuration replaced", "UNKNOWN")
    if buffer is not model.rollout_buffer or not buffer.full or buffer.generator_ready:
        return _stop("expected a complete, unshuffled rollout", "UNKNOWN")
    if buffer.gamma != model.gamma or buffer.gae_lambda != model.gae_lambda:
        return _stop("GAE configuration changed during rollout", "UNKNOWN")
    if not calls:
        return _stop("the advantage computation was not observed", "UNKNOWN")
    last_values, last_dones = calls[-1]
    return check_arrays(
        rewards=buffer.rewards,
        values=buffer.values,
        advantages=buffer.advantages,
        episode_starts=buffer.episode_starts,
        last_dones=last_dones,
        last_values=last_values,
        gamma=float(model.gamma),
        gae_lambda=float(model.gae_lambda),
        source="SB3 rollout end",
    )
