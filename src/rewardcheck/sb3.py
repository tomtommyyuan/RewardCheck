"""Check the first rollout of a fresh, disposable SB3 model."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from ._state import preserve_state
from .gae import check_batch
from .report import Finding, Report


def _stop(reason: str, status: str = "ERROR") -> Report:
    return Report((Finding(status, "rollout", reason=reason),), "SB3 preflight")


def _digest(model: Any) -> bytes:
    digest = sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.digest()


def check_gae(make_model: Callable[[], Any], *, callbacks: Sequence[Any] = ()) -> Report:
    """Run exactly one fresh rollout and check stored, unnormalized GAE.

    Provide a factory for a short local simulation. We close its environment
    even on failure. The supplied callbacks run before the final observer.
    This stops before training, so on_training_end hooks may not run.
    """
    try:
        if version("stable-baselines3") != "2.7.0":
            return _stop("requires stable-baselines3 2.7.0", "UNKNOWN")
        with preserve_state(), ExitStack() as lifetime:
            if any(getattr(cb, "n_calls", 0) for cb in callbacks):
                return _stop("provide fresh callbacks")
            model = make_model()
            env = model.get_env()
            if env is None:
                return _stop("missing simulation environment", "UNKNOWN")
            lifetime.callback(_close, model, env)
            return _collect(model, callbacks, lifetime)
    except (ImportError, PackageNotFoundError):
        return _stop("check the optional SB3 dependencies")
    except Exception:  # noqa: BLE001 - never expose private callback errors
        return _stop("check the model factory, callbacks and environment cleanup")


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


def _collect(model: Any, callbacks: Sequence[Any], lifetime: ExitStack) -> Report:
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.buffers import RolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.vec_env import DummyVecEnv
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    if type(model) not in (PPO, A2C):
        return _stop("requires standard PPO or A2C", "UNKNOWN")
    buffer = model.rollout_buffer
    if not (
        type(model.policy) is ActorCriticPolicy
        and model.device.type == "cpu"
        and type(model.get_env()) is DummyVecEnv
        and type(buffer) is RolloutBuffer
        and model.num_timesteps == 0
        and model._n_updates == 0
        and buffer.gamma == model.gamma
        and buffer.gae_lambda == model.gae_lambda
    ):
        return _stop("use fresh CPU PPO/A2C, MlpPolicy, DummyVecEnv and standard GAE", "UNKNOWN")

    env = model.get_env()
    settings = (model.gamma, model.gae_lambda, model.n_envs, model.n_steps)
    protected = {id(p) for p in model.policy.parameters()}

    class Captured(Exception):
        pass

    class Observer(BaseCallback):  # type: ignore[misc]
        result: Report | None = None

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            # SB3 ignores this callback's return value. Leave before train().
            if self.result is not None:
                raise RuntimeError("repeated rollout callback")
            self.result = _snapshot(model, env, buffer, settings, self.locals)
            raise Captured

    attempts = 0

    def block(opt: Any, *args: Any) -> None:
        nonlocal attempts
        if not any(id(p) in protected for group in opt.param_groups for p in group["params"]):
            return
        attempts += 1
        raise RuntimeError("optimizer step blocked")

    observer = Observer()
    before = _digest(model)
    optimizer = model.policy.optimizer
    guard = register_optimizer_step_pre_hook(block)
    try:
        model.learn(model.n_steps * model.n_envs, callback=[*callbacks, observer])
    except Captured:
        pass
    except Exception:  # noqa: BLE001 - never expose private callback errors
        return _stop("optimizer step blocked" if attempts else "rollout interrupted")
    else:
        return _stop("rollout ended before the observer ran")
    finally:
        try:
            lifetime.close()
        finally:
            guard.remove()
    if (
        attempts
        or model._n_updates
        or before != _digest(model)
        or optimizer is not model.policy.optimizer
    ):
        return _stop("cannot verify zero parameter updates")
    if observer.result is None or observer.n_calls != settings[3]:
        return _stop("expected one complete rollout")
    return observer.result


def _snapshot(
    model: Any, env: Any, buffer: Any, settings: tuple[Any, ...], last: dict[str, Any]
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
    if "dones" not in last or "values" not in last:
        return _stop("missing final dones or values", "UNKNOWN")
    result = check_batch(
        rewards=buffer.rewards.tolist(),
        values=buffer.values.tolist(),
        advantages=buffer.advantages.tolist(),
        episode_starts=buffer.episode_starts.tolist(),
        last_dones=last["dones"].tolist(),
        last_values=last["values"].detach().cpu().flatten().tolist(),
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_steps=model.n_steps,
        n_envs=model.n_envs,
    )
    return Report(result.findings, f"{result.boundary}, SB3 2.7.0 {type(model).__name__} CPU")
