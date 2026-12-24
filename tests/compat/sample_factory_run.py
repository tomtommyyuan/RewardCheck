"""A real Sample Factory training run in serial mode. Prints what its learner gave to GAE.

    python sample_factory_run.py <train_dir> <value_bootstrap: True or False>

Sample Factory starts a helper process that imports this file again, so it is a script with
a main guard and not a test module.
"""

import json
import sys

import gymnasium as gym
from sample_factory.envs.env_utils import register_env


def make_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    return gym.make("CartPole-v1", max_episode_steps=15, render_mode=render_mode)


register_env("short_cartpole", make_env)

if __name__ == "__main__":
    from sample_factory.algo.learning import learner
    from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
    from sample_factory.train import run_rl

    seen, real = [], learner.gae_advantages
    names = ("rewards", "dones", "values", "valids", "gamma", "gae_lambda")

    def record(*args):
        advantages = real(*args)
        call = dict(zip(names, args, strict=True), advantages=advantages)
        seen.append({k: v.tolist() if hasattr(v, "tolist") else v for k, v in call.items()})
        return advantages

    learner.gae_advantages = record
    argv = f"--algo=APPO --env=short_cartpole --experiment=compat --train_dir={sys.argv[1]}"
    argv += " --device=cpu --serial_mode=True --async_rl=False --num_workers=1 --seed=3"
    argv += " --num_envs_per_worker=4 --rollout=32 --batch_size=128 --num_batches_per_epoch=1"
    argv += " --num_epochs=1 --train_for_env_steps=128 --with_wandb=False"
    argv += f" --value_bootstrap={sys.argv[2]}"
    parser, _ = parse_sf_args(argv=argv.split())
    status = run_rl(parse_full_cfg(parser, argv.split()))
    print("CALL " + json.dumps({"status": int(status), "first": seen[0]}))
