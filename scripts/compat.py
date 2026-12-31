"""Run RewardCheck against real upstream training code, one isolated environment per lane.

    python scripts/compat.py                  list the lanes
    python scripts/compat.py zoo cleanrl      run some of them
    python scripts/compat.py sb3 trl          run a whole release matrix
    python scripts/compat.py all

A lane pins the upstream releases it is about. Their dependencies resolve freely and the
versions in use are printed. Environments and source checkouts live in .compat/, which git
ignores. The first run of a lane needs uv, git and network access. Skipped tests fail a lane.
"""

import os
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".compat"
sys.path.insert(0, str(ROOT / "src"))

from rewardcheck._runner import TESTED as TRL_TESTED
from rewardcheck.sb3 import TESTED as SB3_TESTED

TORCH = "torch==2.16.0"
RAY = ["ray==2.61.0", "numpy==2.4.6"]
VERL = ["tensordict==0.15.7", "hydra-core==1.3.8", "transformers==5.27.1", "einops==0.8.2"]
# checkout: (repository, commit, environment variable that tells the tests where it is)
Source = tuple[str, str, str]
CLEANRL: Source = (
    "https://github.com/vwxyzjn/cleanrl",
    "fe8d8a03c41a7ef5b523e2e354bd01c363e786bb",
    "CLEANRL_DIR",
)
PUREJAXRL: Source = (
    "https://github.com/luchris429/purejaxrl",
    "31756b197773a52db763fdbe6d635e4b46522a73",
    "PUREJAXRL_DIR",
)
MAPPO: Source = (
    "https://github.com/marlbenchmark/on-policy",
    "de66d7a4b23fac2513f56f96f73b3f5cb96695ac",
    "MAPPO_DIR",
)
NEMO_RL: Source = (
    "https://github.com/NVIDIA-NeMo/RL",
    "1a007c23139f15ce98f6e39ab6fabf5a783031ca",
    "NEMO_RL_DIR",
)
# OpenRLHF #1383 gave uniform reward groups zero advantage. The second commit is its parent.
OPENRLHF: list[Source] = [
    (
        "https://github.com/OpenRLHF/OpenRLHF",
        "69686e5d108af8dfa7f8bcdbd9b5f741b1591a71",
        "OPENRLHF_DIR",
    ),
    (
        "https://github.com/OpenRLHF/OpenRLHF",
        "8b0f3f2e5e4fa6193159b9d8c1c98f0ffc70341b",
        "OPENRLHF_OLD_DIR",
    ),
]
AGENTS: list[Source] = [
    ("https://github.com/OpenPipe/ART", "2a61c2604f1be1128793a31a541f97d9b7781d68", "ART_DIR"),
    (
        "https://github.com/thinking-machines-lab/tinker-cookbook",
        "24711a0899b5a20d8bae6b1b5acf48379af05056",
        "TINKER_COOKBOOK_DIR",
    ),
    (
        "https://github.com/inclusionAI/AReaL",
        "f5abfc05552b19eeffb27fae8d735dff5d2a7c46",
        "AREAL_DIR",
    ),
]
# Check the capture patch before and after upstream added multimodal prompts.
VERL_MAIN: Source = (
    "https://github.com/verl-project/verl",
    "8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3",
    "VERL_DIR",
)
VERL_MULTIMODAL: Source = (
    "https://github.com/verl-project/verl",
    "5b337616684d54adbecea4186599725c6c9ce13b",
    "VERL_DIR",
)
# verl #2543 made the Megatron actor mask its policy loss with the response mask, which leaves
# tool results out, instead of the attention mask. The second commit is its parent.
VERL_TOOLS: list[Source] = [
    (
        "https://github.com/verl-project/verl",
        "96b730bbed80292a439f0c0057d3920ab8b28d52",
        "VERL_TOOLS_DIR",
    ),
    (
        "https://github.com/verl-project/verl",
        "da2ab088d9fbde5ae6f07f3ac36fb68746f1581f",
        "VERL_TOOLS_OLD_DIR",
    ),
]
SLIME: Source = (
    "https://github.com/THUDM/slime",
    "7acc88139631af1678dddb2abf7430c29135d26e",
    "SLIME_DIR",
)
ZOO = [
    *("rl_zoo3==2.9.2", "sb3-contrib==2.9.2", "gymnasium[atari,box2d,mujoco]==1.4.0"),
    *("opencv-python-headless==5.1.0.95", "minigrid==3.3.0", "pybullet==3.2.7"),
    *("pybullet_envs_gymnasium", TORCH),
]
OLD = ["gymnasium[mujoco]==0.29.1", "mujoco==3.17.0", "torch==2.4.1", "numpy==1.26.4"]

# lane: (python, pytest selection, package groups installed in order, checkouts)
Lane = tuple[str, list[str], list[list[str]], list[Source]]


def upstream(
    name: str, *packages: str, python: str = "3.11", sources: tuple[Source, ...] = ()
) -> Lane:
    """A lane that runs one file of tests/compat/ against the named upstream packages."""
    selection = ["-m", "compat", f"tests/compat/test_{name}.py"]
    return python, selection, [list(packages)], list(sources)


LANES: dict[str, Lane] = {
    # the package alone, no training framework installed
    **{
        f"base-python-{python}": (python, [], [], []) for python in ("3.10", "3.12", "3.13", "3.14")
    },
    # the newest SB3 on other interpreters, torch 2.14.1 is the last release with Python 3.10 wheels
    **{
        f"sb3-{SB3_TESTED[-1]}-python-{python}": (
            python,
            ["-m", "sb3 and not pinned"],
            [[f"stable-baselines3=={SB3_TESTED[-1]}", torch]],
            [],
        )
        for python, torch in (
            ("3.10", "torch==2.14.1"),
            ("3.12", TORCH),
            ("3.13", TORCH),
            ("3.14", TORCH),
        )
    },
    **{
        f"sb3-{release}": (
            "3.11",
            ["-m", "sb3 and not pinned"],
            [[f"stable-baselines3=={release}", TORCH]],
            [],
        )
        for release in SB3_TESTED
    },
    **{
        f"trl-{trl}-transformers-{hub}": (
            "3.11",
            ["-m", "trl and not pinned"],
            [[f"trl=={trl}", f"transformers=={hub}", "accelerate==1.16.0", TORCH]],
            [],
        )
        for trl, hub in (pair.split() for pair in TRL_TESTED)
    },
    # the newest releases that still install on Python 3.10
    "trl-1.14.2-transformers-5.20.2-python-3.10": (
        "3.10",
        ["-m", "trl and not pinned"],
        [["trl==1.14.2", "transformers==5.20.2", "accelerate==1.15.0", "torch==2.14.1"]],
        [],
    ),
    "trl-1.20.0-transformers-5.27.1-python-3.13": (
        "3.13",
        ["-m", "trl and not pinned"],
        [["trl==1.20.0", "transformers==5.27.1", "accelerate==1.16.0", TORCH]],
        [],
    ),
    # the last release that scores an abstention as zero, the report has to say so
    "trl-1.5.1-abstention": (
        "3.11",
        ["-m", "compat", "tests/compat/test_trl_abstention.py"],
        [["trl==1.5.1", "transformers==4.57.6", "accelerate==1.16.0", TORCH]],
        [],
    ),
    # the last release whose packing dropped the assistant mask, the report has to name the tokens
    "trl-0.19.1-packing": (
        "3.11",
        ["-m", "compat", "tests/compat/test_trl_packing.py"],
        [["trl==0.19.1", "transformers==4.57.6", "accelerate==1.16.0", TORCH]],
        [],
    ),
    # classic control, Atari, MuJoCo and robotics
    "zoo": ("3.11", ["-m", "compat", "tests/compat/test_zoo.py"], [["swig"], ZOO], []),
    "cleanrl": upstream(
        "cleanrl", *OLD, "tyro==1.0.17", "tensorboard==2.22.0", python="3.10", sources=(CLEANRL,)
    ),
    "rsl_rl": upstream("rsl_rl", "rsl-rl-lib==6.1.0", TORCH),
    "rl_games": upstream("rl_games", "rl-games==1.6.5", TORCH),
    "skrl": upstream("skrl", "skrl==2.1.2", "gymnasium==1.4.0", TORCH),
    "torchrl": upstream(
        "torchrl", "torchrl==0.15.0", "tensordict==0.15.7", "gymnasium==1.4.0", TORCH
    ),
    "tianshou": upstream("tianshou", "tianshou==2.1.0", TORCH),
    "sample_factory": upstream("sample_factory", "sample-factory==2.2.1", TORCH),
    "rllib": upstream("rllib", "ray[rllib]==2.61.0", TORCH),
    "brax": upstream("brax", "brax==0.14.2", "jax==0.10.2"),
    "rlax": upstream("rlax", "rlax==0.1.9", "jax==0.10.2"),
    "purejaxrl": upstream("purejaxrl", "jax==0.10.2", sources=(PUREJAXRL,)),
    "mappo": upstream(
        "mappo", TORCH, "numpy==2.4.6", "gymnasium==1.4.0", "absl-py==2.5.1", sources=(MAPPO,)
    ),
    # language models and agents
    "verl": upstream("verl", "verl==0.10.0", TORCH),
    "verl_capture": upstream("verl_capture", TORCH, *RAY, *VERL, sources=(VERL_MAIN,)),
    "verl_capture-5b33761": upstream(
        "verl_capture", TORCH, *RAY, *VERL, sources=(VERL_MULTIMODAL,)
    ),
    # the tool agent loop and the slices of the policy loss, before and after the mask fix
    "verl_tools": upstream(
        "verl_tools",
        TORCH,
        "numpy==2.4.6",
        "transformers==5.27.1",
        "tensordict==0.15.7",
        sources=tuple(VERL_TOOLS),
    ),
    "slime": upstream("slime", TORCH, *RAY, "httpx==0.29.0", "omegaconf==2.4.0", sources=(SLIME,)),
    "nemo_rl": upstream("nemo_rl", TORCH, "numpy==2.4.6", sources=(NEMO_RL,)),
    "openrlhf": upstream("openrlhf", TORCH, "numpy==2.4.6", sources=tuple(OPENRLHF)),
    "agents": upstream("agents", TORCH, "numpy==2.4.6", sources=tuple(AGENTS)),
}
SHOWN = "stable-baselines3 sb3-contrib rl-zoo3 gymnasium trl transformers accelerate torch numpy"
SHOWN += " rsl-rl-lib rl-games skrl torchrl tensordict tianshou sample-factory ray brax jax rlax"
SHOWN += " mujoco verl"


def sh(*args: str, **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=True, text=True, **kwargs)  # type: ignore[call-overload]


def checkout(url: str, commit: str) -> Path:
    """Upstream source at one exact commit, kept apart from this repository's own code."""
    target = CACHE / "src" / f"{url.rsplit('/', 1)[-1].lower()}-{commit[:12]}"
    git = ("git", "-C", str(target))

    def head() -> str:
        if not (target / ".git").exists():
            return ""
        done = subprocess.run(
            [*git, "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        )
        return done.stdout.strip()

    if head() != commit:
        target.mkdir(parents=True, exist_ok=True)
        sh(*git, "init", "--quiet")
        sh(*git, "fetch", "--quiet", "--depth", "1", url, commit)
        sh(*git, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    if head() != commit:
        raise SystemExit(f"{target} is at {head()}, expected {commit}")
    return target


def run(name: str) -> tuple[bool, str]:
    python_version, selection, groups, sources = LANES[name]
    venv = CACHE / f"venv-{name}"
    python = venv / "bin" / "python"
    if not python.exists():
        sh("uv", "venv", "--quiet", "--python", python_version, str(venv))
    install = ("uv", "pip", "install", "--quiet", "--python", str(python))
    for group in [*groups, ["pytest==9.2.0"]]:
        sh(*install, "--torch-backend", "cpu", *group)
    sh(*install, "--no-deps", "-e", str(ROOT))
    frozen = sh("uv", "pip", "freeze", "--python", str(python), capture_output=True).stdout
    wanted = SHOWN.split()
    versions = [line for line in frozen.splitlines() if line.split("==")[0].lower() in wanted]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TRL_EXPERIMENTAL_SILENCE": "1",
        "GIT_PYTHON_REFRESH": "quiet",  # rsl_rl imports GitPython, which needs no git here
    }
    for url, commit, variable in sources:
        env[variable] = str(checkout(url, commit))
    xml = CACHE / f"results-{name}.xml"
    xml.unlink(missing_ok=True)
    command = [str(python), "-m", "pytest", "-q", *selection, "-p", "no:cacheprovider"]
    started = time.perf_counter()
    done = subprocess.run([*command, f"--junitxml={xml}"], cwd=ROOT, env=env, check=False)
    cases = ElementTree.parse(xml).findall(".//testcase") if xml.exists() else []
    skipped = sum(case.find("skipped") is not None for case in cases)
    ok = done.returncode == 0 and bool(cases) and not skipped
    seconds = time.perf_counter() - started
    summary = f"{len(cases)} tests, {skipped} skipped, {seconds:.0f} s, {' '.join(versions)}"
    return ok, summary


def main(wanted: list[str]) -> None:
    if not wanted:
        print("\n".join(LANES))
        return
    names = [
        name for name in LANES if "all" in wanted or name in wanted or name.split("-")[0] in wanted
    ]
    unknown = [
        w for w in wanted if w != "all" and not any(n == w or n.split("-")[0] == w for n in LANES)
    ]
    if unknown:
        raise SystemExit(f"unknown lane: {' '.join(unknown)}")
    results = {}
    for name in names:
        try:
            results[name] = run(name)
        except subprocess.CalledProcessError as error:  # one lane must not hide the others
            results[name] = False, f"environment could not be built: {error.cmd[1:4]}"
    print()
    for name, (ok, summary) in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {summary}")
    if not all(ok for ok, _ in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
