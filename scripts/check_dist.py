"""Check a local wheel and sdist from a clean build. Requires uv and Python 3.11."""

import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

SMOKE = """
import importlib.metadata as md
import importlib.util as util
import sys
from pathlib import Path
import rewardcheck, rewardcheck.sb3, rewardcheck.trl
assert Path(rewardcheck.__file__).is_relative_to(sys.prefix)
assert all('extra ==' in req for req in md.requires('rewardcheck') or ())
for name in ('torch', 'stable_baselines3', 'trl', 'transformers'):
    assert util.find_spec(name) is None, name
"""


def check(file):
    if file.suffix == ".whl":
        with zipfile.ZipFile(file) as wheel:
            paths = wheel.namelist()
    else:
        with tarfile.open(file) as sdist:
            paths = [path.split("/", 1)[-1] for path in sdist.getnames()]
    expected = {p.name for p in Path("src/rewardcheck").glob("*.py")}
    assert {Path(p).name for p in paths if p.endswith(".py")} == expected
    for path in paths:
        if path.startswith(("rewardcheck/", "src/rewardcheck/")):
            assert path.endswith(".py")
        elif ".dist-info/" not in path:
            assert path in {".gitignore", "pyproject.toml", "PKG-INFO"}
    with tempfile.TemporaryDirectory() as root:
        python = Path(root, "env/bin/python")
        subprocess.run(["uv", "venv", "--python", "3.11", "env"], check=True, cwd=root)
        subprocess.run(
            ["uv", "pip", "install", "--python", python, file.resolve()], check=True, cwd=root
        )
        subprocess.run([python, "-I", "-c", SMOKE], check=True, cwd=root)
    print("Verified", file)


if __name__ == "__main__":
    for pattern in ("*.whl", "*.tar.gz"):
        (artifact,) = Path("dist").glob(pattern)
        check(artifact)
