"""Preserve RNGs across the first framework import as well as the actual run."""

import os
import random
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager


@contextmanager
def preserve_state() -> Iterator[None]:
    with ExitStack() as stack:
        stack.callback(random.setstate, random.getstate())
        for key in ("TORCHINDUCTOR_CACHE_DIR", "ACCELERATE_MIXED_PRECISION", "ACCELERATE_USE_CPU"):
            if key in os.environ:
                stack.callback(os.environ.__setitem__, key, os.environ[key])
            else:
                stack.callback(os.environ.pop, key, None)
        import numpy as np

        stack.callback(np.random.set_state, np.random.get_state())
        import torch

        stack.callback(torch.random.set_rng_state, torch.random.get_rng_state())
        if torch.backends.mps.is_available():
            stack.callback(torch.mps.set_rng_state, torch.mps.get_rng_state())
        if torch.cuda.is_initialized():
            stack.callback(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())
        yield
