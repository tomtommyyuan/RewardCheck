"""Framework-free conversion and validation for scalar rollout grids."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

Grid = list[list[Any]]


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _cell_problem(x: Any, flag: bool) -> tuple[str, str]:
    """Return (status, reason) for an invalid cell, or ("", "") when it is usable."""
    if flag and isinstance(x, bool):
        return "", ""
    if not _is_num(x):
        return "UNKNOWN", "is not a number"
    if not _finite(x):
        return "FAIL", "is not finite"
    if flag and x not in (0, 1):
        return "UNKNOWN", "is not a bool or exact 0/1"
    return "", ""


def _objects(x: Any) -> bool:
    return getattr(getattr(x, "dtype", None), "kind", None) == "O"


def _plain(x: Any) -> Any:
    """Tensors, arrays and their scalars become plain nested lists and numbers."""
    if isinstance(x, memoryview):
        try:
            return x.tolist()
        except NotImplementedError:  # Python cannot decode every buffer format.
            return None
    if getattr(x, "is_nested", False):  # rows of different length without padding
        return [row.tolist() for row in x.unbind()]
    if hasattr(x, "tolist"):
        # Object arrays can still hold tensors or vectors after the outer conversion.
        dtype = getattr(x, "dtype", None)
        nested = dtype is None or _objects(x) or getattr(dtype, "hasobject", False)
        return _plain(x.tolist()) if nested else x.tolist()
    if isinstance(x, tuple):  # preserve composite action IDs
        return tuple(map(_plain, x))
    return list(map(_plain, x)) if isinstance(x, list) else x


def _half_kind(x: Any) -> str:
    dtype = getattr(x, "dtype", None)
    kind = getattr(dtype, "name", None) or str(dtype).rsplit(".", 1)[-1]
    return kind if "float16" in kind else ""


class _Half(float):
    """A logged value that retains its format through reshaping and masking."""

    __slots__ = ("dtype",)
    dtype: str

    def half_step(self, delta: float) -> float:
        """Half the distance to the adjacent value in the direction of the residual."""
        bits, minimum = (8, -126) if self.dtype == "bfloat16" else (11, -14)
        if not self:
            return math.ldexp(1.0, minimum - bits)
        fraction, exponent = math.frexp(abs(self))
        # At a power of two, spacing toward zero halves until the subnormal range.
        if fraction == 0.5 and self * delta < 0:
            exponent -= 1
        return math.ldexp(1.0, max(minimum, exponent - 1) - bits)


def _logged(x: Any, kind: str = "") -> Any:
    """Like _plain, retaining precision on each half-precision scalar in mixed logs."""
    if isinstance(x, memoryview):
        return _plain(x)
    if fields := getattr(getattr(x, "dtype", None), "names", None):
        return [_logged(v) for v in x] if x.ndim else tuple(_logged(x[k]) for k in fields)
    if hasattr(x, "tolist"):
        if _objects(x) or not hasattr(x, "dtype"):
            return _logged(x.tolist())
        kind = _half_kind(x)
        x = _plain(x)
        if not kind:
            return x
    if isinstance(x, (list, tuple)):
        return [_logged(item, kind) for item in x]
    if kind and _is_num(x):
        value = _Half(x)
        value.dtype = kind
        return value
    return x


def _snapshot(cache: dict[int, Any], value: Any, *, logged: bool = False) -> Any:
    """Read a column once and retain its source so the object ID stays unique."""
    key = id(value)
    if key not in cache:
        cache[key] = value, _logged(value) if logged else _plain(value)
    return cache[key][1]


class _View(NamedTuple):
    start: int
    end: int
    width: int
    axes: list[tuple[int, int]]

    def blocks(self) -> list[int] | range:
        """Sorted starts of the contiguous byte runs of a strided view."""
        if len(self.axes) == 1:
            return range(self.start, self.end, self.axes[0][0])
        starts = [self.start]
        for stride, n in self.axes:
            starts = [x + stride * i for i in range(n) for x in starts]
        return sorted(starts)


def _view(x: Any) -> _View | None:
    """Read host or device layout metadata without touching individual tensor values."""
    shape = getattr(x, "shape", ())
    if 0 in shape:
        return None
    if callable(getattr(x, "data_ptr", None)) and callable(getattr(x, "stride", None)):
        width = x.element_size()
        start, strides = x.data_ptr(), [s * width for s in x.stride()]
    else:
        if not shape and not hasattr(x, "__setitem__"):
            return None  # NumPy scalar copies have temporary array-interface addresses
        data = getattr(x, "__array_interface__", {}).get("data")
        if not isinstance(data, tuple) or not data or not data[0]:
            return None
        start, width, strides = data[0], x.itemsize, x.strides
    axes = []
    # Use positive strides from the lowest address, coalescing contiguous inner axes.
    for step, n in sorted((abs(s), n) for s, n in zip(strides, shape, strict=True) if n > 1 and s):
        if step <= width:
            width += (n - 1) * step
        else:
            axes.append((step, n))
    start += sum((n - 1) * min(s, 0) for s, n in zip(strides, shape, strict=True))
    end = start + width + sum((n - 1) * s for s, n in axes)
    return _View(start, end, width, axes)


def _overlap(x: _View, y: _View) -> bool:
    """Check two views whose bounding byte ranges already intersect."""
    if x.start == y.start or not (x.axes or y.axes):
        return True
    # Interleaved columns often share an allocation but have disjoint byte offsets.
    period = math.gcd(*(step for step, _ in x.axes + y.axes))
    offset = (y.start - x.start) % period
    if offset >= x.width and period - offset >= y.width:
        return False
    right = iter(y.blocks())
    pos = next(right)
    for start in x.blocks():
        while pos + y.width <= start:
            pos = next(right, x.end)
        if pos < start + x.width:
            return True
    return False


def _storage(value: Any) -> tuple[set[int], list[tuple[str, _View]], bool]:
    """Also handle histories saved as lists of views into a rolling buffer."""
    mutable: set[int] = set()
    views: list[tuple[str, _View]] = []
    opaque_buffer = False

    def visit(x: Any) -> None:
        nonlocal opaque_buffer
        if isinstance(x, (int, float)) or x is None:
            return
        if isinstance(x, memoryview):
            if not x.nbytes:
                return
            # Even a read-only view can follow writes to the exporter. A slice
            # made after export may cover fewer bytes, so err on the safe side.
            x = x.obj
            if not hasattr(x, "__array_interface__"):
                mutable.add(id(x))
                opaque_buffer = True
                return
        if getattr(x, "is_nested", False):
            x = x.unbind()
        if isinstance(x, (tuple, list)):
            if isinstance(x, list):
                mutable.add(id(x))
            for row in x:
                visit(row)
        elif hasattr(x, "tolist"):
            if view := _view(x):
                device = str(getattr(x, "device", "cpu"))
                if device.startswith("mps"):
                    # MPS adds byte offsets to a handle unique to each Metal buffer.
                    device = f"{device}:{x.untyped_storage().data_ptr()}"
                views.append((device, view))
            elif getattr(x, "ndim", None) != 0:
                mutable.add(id(x))
            if _objects(x):
                for item in x.flat:
                    visit(item)
            elif fields := getattr(getattr(x, "dtype", None), "names", None):
                # A structured scalar's flat iterator yields another record of the same dtype.
                for field in fields:
                    if x.dtype[field].hasobject:
                        visit(x[field])

    visit(value)
    return mutable, sorted(views), opaque_buffer


def _shared(a: Any, b: Any) -> bool:
    """Check mutable identities and byte ranges without importing an array library."""
    if a is b and (isinstance(a, list) or hasattr(a, "tolist")):
        return bool(getattr(a, "is_nested", False)) or 0 not in getattr(a, "shape", ())
    left, xs, opaque_left = _storage(a)
    right, ys, opaque_right = _storage(b)
    if left & right:
        return True
    # A CPU array can wrap an opaque buffer via frombuffer without retaining its ID.
    if opaque_left and any(device == "cpu" for device, _ in ys):
        return True
    if opaque_right and any(device == "cpu" for device, _ in xs):
        return True
    first = 0
    for device, x in xs:
        # Skip disjoint earlier rows permanently, even when the two histories are shuffled.
        while first < len(ys) and (ys[first][0], ys[first][1].end) <= (device, x.start):
            first += 1
        for i in range(first, len(ys)):
            other, y = ys[i]
            if other != device or y.start >= x.end:
                break
            if y.end > x.start and _overlap(x, y):
                return True
    return False


def _coarse(name: str, x: Any) -> str:
    """A list of tensor scalars still carries the storage precision of its elements."""
    if fields := getattr(getattr(x, "dtype", None), "names", None):
        x = tuple(x[field] for field in fields)
    elif _objects(x):
        x = tuple(x.flat)
    if isinstance(x, (list, tuple)):
        for item in x:
            if problem := _coarse(name, item):
                return problem
    elif hasattr(x, "dtype") and (kind := _half_kind(x)):
        return (
            f"{name} are {kind}, too coarse to judge: copy them before the cast to half precision"
        )
    return ""


def _shape(x: Any) -> tuple[int, ...] | None:
    """Shape of a rectangular nested sequence. None when it is ragged."""
    if not isinstance(x, (list, tuple)):
        return ()
    shapes = {_shape(item) for item in x}
    if None in shapes or len(shapes) > 1:
        return None
    inner = shapes.pop() if shapes else ()
    assert inner is not None
    return (len(x), *inner)


def _cells(x: Any) -> list[Any]:
    if not isinstance(x, (list, tuple)):
        return [x]
    return [cell for item in x for cell in _cells(item)]


def _trim(shape: tuple[int, ...]) -> tuple[int, ...]:
    while len(shape) > 2 and shape[-1] == 1:
        shape = shape[:-1]
    return shape


def _grid(x: Any, steps: int, envs: int, time_major: bool) -> Grid | None:
    """[time][env] view of (T, N), (T, N, 1) or, for a single environment, (T,)."""
    shape = _shape(x)
    if shape is None:
        return None
    shape, flat = _trim(shape), _cells(x)
    if shape == (steps,) and envs == 1:
        return [[cell] for cell in flat]
    if shape != ((steps, envs) if time_major else (envs, steps)):
        return None
    if time_major:
        return [flat[t * envs : (t + 1) * envs] for t in range(steps)]
    return [[flat[env * steps + t] for env in range(envs)] for t in range(steps)]


def _dims(x: Any, time_major: bool) -> tuple[int, int] | None:
    """Number of steps and environments in a nonempty scalar grid."""
    shape = _shape(x)
    dims = _trim(shape) if shape is not None else ()
    if not dims or 0 in dims:
        return None
    if len(dims) == 1:
        return dims[0], 1
    if len(dims) != 2:
        return None
    return (dims[0], dims[1]) if time_major else (dims[1], dims[0])
