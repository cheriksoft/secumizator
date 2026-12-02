"""Optional CUDA acceleration through CuPy.

The rest of the program never assumes CUDA is present.  When CuPy and a
working CUDA device are available, the heavy vector operations (VSB FFT,
noise, multipath, image mixing) run on the GPU; otherwise NumPy/SciPy do the
same job on the CPU.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

_CP = None
_ERROR = ""
_INITED = False
_DEVICE_NAME = ""
_AVAILABLE = False


def init(force: bool = False) -> bool:
    global _CP, _ERROR, _INITED, _DEVICE_NAME, _AVAILABLE
    if _INITED and not force:
        return _AVAILABLE
    _INITED = True
    _ERROR = ""
    _AVAILABLE = False
    _DEVICE_NAME = ""
    if os.environ.get("SECUMIZATOR_NO_CUDA", "").strip() in ("1", "true", "yes"):
        _ERROR = "CUDA отключена переменной SECUMIZATOR_NO_CUDA"
        return False
    try:
        import cupy as cp  # type: ignore

        cp.cuda.Device(0).use()
        # Force JIT compilation of a tiny kernel.  Importing CuPy alone is not
        # enough: a missing CUDA toolkit would only fail on first use.
        probe = cp.arange(8, dtype=cp.float32)
        probe = cp.sum(probe * probe)
        cp.cuda.Stream.null.synchronize()
        _ = float(probe)
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props.get("name", b"CUDA")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        _DEVICE_NAME = str(name)
        _CP = cp
        _AVAILABLE = True
        return True
    except Exception as exc:  # pragma: no cover - depends on the machine
        _ERROR = f"{type(exc).__name__}: {exc}"
        _CP = None
        _AVAILABLE = False
        return False


def available() -> bool:
    if not _INITED:
        init()
    return _AVAILABLE


def cupy() -> Any:
    if not _INITED:
        init()
    return _CP


def device_name() -> str:
    if not _INITED:
        init()
    return _DEVICE_NAME


def error() -> str:
    if not _INITED:
        init()
    return _ERROR


def status_text() -> str:
    if available():
        return f"CUDA: {device_name()} (CuPy)"
    if _ERROR:
        return f"CPU (CUDA недоступна: {_ERROR.splitlines()[0][:120]})"
    return "CPU"


def to_gpu(x: np.ndarray):
    cp = cupy()
    if cp is None:
        return x
    return cp.asarray(x)


def to_cpu(x):
    cp = cupy()
    if cp is None:
        return np.asarray(x)
    if isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return np.asarray(x)


def asnumpy(x) -> np.ndarray:
    return to_cpu(x)
