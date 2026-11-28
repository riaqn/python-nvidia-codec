"""Minimal CUDA driver-API helpers.

Only the driver library (``libcuda.so.1``, installed with the NVIDIA driver)
is used. The CUDA *runtime* (``libcudart``) is deliberately avoided: its
unversioned name only exists where the CUDA toolkit is installed, and loading
a system copy next to the one PyTorch bundles puts two runtimes in a process.

NVDEC calls need a CUDA context current on the calling thread. ``Device`` is
a context manager that pushes the device's *primary* context (the same one
PyTorch, CuPy and friends use) and pops it again on exit.

Nothing here touches the GPU at import time; the driver is initialised on
first use, so importing the package in a process that later forks is safe.
"""
from ctypes import *
import logging
import threading

log = logging.getLogger(__name__)

CUstream = c_void_p
CUcontext = c_void_p
CUdevice = c_int
CUresult = c_int

CUdeviceptr = c_ulonglong  # CUdeviceptr_v2: unsigned long long


def load_library(*names):
    """Load the first shared library that resolves. Versioned sonames go
    first: the unversioned ``.so`` symlink usually ships only with -dev
    packages."""
    error = None
    for name in names:
        try:
            return cdll.LoadLibrary(name)
        except OSError as e:
            error = e
    raise OSError(f"could not load any of {names}: {error}")


lib = load_library('libcuda.so.1', 'libcuda.so')

lib.cuGetErrorString.argtypes = [CUresult, POINTER(c_char_p)]
lib.cuDeviceGet.argtypes = [POINTER(CUdevice), c_int]
lib.cuDevicePrimaryCtxRetain.argtypes = [POINTER(CUcontext), CUdevice]
lib.cuCtxPushCurrent_v2.argtypes = [CUcontext]
lib.cuCtxPopCurrent_v2.argtypes = [POINTER(CUcontext)]
lib.cuCtxGetCurrent.argtypes = [POINTER(CUcontext)]
lib.cuCtxGetDevice.argtypes = [POINTER(CUdevice)]


class CUError(Exception):
    def __init__(self, cuResult):
        self.cuResult = cuResult

    def __str__(self):
        p = c_char_p()
        lib.cuGetErrorString(self.cuResult, byref(p))
        if p.value is None:
            return f"CUDA error {self.cuResult}"
        return p.value.decode('utf-8')


class CUDAError(CUError):
    """The CUDA context for a device could not be created or made current.

    A device-level failure — the driver or the context is broken, or the GPU
    is unavailable — never something specific to the file being decoded.
    Plain CUError, by contrast, also covers per-file conditions reported by
    NVDEC (an unsupported codec, a corrupt stream).
    """


def check(cuResult):
    if cuResult > 0:
        raise CUError(cuResult)


def check_context(cuResult):
    if cuResult > 0:
        raise CUDAError(cuResult)


_lock = threading.Lock()
_initialized = False
_primary = {}   # device ordinal -> retained primary CUcontext (kept for the process lifetime)


def _init():
    global _initialized
    if not _initialized:
        check_context(lib.cuInit(0))
        _initialized = True


def primary_context(idx: int):
    """The (retained) primary context of device `idx`."""
    with _lock:
        ctx = _primary.get(idx)
        if ctx is None:
            _init()
            dev = CUdevice()
            check_context(lib.cuDeviceGet(byref(dev), idx))
            ctx = CUcontext()
            check_context(lib.cuDevicePrimaryCtxRetain(byref(ctx), dev))
            _primary[idx] = ctx
        return ctx


def get_current_device(device=None):
    '''
    The device ordinal to use: `device` if given, else the device of the
    context current on this thread, else 0.
    '''
    if device is not None:
        return int(device)
    with _lock:
        _init()
    ctx = CUcontext()
    if lib.cuCtxGetCurrent(byref(ctx)) == 0 and ctx:
        dev = CUdevice()
        if lib.cuCtxGetDevice(byref(dev)) == 0:
            return dev.value
    return 0


class Device:
    """Context manager: make device `idx`'s primary context current."""

    def __init__(self, idx: int):
        self.idx = idx

    def __int__(self):
        return self.idx

    def __enter__(self):
        check_context(lib.cuCtxPushCurrent_v2(primary_context(self.idx)))

    def __exit__(self, type, value, traceback):
        popped = CUcontext()
        check_context(lib.cuCtxPopCurrent_v2(byref(popped)))
