"""Protecting the Mac (TR-52): memory pressure, swap growth and thermal state."""

from __future__ import annotations

import ctypes
import ctypes.util
import struct
import sys

SWAP_GROWTH_BYTES = 256 * 1024 * 1024
CRITICAL_PRESSURE = 4
CRITICAL_THERMAL = 3


def _sysctl(name: str, size: int) -> bytes | None:
    if sys.platform != "darwin":
        return None
    system = ctypes.CDLL(None)
    buffer, length = ctypes.create_string_buffer(size), ctypes.c_size_t(size)
    failed = system.sysctlbyname(name.encode(), buffer, ctypes.byref(length), None, 0)
    return None if failed else buffer.raw[: length.value]


def pressure_level() -> int:
    """1 is normal, 2 a warning, 4 critical."""
    raw = _sysctl("kern.memorystatus_vm_pressure_level", 4)
    return struct.unpack("<i", raw)[0] if raw and len(raw) == 4 else 1


def swap_used() -> int:
    raw = _sysctl("vm.swapusage", 32)  # total, available, used, page size, encrypted
    return struct.unpack_from("<QQQ", raw)[2] if raw and len(raw) >= 24 else 0


def thermal_state() -> int:
    """`NSProcessInfo.thermalState`: 0 nominal, 1 fair, 2 serious, 3 critical."""
    library = ctypes.util.find_library("objc") if sys.platform == "darwin" else None
    foundation = library and ctypes.util.find_library("Foundation")
    if not foundation:
        return 0
    ctypes.CDLL(foundation)
    objc = ctypes.CDLL(library)
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(kind):
        types = ctypes.CFUNCTYPE(kind, ctypes.c_void_p, ctypes.c_void_p)
        return types(("objc_msgSend", objc))

    owner = objc.objc_getClass(b"NSProcessInfo")
    info = send(ctypes.c_void_p)(owner, objc.sel_registerName(b"processInfo"))
    return send(ctypes.c_long)(info, objc.sel_registerName(b"thermalState"))


class Watch:
    """Called between steps. Names the reason to pause, or returns `None`."""

    def __init__(self) -> None:
        self.swap = swap_used()

    def __call__(self) -> str | None:
        if pressure_level() >= CRITICAL_PRESSURE:
            return "memory pressure is critical"
        if thermal_state() >= CRITICAL_THERMAL:
            return "the thermal state is critical"
        if swap_used() - self.swap > SWAP_GROWTH_BYTES:
            # Growth counts from here after the pause; swap does not shrink by itself.
            self.swap = swap_used()
            return "swap grew by more than 256 MiB"
        return None
