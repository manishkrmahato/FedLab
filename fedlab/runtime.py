"""Timing support for the verified Windows CPU environment."""

import ctypes as ct
import platform
from ctypes import wintypes

import torch


class _MemoryStatus(ct.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (field, ct.c_ulonglong)
        for field in (
            "total",
            "available",
            "page_file",
            "available_page_file",
            "virtual",
            "available_virtual",
            "available_extended",
        )
    ]


class _ProcessMemory(ct.Structure):
    _fields_ = [("length", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
        (field, ct.c_size_t)
        for field in (
            "peak_working_set",
            "working_set",
            "quota_peak_paged_pool",
            "quota_paged_pool",
            "quota_peak_nonpaged_pool",
            "quota_nonpaged_pool",
            "page_file",
            "peak_page_file",
        )
    ]


def memory_snapshot() -> dict:
    if platform.system() != "Windows":
        return {}
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE,
        ct.POINTER(_ProcessMemory),
        wintypes.DWORD,
    )
    memory = _MemoryStatus(length=ct.sizeof(_MemoryStatus))
    counters = _ProcessMemory(length=ct.sizeof(_ProcessMemory))
    result = {}
    if kernel.GlobalMemoryStatusEx(ct.byref(memory)):
        result.update(available_ram_bytes=memory.available, total_ram_bytes=memory.total)
    if kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ct.byref(counters), counters.length
    ):
        result.update(
            working_set_bytes=counters.working_set,
            process_peak_working_set_bytes=counters.peak_working_set,
            process_page_faults=counters.page_faults,
        )
    return result


def configure_cpu(threads: int) -> None:
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
