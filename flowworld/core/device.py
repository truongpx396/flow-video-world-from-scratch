"""Choose a device and a precision, and measure memory use."""

import ctypes
import platform
import re
import subprocess
import sys
import threading
from pathlib import Path

import torch

from flowworld.core.config import ConfigError

GB = 1024**3

# What `precision = "auto"` means on each device. On our Apple test laptop, 16-bit gave no speed-up
# (research.md, trial measurements). The CUDA entry is common advice that we have not measured yet.
FASTEST_PRECISION = {"cpu": torch.float32, "mps": torch.float32, "cuda": torch.bfloat16}
PRECISIONS = {"float32": torch.float32, "bf16": torch.bfloat16}


def pick_device(name: str = "auto") -> torch.device:
    """`auto` picks CUDA, then Apple graphics, then the CPU."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(kind for kind, works in available.items() if works)
    if not available.get(name):
        works = ", ".join(kind for kind, ok in available.items() if ok)
        raise ConfigError(f"device `{name}` is not available here. This machine has: {works}")
    return torch.device(name)


def pick_precision(name: str, device: torch.device) -> torch.dtype:
    """Turn the `train.precision` setting into a number format."""
    if name == "auto":
        return FASTEST_PRECISION[device.type]
    if name not in PRECISIONS:
        raise ConfigError(f"unknown precision `{name}`. Choose auto, {', '.join(PRECISIONS)}")
    return PRECISIONS[name]


class MemoryStatus(ctypes.Structure):
    """The answer of the Windows function GlobalMemoryStatusEx."""

    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong)
        for name in ("total", "free", "page_total", "page_free", "v_total", "v_free", "v_extra")
    ]


def machine_memory_gb() -> tuple[float, float]:
    """(in use, total) memory of the whole machine, including the system and other programs."""
    if sys.platform == "darwin":
        total = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]))
        text = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
        page = int(re.search(r"page size of (\d+)", text)[1])
        pages = {k: int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", text, re.M)}
        # The sum that Activity Monitor calls "Memory Used". "Pages active" would be wrong: it
        # leaves out program memory that was not touched lately, and counts cached files.
        programs = pages["Anonymous pages"] - pages["Pages purgeable"]
        used = programs + pages["Pages wired down"] + pages["Pages occupied by compressor"]
        return used * page / GB, total / GB
    if sys.platform == "win32":
        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return (status.total - status.free) / GB, status.total / GB
    text = Path("/proc/meminfo").read_text()
    info = {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text, re.M)}
    return (info["MemTotal"] - info["MemAvailable"]) / GB, info["MemTotal"] / GB


def memory_in_use_gb() -> float:
    """Memory in use on the whole machine right now."""
    return machine_memory_gb()[0]


def total_memory_gb() -> float:
    """Memory installed in the machine."""
    return machine_memory_gb()[1]


def hardware() -> str:
    """The processor and the memory size, such as `Apple M4 Pro, 24 GB`."""
    name = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        name = subprocess.check_output(command, text=True).strip()
    elif sys.platform == "linux":  # here, Python only knows a family such as `x86_64`
        found = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
        name = found[1].strip() if found else name
    return f"{name}, {total_memory_gb():.0f} GB"


class MemoryMeter:
    """Record the highest memory use while a block of code runs.

    On a GPU machine this is GPU memory. On a laptop it is all memory in use, including the
    system, because the graphics chip and the programs share it. A block inside another block,
    or after it, adds to the same measurement.
    """

    def __init__(self, device: torch.device, every_seconds: float = 1.0):
        self.device, self.every_seconds, self.peak_gb = device, every_seconds, 0.0
        self._stop, self._thread, self._blocks = threading.Event(), None, 0

    def look(self) -> None:
        """Take one measurement now."""
        if self.device.type == "cuda":
            now = torch.cuda.max_memory_reserved(self.device) / GB
        else:
            now = memory_in_use_gb()
        self.peak_gb = max(self.peak_gb, now)

    def _watch(self) -> None:
        while not self._stop.wait(self.every_seconds):
            self.look()

    def __enter__(self) -> "MemoryMeter":
        self._blocks += 1
        if self._blocks == 1:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            self._stop.clear()
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        self.look()
        return self

    def __exit__(self, *_) -> None:
        self._blocks -= 1
        if not self._blocks:
            self._stop.set()
            self._thread.join()
        self.look()
