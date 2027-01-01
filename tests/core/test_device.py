"""Device choice, precision, and memory measurement."""

import numpy as np
import pytest
import torch

from flowworld.core import device as d
from flowworld.core.config import ConfigError


def test_auto_picks_cuda_then_apple_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert d.pick_device("auto").type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert d.pick_device("auto").type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert d.pick_device("auto").type == "cpu"
    with pytest.raises(ConfigError, match="cuda"):
        d.pick_device("cuda")


def test_precision_auto_is_looked_up_and_names_are_checked():
    assert d.pick_precision("auto", torch.device("cpu")) == torch.float32
    assert d.pick_precision("auto", torch.device("mps")) == torch.float32
    assert d.pick_precision("bf16", torch.device("cpu")) == torch.bfloat16
    with pytest.raises(ConfigError):
        d.pick_precision("bf17", torch.device("cpu"))


def test_memory_in_use_is_between_zero_and_the_machine_size():
    assert 0.1 < d.memory_in_use_gb() < d.total_memory_gb() < 5000


def test_linux_names_the_processor(monkeypatch):
    info = "processor\t: 0\nmodel name\t: Some Processor @ 2.20GHz\nflags\t\t: fpu\n"
    monkeypatch.setattr(d.sys, "platform", "linux")
    monkeypatch.setattr(d.Path, "read_text", lambda self: info)
    monkeypatch.setattr(d, "total_memory_gb", lambda: 12.7)
    assert d.hardware() == "Some Processor @ 2.20GHz, 13 GB"


def test_apple_memory_counts_programs_but_not_cached_files(monkeypatch):
    report = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages active:                            400000.
Pages inactive:                          400000.
Pages wired down:                        131072.
Pages purgeable:                          65536.
File-backed pages:                       200000.
Anonymous pages:                         327680.
Pages occupied by compressor:             65536.
"""

    def answer(command, text=False):
        return report if text else b"25769803776\n"

    monkeypatch.setattr(d.sys, "platform", "darwin")
    monkeypatch.setattr(d.subprocess, "check_output", answer)
    assert d.machine_memory_gb() == (7.0, 24.0)  # 5 - 1 for programs, 2 system, 1 compressed


def test_meter_keeps_the_highest_reading(monkeypatch):
    readings = iter([3.0, 7.5, 4.0])
    monkeypatch.setattr(d, "memory_in_use_gb", lambda: next(readings))
    with d.MemoryMeter(torch.device("cpu"), every_seconds=60) as meter:  # reads at the start
        meter.look()
    assert meter.peak_gb == 7.5  # and once more at the end


def test_meter_sees_a_large_block_of_memory():
    """Other programs can free memory at the same moment and hide the block, so try 3 times."""
    if d.memory_in_use_gb() > 0.7 * d.total_memory_gb():
        pytest.skip("computer is too full")
    rises = []
    for _ in range(3):
        with d.MemoryMeter(torch.device("cpu"), every_seconds=0.02) as meter:
            before = d.memory_in_use_gb()
            block = np.random.default_rng(0).random(100_000_000)  # 0.8 GB, really written
            meter.look()
        rises.append(meter.peak_gb - before)
        del block
        if rises[-1] > 0.4:
            return
    pytest.fail(f"the meter saw rises of only {rises} GB")
