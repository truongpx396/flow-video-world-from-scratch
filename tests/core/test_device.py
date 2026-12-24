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


@pytest.mark.skipif(d.memory_in_use_gb() > 0.7 * d.total_memory_gb(), reason="computer is too full")
def test_meter_sees_a_large_block_of_memory():
    with d.MemoryMeter(torch.device("cpu"), every_seconds=0.02) as meter:
        before = d.memory_in_use_gb()
        block = np.random.default_rng(0).random(100_000_000)  # 0.8 GB, really written
        meter.look()
    assert block.size and meter.peak_gb > before + 0.4
