"""A correct network can learn 8 examples by heart. If it cannot, there is a bug."""

import runpy
from pathlib import Path

import torch

CHAPTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "summary.py"))


def test_network_memorizes_eight_examples():
    torch.manual_seed(0)
    network, places, colors = CHAPTER["painter"](), 6 * torch.rand(8, 2) - 3, torch.rand(8, 3)
    optimizer = torch.optim.AdamW(network.parameters(), lr=5e-3)
    for _ in range(500):
        loss = ((network(places) - colors) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3
