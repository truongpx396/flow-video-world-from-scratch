"""The fast window gives the same answer as full attention with a mask."""

import pytest
import torch

from flowworld.models.attention import Attention
from flowworld.models.video_dit import VideoDiT
from flowworld.models.window_attention import WindowAttention, use_windows


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("frames, window", [(1, 3), (5, 1), (6, 3), (7, 3), (4, 9)])
def test_a_window_equals_a_mask(frames, window, causal):
    full, layer = Attention(16, 2), WindowAttention(16, 2, 3, window, causal)
    layer.load_state_dict(full.state_dict())
    number = torch.arange(frames).repeat_interleave(3)
    away = number[:, None] - number
    look = (away.abs() < window) & ((away >= 0) | (not causal))
    x = torch.randn(2, frames * 3, 16)
    assert torch.allclose(layer(x), full(x, mask=look), atol=1e-5)


def test_a_full_window_changes_nothing_in_a_video_model():
    model = VideoDiT(16, 2, 2, 8, 6, 16, attention="full")
    for block in model.blocks:
        torch.nn.init.normal_(block.adapt[1].weight, std=0.5)  # open the gates
    torch.nn.init.normal_(model.leave.weight)
    x, t = torch.randn(2, 6, 3, 16, 16), torch.rand(2)
    before = model(x, t)
    assert torch.allclose(use_windows(model, window=6)(x, t), before, atol=1e-4)
    assert not torch.allclose(use_windows(model, window=2)(x, t), before, atol=1e-4)
