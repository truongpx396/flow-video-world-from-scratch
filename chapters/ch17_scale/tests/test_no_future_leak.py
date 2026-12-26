"""With a causal window, no frame can see a later one."""

import pytest
import torch

from flowworld.models.video_dit import VideoDiT
from flowworld.models.window_attention import use_windows


@pytest.mark.parametrize("changed", range(1, 7))
def test_a_changed_frame_reaches_only_later_ones(changed):
    torch.manual_seed(0)
    model = use_windows(VideoDiT(16, 2, 2, 8, 7, 16, attention="full"), window=3, causal=True)
    for weights in model.parameters():
        if not weights.any():
            torch.nn.init.normal_(weights, std=0.5)
    x, t = torch.randn(1, 7, 3, 16, 16), torch.rand(1, 7)
    other = x.clone()
    other[:, changed] += 1
    with torch.no_grad():
        differs = (model(x, t) - model(other, t)).abs().amax((0, 2, 3, 4)) > 1e-6
    assert not differs[:changed].any()
    assert differs[changed]
    # Two blocks with a window of 3 frames reach at most 2 + 2 frames.
    assert not differs[changed + 5 :].any()
