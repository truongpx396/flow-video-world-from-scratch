"""The model of the trials starts in a way that lets it learn."""

import torch

from trials.shared import VideoModel


def test_labels_and_actions_start_small():
    """With large numbers here, the gates open too fast and drown the clip."""
    torch.manual_seed(0)
    model = VideoModel(width=64, depth=2, heads=2, labels=12, actions=5)
    assert model.label.weight.std() < 0.03
    assert model.action.weight.std() < 0.03
