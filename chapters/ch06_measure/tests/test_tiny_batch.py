"""The feature network can learn 16 clips by heart. If it cannot, there is a bug."""

import torch

from flowworld.train.evaluate import ClipReader
from flowworld.world.batches import clip_batch


def test_feature_network_memorizes_sixteen_clips():
    torch.manual_seed(0)
    clips, label = clip_batch(16)
    reader = ClipReader()
    optimizer = torch.optim.AdamW(reader.parameters(), lr=5e-3)
    for _ in range(250):
        loss = torch.nn.functional.cross_entropy(reader(clips), label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert (reader(clips).argmax(dim=1) == label).all()
    assert reader.features(clips).shape == (16, 16)
