"""A correct model can learn one clip with its sound and buttons by heart."""

import torch

from flowworld.models.world_with_sound import WorldWithSound, both_loss
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


def test_the_joined_world_memorizes_one_clip():
    torch.manual_seed(0)
    small = make_clip(1).frames[None, :6, ::2, ::2]  # 16 x 16 pixels
    clip = to_model(small).expand(8, -1, -1, -1, -1)
    tones = torch.randn(1, 6, 4, 8).expand(8, -1, -1, -1)
    hints = torch.randint(5, (1, 6)).expand(8, -1)
    model = WorldWithSound(width=96, depth=4, heads=4, window=6, size=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 300))
        picture, sound = both_loss(model, clip, tones, hints)
        optimizer.zero_grad()
        (picture + sound).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert picture.item() < 0.3 and sound.item() < 0.3  # they start at about 2 and 1
