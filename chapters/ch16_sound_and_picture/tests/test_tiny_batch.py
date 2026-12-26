"""A correct model can learn one clip with its sound by heart. If it cannot, there is a bug."""

import pytest
import torch

from flowworld.flow.paths import mix
from flowworld.models.joint_dit import JointDiT
from flowworld.models.joint_single import JointSingleDiT
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


@pytest.mark.parametrize("design", [JointDiT, JointSingleDiT])
def test_the_model_memorizes_one_clip_with_sound(design):
    torch.manual_seed(0)
    small = make_clip(1).frames[None, :8, ::2, ::2]  # 16 x 16 pixels
    clip = to_model(small).expand(8, -1, -1, -1, -1)
    tones, t = torch.randn(1, 32, 8).expand(8, -1, -1), torch.linspace(0.1, 0.8, 8)
    model = design(width=96, depth=4, heads=4, patch=4, frames=8, size=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(250):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 250))
        x_t, way = mix(clip, torch.randn_like(clip), t)
        sound_t, sound_way = mix(tones, torch.randn_like(tones), t)
        seen, heard = model(x_t, sound_t, t)
        picture, sound = (seen - way).square().mean(), (heard - sound_way).square().mean()
        optimizer.zero_grad()
        (picture + sound).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert picture.item() < 0.2 and sound.item() < 0.2  # they start at about 1 and 2
