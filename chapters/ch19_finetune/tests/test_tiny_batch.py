"""The small tables alone can memorize one new picture."""

import torch

from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.train.lora import add_lora
from flowworld.world.batches import picture_batch


def practice(model, picture, steps, lr):
    """Train all weights that are not frozen on one picture. Returns the first and last losses."""
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer, losses = torch.optim.AdamW(learning, lr=lr), []
    for _ in range(steps):
        t = torch.rand(16)
        x_t, way = mix(picture.expand(16, -1, -1, -1), torch.randn(16, 3, 16, 16), t)
        loss = (model(x_t, t) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses[:10]), sum(losses[-10:])


def test_the_tables_can_memorize_a_new_picture():
    torch.manual_seed(0)
    model = DiT(64, 2, 4, 4, 16)
    old, new = picture_batch(2, size=16)[0].split(1)
    practice(model, old, 200, 3e-3)  # now it is a finished model
    before, after = practice(add_lora(model, rank=16), new, 200, 5e-3)
    assert after < 0.5 * before
