"""A correct model can learn one cleaned clip by heart. If it cannot, there is a bug."""

import torch

from chapters.ch09_data.summary import make_messy_folder
from flowworld.data.clean import clean_folder
from flowworld.flow.paths import mix
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import to_model


def test_a_clip_from_the_cleaned_folder_can_be_memorized(tmp_path):
    make_messy_folder(tmp_path, count=2, length=8)
    clips, _ = clean_folder(tmp_path, length=8)
    data = to_model(clips[:1]).expand(4, -1, -1, -1, -1)
    torch.manual_seed(0)
    model, t = VideoDiT(width=96, depth=2, heads=4, frames=8), torch.tensor([0.2, 0.4, 0.6, 0.8])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(250):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 250))
        x_t, velocity = mix(data, torch.randn_like(data), t)
        loss = ((model(x_t, t) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.25  # it starts above 1
