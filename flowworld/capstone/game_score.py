"""NOT RELEASED: the score `action` for the pro tier, whose world learns from the game CoinRun.

In the Practice World, we know where every object must be. In a recorded game, nobody knows. So a
small network learns from real recordings to say which way the figure was told to walk. Then it
watches our world. If it can still read the buttons there, our world follows them.

The network makes mistakes, also with real videos. So its score with real videos always stands
next to ours. No command uses this file yet.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WALKS = ("left", "still", "right")
SEEN = 3  # frames: before the button, at the button, and after it
USABLE = 0.6  # a reader below this score with real videos cannot judge ours. Guessing gives 0.33


def walks_of(buttons):
    """0, 1, or 2 for left, still, or right. From the code of the game: 9 to 14 do not walk.

    We leave out the jump. In the air, that button does nothing, so nobody could see it.
    """
    buttons = torch.as_tensor(buttons)
    return torch.where(buttons < 9, buttons // 3, 1)


class ButtonReader(nn.Module):
    """Looks at three frames in a row, and says which way the figure was told to walk.

    Two frames show how fast the figure is. Only a third one shows if it gets faster or slower,
    and this is what a button changes.
    """

    def __init__(self, width=32):
        super().__init__()
        sizes = (3 * SEEN, width, 2 * width, 4 * width, 4 * width)  # 64 -> 32 -> 16 -> 8 -> 4
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU()]
        self.look = nn.Sequential(*layers, nn.Flatten())
        self.name = nn.Linear(4 * width * 4 * 4, len(WALKS))

    def forward(self, frames):
        """`frames` has shape [B, 3 frames, 64, 64, 3 colors], with whole numbers 0 to 255."""
        x = frames.permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 127.5 - 1
        return self.name(self.look(x))


def steps_of(videos, buttons, start=0):
    """All groups of three frames, and the walk that belongs to each.

    Button t stands between the frames t and t + 1. So the frames t - 1, t, and t + 1 show it.
    `start` leaves out the first buttons, for example those of the given frames.
    """
    videos, walks = torch.as_tensor(np.asarray(videos)), walks_of(np.asarray(buttons))
    moments = range(max(1, start), videos.shape[1] - 1)
    groups = torch.stack([videos[:, t - 1 : t + 2] for t in moments], dim=1)
    return groups.flatten(0, 1), walks[:, list(moments)].flatten()


def train_reader(videos, buttons, steps=2000, batch=64, seed=0, device="cpu") -> ButtonReader:
    """Learn from real recordings. Half of them are shown in a mirror, where left is right."""
    torch.manual_seed(seed)
    groups, walks = steps_of(videos, buttons)
    share = torch.bincount(walks, minlength=len(WALKS)).clamp(min=1).float()
    weights = (share.sum() / share / len(WALKS)).to(device)  # rare walks count more
    reader = ButtonReader().to(device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=1e-3, weight_decay=0.05)
    for _ in range(steps):
        chosen = torch.randint(len(groups), (batch,))
        x, y = groups[chosen].to(device), walks[chosen].to(device)
        mirror = torch.rand(batch, device=device) < 0.5
        x = torch.where(mirror[:, None, None, None, None], x.flip(3), x)
        y = torch.where(mirror, len(WALKS) - 1 - y, y)
        loss = F.cross_entropy(reader(x), y, weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return reader.eval()


@torch.no_grad()
def action_score(reader, videos, buttons, start=0) -> float:
    """How many walks the reader finds, from 0 to 1. Each kind of walk counts the same.

    Most buttons do nothing. Without this rule, a frozen world would get a good mark.
    """
    groups, walks = steps_of(videos, buttons, start)
    device = next(reader.parameters()).device
    said = torch.cat([reader(part.to(device)).argmax(1).cpu() for part in groups.split(256)])
    return (
        torch.stack([(said[walks == w] == w).float().mean() for w in walks.unique()]).mean().item()
    )


def grade_buttons(reader, ours, real, buttons, start=0) -> dict[str, float]:
    """The score of our videos, next to that of real ones. A bad reader gives us no score."""
    scores = {"action_of_real_videos": round(action_score(reader, real, buttons, start), 4)}
    if scores["action_of_real_videos"] >= USABLE:
        scores["action"] = round(action_score(reader, ours, buttons, start), 4)
    return scores
