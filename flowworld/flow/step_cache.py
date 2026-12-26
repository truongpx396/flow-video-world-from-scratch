# Generated from chapters/ch20_ship/main.py. Edit that file instead.
"""Library code explained in chapter 20."""

import torch

from flowworld.models.dit import from_patches, to_patches


def first_block(model, x_t, t, label):
    """The start of a video model. Returns the tokens before and after block 0."""
    clips, frames = x_t.shape[:2]
    condition = model.describe(t.view(clips, -1).expand(clips, frames), label)
    tokens = to_patches(x_t.flatten(0, 1), model.patch).unflatten(0, (clips, frames))
    start = model.enter(tokens) + model.places + model.moments[:frames]
    return start, model.one_block(0, model.blocks[0], start, condition), condition


class StepCache:
    """Use it like the video model. It skips most blocks if the first one says that little changed.

    With guidance, use one cache for the questions with a label, and one for those without.
    """

    def __init__(self, model, limit=0.05):
        self.model, self.limit = model, limit
        self.start_again()

    def start_again(self):
        """Forget the last video."""
        self.first = self.rest = None  # what the first block added, and what the others added
        self.full = self.reused = 0  # how often we did what

    def little_changed(self, first):
        """Compare with the last full step."""
        if self.first is None or self.first.shape != first.shape:
            return False
        change = (first - self.first).abs().mean() / self.first.abs().mean()
        return change.item() < self.limit

    @torch.no_grad()
    def __call__(self, x_t, t, label=None):
        if t.max() == 0:  # pure noise: a new video begins
            self.start_again()
        model = self.model
        start, x, condition = first_block(model, x_t, t, label)
        first = x - start
        if self.little_changed(first):
            self.reused += 1
        else:
            end = x
            for number, block in enumerate(model.blocks[1:], start=1):
                end = model.one_block(number, block, end, condition)
            self.first, self.rest, self.full = first, end - x, self.full + 1
        pictures = model.leave(model.norm(x + self.rest)).flatten(0, 1)
        return from_patches(pictures, model.patch, *x_t.shape[-2:]).unflatten(0, x_t.shape[:2])
