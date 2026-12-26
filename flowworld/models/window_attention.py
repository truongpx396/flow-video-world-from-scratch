# Generated from chapters/ch17_scale/main.py. Edit that file instead.
"""Library code explained in chapter 17."""

import torch
import torch.nn.functional as F

from flowworld.models.attention import Attention


def nearby(x, causal):
    """For pieces [.., C, L, D]: each piece together with the one before it, and the one after."""
    nothing = torch.zeros_like(x[..., :1, :, :])
    before = torch.cat([nothing, x[..., :-1, :, :]], dim=-3)
    after = [] if causal else [torch.cat([x[..., 1:, :, :], nothing], dim=-3)]
    return torch.cat([before, x, *after], dim=-2)


def who_sees_whom(pieces, frames, window, patches, causal, device):
    """A mask [pieces, tokens in a piece, tokens nearby]. `True` means: may look."""
    number = torch.arange(pieces * window, device=device).view(pieces, window)
    others = [number - window, number] + [number + window] * (not causal)
    others = torch.cat(others, dim=1)[:, None]
    away = number[:, :, None] - others
    look = (away.abs() < window) & (others >= 0) & (others < frames)
    look = look & (away >= 0) if causal else look
    look = look | (number[:, :, None] >= frames)  # frames that only fill up the last piece
    return look.repeat_interleave(patches, 1).repeat_interleave(patches, 2)


class WindowAttention(Attention):
    """Tokens [.., T * N, D] of T frames look only at frames less than `window` away."""

    def __init__(self, width, heads, patches, window, causal=False):
        super().__init__(width, heads)
        self.patches, self.window, self.causal = patches, window, causal

    def forward(self, x, turn=None, mask=None):
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)
        if turn is not None:
            query, key = turn(query), turn(key)
        length = self.window * self.patches
        tokens = x.shape[-2]
        query, key, value = (
            F.pad(y, (0, 0, 0, -tokens % length)).unflatten(-2, (-1, length))
            for y in (query, key, value)
        )
        key, value = nearby(key, self.causal), nearby(value, self.causal)
        frames, pieces = tokens // self.patches, query.shape[-3]
        look = who_sees_whom(pieces, frames, self.window, self.patches, self.causal, x.device)
        rows = [y.flatten(0, -5) for y in (query, key, value)]  # [B, heads, pieces, L, D / heads]
        answer = F.scaled_dot_product_attention(*rows, attn_mask=look)
        answer = answer.flatten(-3, -2)[..., :tokens, :].unflatten(0, x.shape[:-2])
        return self.out(answer.transpose(-3, -2).flatten(-2))


def use_windows(model, window, causal=False):
    """Give each block of a video model with full attention a window. The weights stay."""
    for block in model.blocks:
        old, patches = block.ask, len(model.places)
        block.ask = WindowAttention(len(old.out.bias), old.heads, patches, window, causal)
        block.ask.to(old.out.bias.device).load_state_dict(old.state_dict())
    return model
