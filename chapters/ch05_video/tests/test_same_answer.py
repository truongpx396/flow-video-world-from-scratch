"""Split attention is full attention in which most pairs are forbidden."""

import torch

from flowworld.models.attention import Attention
from flowworld.models.rope import turn, turn_angles


def test_split_attention_matches_masked_full_attention():
    torch.manual_seed(0)
    layer, x = Attention(24, heads=2), torch.randn(2, 6, 10, 24)  # 6 frames with 10 places
    frame, place = torch.arange(6).repeat_interleave(10), torch.arange(10).repeat(6)
    for kind, rows in ((frame, x), (place, x.transpose(1, 2))):
        split = layer(rows)
        split = split if rows is x else split.transpose(1, 2)
        full = layer(x.flatten(1, 2), mask=kind[:, None] == kind[None])
        assert torch.allclose(split.flatten(1, 2), full, atol=1e-5)


def test_it_also_matches_with_turned_arrows():
    torch.manual_seed(0)
    layer, x = Attention(24, heads=2), torch.randn(2, 6, 10, 24)
    frame, place = torch.arange(6).repeat_interleave(10), torch.arange(10).repeat(6)
    short, long = turn_angles(torch.arange(6)[:, None], 12), turn_angles(frame[:, None], 12)
    split = layer(x.transpose(1, 2), turn=lambda q: turn(q, short)).transpose(1, 2)
    allowed = place[:, None] == place[None]
    full = layer(x.flatten(1, 2), turn=lambda q: turn(q, long), mask=allowed)
    assert torch.allclose(split.flatten(1, 2), full, atol=1e-5)
