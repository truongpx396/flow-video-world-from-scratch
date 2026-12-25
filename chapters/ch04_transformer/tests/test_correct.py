"""Tokens, attention, places, and blocks do what the page says."""

import pytest
import torch
from torch import nn

from flowworld.models.attention import Attention, simple_attention
from flowworld.models.dit import Block, DiT, from_patches, places, to_patches


def test_attention_worked_out_by_hand():
    key, value = torch.tensor([[0.0], [1.0986]]), torch.tensor([[4.0], [8.0]])
    assert simple_attention(torch.tensor([[1.0]]), key, value).item() == pytest.approx(7, abs=1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_our_attention_layer_matches_pytorch(masked):
    """The same weights in PyTorch's own layer must give the same answer."""
    torch.manual_seed(0)
    ours, trusted = Attention(32, heads=4), nn.MultiheadAttention(32, 4, batch_first=True)
    trusted.load_state_dict(
        {
            "in_proj_weight": ours.ask.weight,
            "in_proj_bias": ours.ask.bias,
            "out_proj.weight": ours.out.weight,
            "out_proj.bias": ours.out.bias,
        }
    )
    x = torch.randn(2, 10, 32)
    allowed = torch.ones(10, 10, dtype=torch.bool).tril() if masked else None
    forbidden = ~allowed if masked else None  # PyTorch's layer marks what is forbidden
    expected = trusted(x, x, x, attn_mask=forbidden, need_weights=False)[0]
    assert torch.allclose(ours(x, mask=allowed), expected, atol=1e-5)


def test_patches_go_there_and_back_and_keep_their_place():
    pictures = torch.randn(2, 3, 16, 24)
    tokens = to_patches(pictures, 4)
    assert tokens.shape == (2, 4 * 6, 48)
    assert torch.equal(from_patches(tokens, 4, 16, 24), pictures)
    second_row = tokens[:, 6].view(2, 3, 4, 4)  # after 6 patches, the second row starts
    assert torch.equal(second_row, pictures[:, :, 4:8, 0:4])


def test_every_place_has_its_own_pattern():
    pattern = places(8, 8, 32)
    assert pattern.shape == (64, 32)
    assert (torch.cdist(pattern, pattern) + 99 * torch.eye(64)).min() > 0.1


def test_a_new_block_does_nothing():
    x = torch.randn(2, 10, 32)
    assert torch.equal(Block(32, 4)(x, torch.randn(2, 1, 32)), x)


def test_a_block_changes_its_input_as_soon_as_the_gates_open():
    torch.manual_seed(0)
    block, x = Block(32, 4), torch.randn(2, 10, 32)
    block.adapt[1].bias.data += 0.5
    assert not torch.allclose(block(x, torch.randn(2, 1, 32)), x)


def awake(**options):
    """A model with small random weights, because a new one always answers 0."""
    torch.manual_seed(0)
    model = DiT(width=32, depth=2, heads=2, **options)
    for weights in model.parameters():
        if weights.requires_grad:
            weights.data += 0.1 * torch.randn_like(weights)
    return model


def move_patches(pictures, order):
    return from_patches(to_patches(pictures, 4)[:, order], 4, 32, 32)


@pytest.mark.parametrize("positions", [True, False])
def test_only_a_model_without_places_ignores_the_order(positions):
    model, order = awake(positions=positions), torch.randperm(64)
    x_t, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    with torch.no_grad():
        moved_before, moved_after = model(move_patches(x_t, order), t), model(x_t, t)
    same = torch.allclose(moved_before, move_patches(moved_after, order), atol=1e-4)
    assert same is not positions


def test_the_model_uses_time_and_label():
    model, x_t = awake(), torch.randn(1, 3, 32, 32).expand(2, -1, -1, -1)
    with torch.no_grad():
        early_and_late = model(x_t, torch.tensor([0.1, 0.9]))
        two_labels = model(x_t, torch.tensor([0.5, 0.5]), torch.tensor([0, 7]))
    assert not torch.allclose(early_and_late[0], early_and_late[1], atol=1e-3)
    assert not torch.allclose(two_labels[0], two_labels[1], atol=1e-3)
