"""Add-on tables start as nothing and can be merged, and the preference loss is right."""

import copy

import pytest
import torch

from flowworld.models.dit import DiT
from flowworld.models.video_dit import VideoDiT
from flowworld.train.lora import LoRALayer, add_lora, merge_lora, small_file
from flowworld.train.preference import follow_the_judge, pair_up, preference_loss


def finished(kind=DiT):
    """A model without empty tables."""
    torch.manual_seed(0)
    model = DiT(32, 2, 2, 4, 16) if kind is DiT else VideoDiT(32, 2, 2, 8, 4, 16)
    for weights in model.parameters():
        if not weights.any():
            torch.nn.init.normal_(weights, std=0.1)
    return model


@pytest.mark.parametrize("kind", [DiT, VideoDiT])
def test_new_tables_do_nothing_and_merged_ones_agree(kind):
    model = finished(kind)
    x = torch.randn(2, 3, 16, 16) if kind is DiT else torch.randn(2, 4, 3, 16, 16)
    t, before = torch.rand(2), None
    before = model(x, t)
    tuned = add_lora(copy.deepcopy(model), rank=4)
    assert torch.equal(tuned(x, t), before)
    for layer in tuned.modules():
        if isinstance(layer, LoRALayer):
            torch.nn.init.normal_(layer.up.weight, std=0.1)
    separate = tuned(x, t)
    assert not torch.allclose(separate, before, atol=1e-2)
    merged = merge_lora(tuned)
    assert torch.allclose(merged(x, t), separate, atol=1e-4)
    assert merged.state_dict().keys() == model.state_dict().keys()


def test_only_the_small_tables_learn():
    model = finished()
    tuned = add_lora(copy.deepcopy(model), rank=4)
    small = small_file(tuned)
    assert small and all(".up." in name or ".down." in name for name in small)
    large = sum(weights.numel() for weights in model.blocks.parameters() if weights.dim() == 2)
    assert sum(weights.numel() for weights in small.values()) < large / 2
    tuned(torch.randn(2, 3, 16, 16), torch.rand(2)).square().mean().backward()
    learning = {name for name, weights in tuned.named_parameters() if weights.grad is not None}
    assert learning == small.keys()


def test_the_loss_of_the_page():
    numbers = [torch.tensor([x]) for x in (0.10, 0.30, 0.12, 0.28)]
    assert preference_loss(*numbers, strength=50).item() == pytest.approx(0.3133, abs=1e-4)
    better_is_worse = [numbers[i] for i in (1, 0, 3, 2)]
    assert preference_loss(*better_is_worse, strength=50).item() == pytest.approx(1.3133, abs=1e-4)


def test_pairs_have_a_winner():
    marks = torch.tensor([1.0, 5.0, 3.0, 3.0, 2.0, 9.0, 4.0])
    better, worse = pair_up(marks, alike=torch.arange(7))  # the last clip finds no partner
    assert better.tolist() == [1, 5] and worse.tolist() == [0, 4]  # 3 against 3 has no winner
    torch.manual_seed(0)
    better, worse = pair_up(torch.arange(100.0))
    assert (better > worse).all() and len({*better.tolist(), *worse.tolist()}) == 100


def test_similar_clips_meet():
    values = torch.rand(100)
    better, worse = pair_up(torch.rand(100), alike=values)
    assert (values[better] - values[worse]).abs().mean() < 0.05


def test_a_round_follows_the_judge_and_leaves_frozen_weights_alone():
    model = add_lora(finished(), rank=4)
    frozen = {n: w.clone() for n, w in model.named_parameters() if not w.requires_grad}
    clips, labels = torch.randn(16, 3, 16, 16), torch.arange(16) % 12
    pairs = pair_up(clips.mean((1, 2, 3)))
    loss = follow_the_judge(model, clips, pairs, 40, 8, 1e-3, 100, [labels])
    assert loss < 0.693
    now = dict(model.named_parameters())
    assert all(torch.equal(now[name], weights) for name, weights in frozen.items())


def test_a_round_without_winners_changes_nothing():
    model = finished()
    before = copy.deepcopy(model.state_dict())
    pairs = pair_up(torch.zeros(8))
    assert follow_the_judge(model, torch.randn(8, 3, 16, 16), pairs, 5, 4, 1e-2, 100) is None
    assert all(torch.equal(before[name], weights) for name, weights in model.state_dict().items())
