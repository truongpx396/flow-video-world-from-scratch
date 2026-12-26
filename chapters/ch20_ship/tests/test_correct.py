"""Small weights stay close to the old ones, and the step cache is exact when it is off."""

import copy

import pytest
import torch
from torch import nn

from flowworld.flow.samplers import euler_step, generate
from flowworld.flow.step_cache import StepCache
from flowworld.models.causal_dit import CausalDiT
from flowworld.models.dit import DiT
from flowworld.models.quantize import SmallLinear, megabytes, shrink
from flowworld.models.video_dit import VideoDiT


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = VideoDiT(32, 4, 2, 8, 4, 16)
    for weights in model.parameters():
        if not weights.any():
            nn.init.normal_(weights, std=0.05)
    return model


def test_the_numbers_of_the_page():
    layer = nn.Linear(4, 1, bias=False)
    layer.weight.data = torch.tensor([[0.50, -1.27, 0.02, 0.31]])
    eight, four = SmallLinear(layer, 8), SmallLinear(layer, 4)
    assert eight.numbers[0, 0, :4].tolist() == [50, -127, 2, 31]
    assert torch.allclose(eight.weight(), layer.weight, atol=1e-3)
    assert torch.allclose(four.weight(), torch.tensor([[0.544, -1.27, 0.0, 0.363]]), atol=1e-3)


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("inputs", [5, 16, 48])
def test_no_weight_moves_more_than_half_a_step(bits, inputs):
    layer = nn.Linear(inputs, 7)
    small = SmallLinear(layer, bits)
    assert small.weight().shape == layer.weight.shape
    step = layer.weight.abs().max() / (2 ** (bits - 1) - 1)
    assert (small.weight() - layer.weight).abs().max() <= 0.51 * step
    x = torch.randn(3, inputs)
    far = (small(x) - layer(x)).abs().max()
    assert far <= 0.51 * step * x.abs().sum(1).max()


def test_a_row_of_zeros_stays_zero():
    layer = nn.Linear(16, 2)
    nn.init.zeros_(layer.weight)
    assert not SmallLinear(layer, 4).weight().any()


@pytest.mark.parametrize("kind", [DiT, VideoDiT, CausalDiT])
def test_sensitive_parts_stay_and_everything_else_shrinks(kind):
    model = {
        DiT: lambda: DiT(32, 2, 2, 8, 16),
        VideoDiT: lambda: VideoDiT(32, 2, 2, 8, 4, 16),
        CausalDiT: lambda: CausalDiT(32, 2, 2, 8, 4, 16),
    }[kind]()
    before = copy.deepcopy(model.state_dict())
    small = shrink(model, bits=4)
    assert isinstance(small.enter, nn.Linear) and isinstance(small.leave, nn.Linear)
    left = [name for name, layer in small.blocks.named_modules() if isinstance(layer, nn.Linear)]
    assert not left
    assert all(torch.equal(before[name], x) for name, x in model.state_dict().items())
    assert megabytes(shrink(model, 4, keep=())) < megabytes(small) < 0.5 * megabytes(model)


def test_eight_bits_change_the_answer_by_less_than_one_percent(model):
    x, t = torch.randn(2, 4, 3, 16, 16), torch.rand(2)
    exact, ours = model(x, t), shrink(model, 8, keep=())(x, t)
    assert (ours - exact).norm() < 0.01 * exact.norm()


def test_a_cache_that_is_off_changes_nothing(model):
    x, label = torch.randn(3, 4, 3, 16, 16), torch.tensor([1, 5, 11])
    cache = StepCache(model, limit=0)
    with torch.no_grad():
        exact = generate(lambda z, t: model(z, t, label), x, 6, euler_step)
    ours = generate(lambda z, t: cache(z, t, label), x, 6, euler_step)
    assert torch.allclose(ours, exact, atol=1e-5)
    assert (cache.full, cache.reused) == (6, 0)


def test_a_cache_reuses_and_forgets(model):
    x = torch.randn(1, 4, 3, 16, 16)
    cache = StepCache(model, limit=1e9)
    generate(cache, x, 5, euler_step)
    assert (cache.full, cache.reused) == (1, 4)
    first = generate(cache, x, 5, euler_step)  # a new video starts again by itself
    assert (cache.full, cache.reused) == (1, 4)
    cache.start_again()
    assert torch.equal(generate(cache, x, 5, euler_step), first)


def test_the_change_of_the_page():
    cache = StepCache(None, limit=0.10)
    now = torch.tensor([2.1, -1.0, 0.9])
    assert not cache.little_changed(now)  # there is nothing to compare with
    cache.first = torch.tensor([2.0, -1.0, 1.0])
    assert cache.little_changed(now)
    cache.limit = 0.02
    assert not cache.little_changed(now)
