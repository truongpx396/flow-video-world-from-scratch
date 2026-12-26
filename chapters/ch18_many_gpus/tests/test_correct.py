"""Two workers give the same update as one, and each one sees other data."""

import pytest
import torch

from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.train.multi_gpu import (
    average,
    check_different,
    gradients_in_halves,
    teach_together,
    together,
)


@pytest.fixture(scope="module")
def model():
    """A small model in which every weight matters."""
    torch.manual_seed(0)
    model = DiT(width=16, depth=3, heads=2, patch=4, size=8)
    for weights in model.parameters():
        if not weights.any():
            torch.nn.init.normal_(weights, std=0.2)
    return model


def batch(count=8):
    pictures, t = torch.randn(count, 3, 8, 8), torch.rand(count)
    x_t, way = mix(pictures, torch.randn_like(pictures), t)
    return x_t, t, torch.arange(count) % 12, way


def test_the_average_of_the_page():
    assert together(average, [3, 7]) == [5, 5]
    assert together(average, [1, 2, 6], workers=3) == [3, 3, 3]


def test_two_workers_make_the_same_steps_as_one(model):
    before = [weights.clone() for weights in model.parameters()]
    batches = [batch() for _ in range(3)]
    alone = together(teach_together, model, batches, workers=1)[0]
    first, second = together(teach_together, model, batches)
    assert all(map(torch.equal, first, second))
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(alone, first, strict=True))
    assert not any(torch.allclose(a, b, atol=1e-5) for a, b in zip(alone, before, strict=True))
    # The workers have their own copies. The model of this program must not change.
    assert all(map(torch.equal, before, model.parameters()))


def test_two_halves_have_the_gradients_of_the_whole_model(model):
    x_t, t, labels, way = batch()
    model.zero_grad()
    (model(x_t, t, labels) - way).square().mean().backward()
    whole = {name: weights.grad.clone() for name, weights in model.named_parameters()}
    model.zero_grad()
    first, second = together(gradients_in_halves, model, x_t, t, labels, way)
    assert not first.keys() & second.keys()
    joined = first | second
    assert joined.keys() == whole.keys()
    for name, gradient in whole.items():
        assert torch.allclose(joined[name], gradient, rtol=1e-3, atol=1e-6), name


def job_with_own_seed(shift):
    """Runs in a worker: draw a batch, and compare it with the other worker."""
    from flowworld.train.multi_gpu import own_seed

    torch.manual_seed(own_seed(7) if shift else 7)
    numbers = torch.randn(4, 3)
    check_different(numbers)
    return numbers


def test_each_worker_sees_other_data():
    first, second = together(job_with_own_seed, True)
    assert not torch.isclose(first, second).any()


def test_the_same_data_stops_the_run():
    with pytest.raises(Exception, match="the same examples"):
        together(job_with_own_seed, False)
