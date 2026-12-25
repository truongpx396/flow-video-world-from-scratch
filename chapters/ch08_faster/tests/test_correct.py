"""The optimizer, the average, the second task, and the measuring tools do what the page says."""

import time

import pytest
import torch

from chapters.ch08_faster.summary import verdict
from flowworld.core.checkpoint import load_training, save_training
from flowworld.models.video_dit import VideoDiT
from flowworld.train.evaluate import ClipReader
from flowworld.train.feature_alignment import FeatureAlignment, reader_features
from flowworld.train.optimizers import MuonAdamW, WeightAverage, equal_directions
from flowworld.train.speed import Stopwatch, compiled


@pytest.mark.parametrize("shape", [(32, 32), (16, 64), (64, 16)])
def test_all_directions_become_about_equally_strong(shape):
    torch.manual_seed(0)
    ways, strength, back = torch.linalg.svd(torch.randn(shape), full_matrices=False)
    matrix = ways * torch.linspace(1, 20, len(strength)) @ back
    after = torch.linalg.svdvals(equal_directions(matrix))
    assert after.min() > 0.5 and after.max() < 1.3


def test_only_the_matrices_inside_the_blocks_use_muon():
    model = VideoDiT(width=48, depth=2, heads=2, frames=4)
    inside, others = MuonAdamW(model).param_groups
    assert inside["muon"] and all(weights.dim() == 2 for weights in inside["params"])
    ids = {id(weights) for weights in inside["params"]}
    assert id(model.blocks[0].ask.ask.weight) in ids
    assert not ids & {id(model.enter.weight), id(model.leave.weight), id(model.places)}
    trained = sum(weights.requires_grad for weights in model.parameters())
    assert len(inside["params"]) + len(others["params"]) == trained


def test_the_average_moves_fast_at_the_start_and_slowly_later():
    layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(layer.weight)
    average = WeightAverage(layer, keep=0.9)
    torch.nn.init.ones_(layer.weight)
    average.update(layer)
    assert average.model.weight.item() == pytest.approx(10 / 11)
    average.count = 10_000
    torch.nn.init.zeros_(layer.weight)
    average.update(layer)
    assert average.model.weight.item() == pytest.approx(0.9 * 10 / 11)
    assert not average.model.weight.requires_grad


@pytest.mark.parametrize(("size", "patch", "channels"), [(32, 4, 3), (16, 2, 4)])
def test_the_second_task_trains_the_blocks_before_it_and_nothing_else(size, patch, channels):
    model = VideoDiT(48, 4, 2, patch, frames=4, size=size, channels=channels)
    for block in model.blocks:  # a new block does nothing, so nothing could learn through it
        torch.nn.init.normal_(block.adapt[1].weight, std=0.01)
    reader = ClipReader().requires_grad_(False)
    helper = FeatureAlignment(model, reader_features(reader), 2, 48, 16)
    model(torch.randn(2, 4, channels, size, size), torch.rand(2))
    loss = helper.loss(torch.randn(2, 4, 3, 32, 32))
    loss.backward()
    assert 0 <= loss.item() <= 2
    touched = [block.ask.ask.weight.grad is not None for block in model.blocks]
    assert touched == [True, True, True, False]


def test_the_stopwatch_adds_up_parts():
    watch = Stopwatch(torch.device("cpu"))
    for _ in range(2):
        with watch.part("sleep"):
            time.sleep(0.02)
    assert list(watch.seconds) == ["sleep"] and 0.035 < watch.seconds["sleep"] < 1


def test_a_failed_compilation_returns_the_model_and_the_reason(monkeypatch):
    def refuse(model):
        raise RuntimeError("not on this device\nmore text")

    monkeypatch.setattr(torch, "compile", refuse)
    layer = torch.nn.Linear(2, 2)
    assert compiled(layer, torch.ones(1, 2)) == (layer, "RuntimeError: not on this device")


def test_verdicts():
    assert verdict(speed=2, memory=1, quality=0) == "yes"
    assert verdict(speed=1.02, memory=1, quality=0.01) == "no"  # only noise
    assert verdict(speed=0.5, memory=1, quality=0) == "no"
    assert verdict(speed=2, memory=1, quality=-0.2) == "depends"
    assert verdict(speed=0.5, memory=0.2, quality=0) == "depends"


def test_a_reloaded_optimizer_goes_on_exactly(tmp_path):
    """Once, the step count came back with fewer digits, and a resumed run differed a little."""

    def make():
        torch.manual_seed(0)
        model = torch.nn.ModuleDict(
            {"blocks": torch.nn.Linear(6, 6), "norm": torch.nn.Linear(6, 6)}
        )
        return model, MuonAdamW(model, lr=0.01)

    def step(model, optimizer, number):
        x = torch.randn(4, 6, generator=torch.Generator().manual_seed(number))
        optimizer.zero_grad()
        model["norm"](model["blocks"](x)).square().mean().backward()
        optimizer.step()

    whole, first, second = make(), make(), make()
    for number in range(6):
        step(*whole, number)
        step(*(first if number < 2 else second), number)
        if number == 1:
            save_training(tmp_path, *first, {}, {}, "test")
            load_training(tmp_path, *second)
    pairs = zip(whole[0].parameters(), second[0].parameters(), strict=True)
    assert all(torch.equal(one, two) for one, two in pairs)
