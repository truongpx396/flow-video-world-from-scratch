"""The planner shows what it assumes, refuses the impossible, and counts like PyTorch."""

import json
import re

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from flowworld.capstone.tiers import load_tier
from flowworld.cli.main import main
from flowworld.core.budget import (
    GPUS,
    HIGH,
    LOW,
    Clips,
    count_weights,
    hours_for,
    make_plan,
    memory_gb,
    published_sizes,
    training_work,
    work_per_clip,
)
from flowworld.core.results import RESULTS
from flowworld.models.video_dit import VideoDiT

CARD = GPUS["rtx4090"]


def test_a_tiny_example_by_hand():
    clips = Clips(frames=2, patches=3)  # 6 tokens
    layers = 12 * 6 * 4 * 4 * 2  # tokens * width * width * blocks
    looks = 2 * 6 * 4 * (3 + 2)  # one block looks at 3 places, and the other one at 2 frames
    assert work_per_clip(4, 2, clips) == 2 * (layers + looks) == 2 * (2304 + 240)
    assert training_work(4, 2, clips, 10) == 30 * 2 * 2544


@pytest.mark.parametrize("width, depth, frames", [(192, 6, 16), (384, 8, 32)])
def test_the_formula_agrees_with_the_counter_of_pytorch(width, depth, frames):
    model = VideoDiT(width, depth, 6, 4, frames, 32)
    x, t = torch.randn(1, frames, 3, 32, 32), torch.rand(1)
    with FlopCounterMode(display=False) as counter:
        model(x, t).sum().backward()
    ours = training_work(width, depth, Clips(frames, 64), 1)
    assert ours == pytest.approx(counter.get_total_flops(), rel=0.03)
    weights = sum(x.numel() for x in model.parameters())
    assert count_weights(width, depth) == pytest.approx(weights, rel=0.05)


def test_the_memory_of_the_way_back():
    """Count the numbers that PyTorch really keeps for one clip."""
    clips, kept = Clips(8, 64), []
    model = VideoDiT(192, 6, 6, 4, 8, 32)
    own = {x.untyped_storage().data_ptr() for x in [*model.parameters(), *model.buffers()]}

    def pack(x):
        kept.append(x)  # hold it, so that its place in memory is not used again
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        model(torch.randn(1, 8, 3, 32, 32), torch.rand(1))
    places = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in kept}
    numbers = sum(size for place, size in places.items() if place not in own) / 4
    ours = memory_gb(192, 6, clips, 1) - memory_gb(192, 6, clips, 0)
    assert ours * 1024**3 / 2 == pytest.approx(numbers, rel=0.1)


def test_a_larger_budget_gives_a_larger_model_and_stays_inside():
    plans = [make_plan(hours, CARD) for hours in (1, 5, 24, 200)]
    sizes = [plan.weights for plan in plans]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    for plan, hours in zip(plans, (1, 5, 24, 200), strict=True):
        assert plan.quick_hours < plan.hours <= hours
        assert plan.hours < plan.slow_hours == pytest.approx(plan.hours * 0.3 / LOW)
        assert plan.memory_gb <= 0.8 * CARD.memory_gb


def test_the_size_for_one_day_is_near_the_published_ones():
    """Two papers fitted the best size for this much work. We want the same order of size."""
    plan = make_plan(24, CARD)
    work = training_work(plan.width, plan.depth, plan.clips, plan.steps * plan.batch)
    sizes = published_sizes(work)
    assert min(sizes.values()) / 2 < plan.weights < 2 * max(sizes.values())


def test_the_plan_shows_its_assumptions(capsys):
    assert main(["plan", "--hours", "24", "--gpu", "RTX 4090", "--usd-per-hour", "0.5"]) == 0
    said = capsys.readouterr().out
    for word in ("million weights", "different clips", "steps with", "Time", "Memory", "US$"):
        assert word in said
    assumed = said.split("This plan assumes:")[1]
    for word in (
        "tokens each",
        "30%",
        "15%",
        "45%",
        "400 video tokens",
        "100 times",
        "not tested yet",
    ):
        assert word in assumed
    assert float(re.search(r"US\$([\d.]+)", said)[1]) <= 12


@pytest.mark.parametrize(
    "more, word",
    [
        (["--hours", "0", "--gpu", "a100"], "more than 0"),
        (["--hours", "5", "--gpu", "rtx4900"], "Did you mean `rtx4090`"),
        (["--hours", "0.0001", "--gpu", "t4"], "too small"),
        (["--hours", "24", "--gpu", "rtx4090", "--weights", "1e9"], "needs about"),
        (["--hours", "900000", "--gpu", "t4", "--frames", "2000"], "memory"),
        (["--hours", "5", "--gpu", "t4", "--share", "3"], "share"),
    ],
)
def test_impossible_budgets_are_refused(capsys, more, word):
    assert main(["plan", *more]) == 2
    captured = capsys.readouterr()
    assert word in captured.err + captured.out


def test_this_computer_can_be_measured(capsys, monkeypatch):
    from flowworld.cli import plan

    monkeypatch.setattr(plan, "pick_device", lambda: torch.device("cpu"))
    assert main(["plan", "--hours", "10", "--gpu", "this"]) == 0
    said = capsys.readouterr().out
    assert "just measured" in said and "on paper" not in said


@pytest.mark.parametrize("tier", ["laptop", "baseline"])
def test_predictions_match_saved_results(tier):
    """The measured hours lie between our quick and our slow guess. Only for cards that we know."""
    path = RESULTS / f"capstone-{tier}.json"
    if not path.exists():
        pytest.skip(f"{path.name} is not yet measured")
    result = json.loads(path.read_text(encoding="utf-8"))
    card = next((gpu for gpu in GPUS.values() if gpu.name in result["hardware"]), None)
    if card is None:
        pytest.skip(f"no speed on paper for {result['hardware']}")
    settings = load_tier(tier)
    size, plan = settings.config.model, settings.plan
    world = settings.config.world
    side = world.size // (4 if size.space == "latent" else 1) // size.patch
    count = (plan.base_steps + plan.world_steps + plan.sound_steps) * settings.config.train.batch
    clips = Clips(world.frames, side * side)
    slow, quick = (hours_for(size.width, size.depth, clips, count, card, s) for s in (LOW, HIGH))
    assert quick < result["minutes"] / 60 < 1.5 * slow
