"""The scores, the distance, and the statistics agree with known answers."""

import math
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from flowworld.train.evaluate import blind_order, by_luck, feature_distance, honest_winner
from flowworld.world.scores import score_asked

CHAPTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "summary.py"))


def test_the_distance_worked_out_by_hand():
    real, ours = torch.tensor([[1.0], [2], [3]]), torch.tensor([[2.0], [5], [8]])
    assert feature_distance(real, ours) == pytest.approx(13)


def test_equal_crowds_have_no_distance_and_the_order_does_not_matter():
    a, b = torch.randn(300, 6), 2 * torch.randn(200, 6) + 1
    assert feature_distance(a, a) == pytest.approx(0, abs=1e-5)
    assert feature_distance(a, b) == pytest.approx(feature_distance(b, a))
    assert feature_distance(a, a[torch.randperm(300)]) == pytest.approx(0, abs=1e-5)


def test_the_distance_of_dependent_features_matches_the_full_formula():
    """Compare with the square root of the table, calculated in another way."""
    torch.manual_seed(0)
    a = torch.randn(500, 4, dtype=torch.float64) @ torch.randn(4, 4, dtype=torch.float64)
    b = torch.randn(500, 4, dtype=torch.float64) @ torch.randn(4, 4, dtype=torch.float64) + 0.5
    ca, cb = torch.cov(a.T), torch.cov(b.T)

    def root(m):
        values, vectors = torch.linalg.eigh(m)
        return vectors @ torch.diag(values.clamp(min=0).sqrt()) @ vectors.T

    shared = root(root(ca) @ cb @ root(ca)).trace()
    centers = (a.mean(0) - b.mean(0)).square().sum()
    expected = centers + ca.trace() + cb.trace() - 2 * shared
    assert feature_distance(a, b) == pytest.approx(expected.item())


@pytest.mark.parametrize("wins, games", [(3, 3), (9, 10), (15, 20), (0, 5)])
def test_luck_is_the_same_as_counting_all_coin_throws(wins, games):
    ways = sum(bin(throws).count("1") >= wins for throws in range(2**games))
    assert by_luck(wins, games) == pytest.approx(ways / 2**games)


def test_the_blind_order_is_fair_and_can_be_repeated():
    order = blind_order(4000)
    assert abs(order.float().mean().item() - 0.5) < 0.03
    assert torch.equal(order, blind_order(4000)) and not torch.equal(order, blind_order(4000, 1))


def test_a_winner_needs_three_seeds_and_no_overlap():
    assert honest_winner([0.7, 0.8, 0.75], [0.78, 0.9, 0.85]) == "no clear winner"
    assert honest_winner([0.7, 0.8, 0.75], [0.81, 0.9, 0.85]) == "the second"
    assert honest_winner([0.9, 0.95, 0.99], [0.81, 0.9, 0.7]) == "no clear winner"  # both have 0.9
    assert honest_winner([0.9, 0.95], [0.1, 0.2, 0.3]) == "not enough seeds"


def test_the_model_that_knows_everything_by_heart_gives_the_exact_average():
    clips = torch.tensor([2.0, 6.0]).view(2, 1, 1, 1, 1)
    model = CHAPTER["ByHeart"](clips, torch.tensor([0, 1]))
    x, t = 3.0, 0.5
    likely = [math.exp(-(((x - t * c) / (1 - t)) ** 2) / 2) for c in (2.0, 6.0)]
    guess = (2 * likely[0] + 6 * likely[1]) / sum(likely)
    arrow = model(torch.full((1, 1, 1, 1, 1), x), torch.tensor([t]))
    assert arrow.item() == pytest.approx((guess - x) / (1 - t), abs=1e-4)
    only_first = model(torch.full((1, 1, 1, 1, 1), x), torch.tensor([t]), torch.tensor([0]))
    assert only_first.item() == pytest.approx((2 - x) / (1 - t), abs=1e-4)


@pytest.fixture(scope="module")
def patients():
    clips, labels = CHAPTER["known_clips"](each=4)
    wishes = torch.arange(24) % 12
    made = CHAPTER["broken_models"](clips, labels, wishes)
    return {name: score_asked(clips, wishes) for name, clips in made.items()}


def test_the_healthy_model_passes_every_score(patients):
    healthy = patients["healthy"]
    assert min(healthy[k] for k in ("shape", "steady", "motion")) > 0.95
    assert 0.8 < healthy["speed_ratio"] < 1.2


@pytest.mark.parametrize("name", ["frozen", "swapped", "too early", "strangers"])
def test_each_broken_model_is_caught_by_its_planned_score(patients, name):
    planned = CHAPTER["CAUGHT_BY"][name]
    assert patients[name][planned] < 0.4, patients[name]


def test_a_frozen_model_fools_all_other_scores(patients):
    assert min(patients["frozen"][k] for k in ("shape", "steady", "motion")) > 0.95


def test_missing_model_is_explained(tmp_path):
    with pytest.raises(CHAPTER["ConfigError"], match="Train chapter 05 first"):
        CHAPTER["my_clips"](tmp_path, torch.arange(2))


def test_a_model_of_chapter_05_can_be_examined(tmp_path):
    from flowworld.core.checkpoint import save_checkpoint
    from flowworld.models.video_dit import VideoDiT

    settings = {
        "model": {"width": 48, "depth": 2, "heads": 2, "patch": 4, "attention": "split"},
        "world": {"frames": 16, "size": 32},
    }
    path = tmp_path / "checkpoints" / "last" / "model.safetensors"
    save_checkpoint(path, VideoDiT(48, 2, 2).state_dict(), settings, "practice-world-1")
    made = CHAPTER["my_clips"](tmp_path, torch.arange(2))
    assert made.shape == (2, 16, 32, 32, 3) and made.dtype == np.uint8
