"""Batches for training: right shapes, right labels, and exact ways there and back."""

import numpy as np
import torch
from PIL import Image

from flowworld.core.config import WorldSettings
from flowworld.world import broken
from flowworld.world.batches import (
    LABELS,
    TRAIN_SEEDS,
    action_batch,
    clip_batch,
    grid,
    label_of,
    picture_batch,
    save_gif,
    to_frames,
    to_model,
)
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_asked, score_pictures


def test_shapes_and_range():
    clips, labels = clip_batch(5, WorldSettings(frames=4))
    assert clips.shape == (5, 4, 3, 32, 32) and labels.shape == (5,)
    assert clips.min() == -1 and clips.max() <= 1
    assert picture_batch(3)[0].shape == (3, 3, 32, 32)


def test_the_seed_of_pytorch_decides_the_clips():
    torch.manual_seed(1)
    first = clip_batch(4)
    torch.manual_seed(1)
    assert all(torch.equal(a, b) for a, b in zip(first, clip_batch(4), strict=True))


def test_training_never_uses_the_small_seeds():
    assert TRAIN_SEEDS >= 1_000_000


def test_frames_survive_the_way_there_and_back():
    frames = make_clip(3).frames
    assert np.array_equal(to_frames(to_model(frames)), frames)


def test_labels_name_the_object_and_the_scores_agree():
    clips = [make_clip(seed) for seed in range(60)]
    labels = np.array([label_of(clip) for clip in clips])
    for clip, label in zip(clips, labels, strict=True):
        assert LABELS[label] == f"{clip.objects[0]['color']} {clip.objects[0]['shape']}"
    frames = np.stack([clip.frames for clip in clips])
    assert score_pictures(frames[:, 0], labels)["right_object"] >= 0.98
    assert score_pictures(frames[:, 0], (labels + 1) % 12)["right_object"] == 0
    scores = score_asked(frames, labels)
    assert min(scores[k] for k in ("shape", "steady", "motion")) >= 0.99
    assert 0.8 < scores["speed_ratio"] < 1.2
    wrong = np.stack([broken.wrong_color(clip).frames for clip in clips])
    assert score_asked(wrong, labels)["shape"] == 0


def test_grid_and_animation(tmp_path):
    clips = np.stack([make_clip(seed).frames for seed in range(6)])
    table = grid(clips, columns=3, scale=2)
    assert table.shape == (16, 2 * 34 * 2, 3 * 34 * 2, 3)
    save_gif(tmp_path / "a.gif", table)
    assert Image.open(tmp_path / "a.gif").n_frames == 16


def test_action_batches_hold_clips_and_their_actions():
    clips, actions = action_batch(3, WorldSettings(features=["actions"], frames=8))
    assert clips.shape == (3, 8, 3, 32, 32) and actions.shape == (3, 8)
    assert actions.dtype == torch.int64 and 0 <= actions.min() and actions.max() <= 4
