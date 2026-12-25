"""Planted mistakes are found, each removal has a reason, and video files are read correctly."""

import numpy as np
import pytest
import torch

from chapters.ch09_data.summary import make_messy_folder
from flowworld.core.config import WorldSettings
from flowworld.data.buckets import bucket_batches, choose_bucket, fit_to_bucket
from flowworld.data.captions import write_caption
from flowworld.data.clean import clean_folder, find_cuts
from flowworld.data.read_video import find_videos, read_video, save_video
from flowworld.world.clip import make_clip
from flowworld.world.scores import read_caption


def clip_frames(seed, frames=16, size=32, features=()):
    return make_clip(seed, features, WorldSettings(size=size, frames=frames)).frames


@pytest.fixture(scope="module")
def messy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("messy")
    truth = make_messy_folder(folder, count=120, length=8, seed=1)
    clips, report = clean_folder(folder, length=8)
    return truth, clips, report


def lines_of(messy, kind):
    truth, _, report = messy
    return [line for line in report if truth[line["file"]]["kind"] == kind]


@pytest.mark.parametrize(("fps", "repeat"), [(10, 1), (20, 2), (30, 3)])
def test_every_frame_rate_gives_the_same_clip(tmp_path, fps, repeat):
    frames = clip_frames(0, 12, 96)
    save_video(tmp_path / "a.mp4", frames.repeat(repeat, axis=0), fps, quality=10)
    video = read_video(tmp_path / "a.mp4")
    assert video.shape == (12, 32, 32, 3) and video.dtype == np.uint8
    small = frames.reshape(12, 32, 3, 32, 3, 3).mean((2, 4))
    assert np.abs(video - small).mean() < 2


def test_a_wide_video_keeps_its_middle_or_its_form(tmp_path):
    wide = np.pad(clip_frames(0, 6, 64), ((0, 0), (0, 0), (32, 32), (0, 0)))
    save_video(tmp_path / "wide.mp4", wide, quality=10)
    assert read_video(tmp_path / "wide.mp4").shape == (6, 32, 32, 3)
    assert read_video(tmp_path / "wide.mp4", square=False).shape == (6, 32, 64, 3)


def test_only_video_files_are_found_in_a_fixed_order(tmp_path):
    (tmp_path / "more").mkdir()
    for name in ("b.mp4", "a.MOV", "notes.txt", "more/c.webm"):
        (tmp_path / name).touch()
    assert [p.name for p in find_videos(tmp_path)] == ["a.MOV", "b.mp4", "c.webm"]


@pytest.mark.parametrize("features", [(), ("collisions",)])
def test_planted_cuts_are_found_and_motion_is_not_a_cut(features):
    clips = [clip_frames(seed, 24, features=features) for seed in range(100)]
    glued = [np.concatenate([a[:12], b[:12]]) for a, b in zip(clips, clips[1:], strict=False)]
    assert np.mean([find_cuts(clip) == [12] for clip in glued]) > 0.95
    assert np.mean([find_cuts(clip) == [] for clip in clips]) > 0.98


def test_no_kept_clip_contains_a_planted_cut(messy):
    truth, _, _ = messy
    kept = [line for line in lines_of(messy, "cut") if line["kept"]]
    bad = [x for x in kept if x["first"] < truth[x["file"]]["cut"] < x["last"]]
    assert len(kept) > 10 and len(bad) <= 1


def test_every_planted_mistake_gets_the_right_reason(messy):
    for kind, reason in (("still", "nothing moves"), ("broken", "cannot be read")):
        assert {line["reason"] for line in lines_of(messy, kind)} == {reason}
    assert {line["reason"] for line in lines_of(messy, "short")} == {"too short"}
    copies = [line["reason"].startswith("copy of video_") for line in lines_of(messy, "copy")]
    assert len(copies) > 10 and np.mean(copies) > 0.9
    good = [line["kept"] for line in lines_of(messy, "good")]
    assert np.mean(good) > 0.95


def test_each_removal_has_a_reason_and_no_file_is_forgotten(messy):
    truth, clips, report = messy
    assert {line["file"] for line in report} == set(truth)
    assert all(bool(line["reason"]) != line["kept"] for line in report)
    assert sum(line["kept"] for line in report) == len(clips)


def test_an_empty_folder_gives_no_clips(tmp_path):
    clips, report = clean_folder(tmp_path, length=8)
    assert clips.shape == (0, 8, 32, 32, 3) and report == []


@pytest.mark.parametrize("features", [(), ("collisions",)])
def test_captions_name_the_objects(features):
    clips = [make_clip(seed, features) for seed in range(60)]
    right = [
        set(read_caption(write_caption(clip.frames))[0]) == set(read_caption(clip.caption)[0])
        for clip in clips
    ]
    assert np.mean(right) > 0.95
    assert write_caption(np.zeros((8, 32, 32, 3), np.uint8)) == ""


BUCKETS = [(16, 32, 32), (16, 24, 40), (16, 40, 24), (8, 32, 32)]


def test_the_longest_and_most_similar_bucket_wins():
    assert choose_bucket((40, 720, 1280), BUCKETS) == (16, 24, 40)
    assert choose_bucket((40, 1280, 720), BUCKETS) == (16, 40, 24)
    assert choose_bucket((15, 720, 1280), BUCKETS) == (8, 32, 32)
    assert choose_bucket((7, 32, 32), BUCKETS) is None


def test_batches_are_equal_in_shape_and_use_each_clip_once():
    rng = np.random.default_rng(0)
    shapes = [tuple(rng.integers((4, 40, 40), (40, 100, 100)).tolist()) for _ in range(100)]
    batches = bucket_batches(shapes, BUCKETS, batch=8)
    for bucket, numbers in batches:
        assert 1 <= len(numbers) <= 8
        assert {choose_bucket(shapes[n], BUCKETS) for n in numbers} == {bucket}
    used = sorted(number for _, numbers in batches for number in numbers)
    assert used == [n for n, shape in enumerate(shapes) if shape[0] >= 8]
    assert batches == bucket_batches(shapes, BUCKETS, batch=8)
    assert batches != bucket_batches(shapes, BUCKETS, batch=8, seed=1)


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize(("height", "width"), [(72, 128), (128, 72), (64, 64), (33, 47)])
def test_fitting_keeps_the_middle_and_never_stretches(bucket, height, width):
    clip = torch.zeros(20, 3, height, width)
    clip[..., height // 2 - 3 : height // 2 + 3, width // 2 - 3 : width // 2 + 3] = 1
    fitted = fit_to_bucket(clip, bucket)
    assert fitted.shape == (bucket[0], 3, *bucket[1:])
    rows, columns = fitted[0, 0].sum(1), fitted[0, 0].sum(0)
    high = rows.sum() / columns.max()
    wide = rows.sum() / rows.max()
    assert high == pytest.approx(wide, rel=0.25)  # the square is still a square
    middle = (torch.arange(bucket[1]) * rows).sum() / rows.sum()
    assert abs(middle - (bucket[1] - 1) / 2) < 1
