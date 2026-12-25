"""The CoinRun converter: right shapes, plain output, and no code from strange files."""

import pickle

import numpy as np
import pytest

from tools.make_coinrun_sample import cut_clips, read_episode, save_sample


def record(length, seed=0, **changes):
    rng = np.random.default_rng(seed)
    video = rng.integers(0, 256, (length, 64, 64, 3), np.uint8)
    facts = {
        "raw_video": video.tobytes(),
        "sequence_length": length,
        "actions": rng.integers(0, 15, length),
    }
    return pickle.dumps(facts | changes), video, facts["actions"]


def test_frames_and_actions_stay_together(tmp_path):
    made = [record(length, seed) for seed, length in enumerate((40, 10, 50, 40))]
    sample = cut_clips((data for data, _, _ in made), clips=2, frames=16)
    assert sample["frames"].shape == (2, 16, 64, 64, 3)
    _, video, actions = made[2]  # the recording with 10 frames is too short, so it is skipped
    assert np.array_equal(sample["frames"][1], video[17:33])
    assert np.array_equal(sample["actions"][1], actions[17:33])
    save_sample(tmp_path / "sample.npz", sample, "made up")
    with np.load(tmp_path / "sample.npz", allow_pickle=False) as file:
        assert np.array_equal(file["frames"], sample["frames"]) and "level" in str(file["caption"])


def test_too_few_recordings_are_an_error():
    with pytest.raises(ValueError, match="only 1"):
        cut_clips([record(20)[0]], clips=2, frames=16)


def test_actions_that_do_not_fit_are_an_error():
    with pytest.raises(ValueError, match="do not fit"):
        read_episode(record(20, actions=np.zeros(19, int))[0])


class Trap:
    def __reduce__(self):
        return print, ("this code must never run",)


def test_a_file_that_wants_to_run_code_is_refused(capsys):
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        read_episode(pickle.dumps({"raw_video": Trap()}))
    assert capsys.readouterr().out == ""
