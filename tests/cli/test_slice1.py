"""`flowworld doctor`, `clip`, `world`, and `score`: the commands of the first chapters."""

import hashlib
import json
import socket
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from flowworld.cli import clip, doctor, score, world
from flowworld.cli.main import COMMANDS
from flowworld.core.config import WorldSettings
from flowworld.world.batches import LABELS, save_gif
from flowworld.world.broken import frozen
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_asked

ROOT = Path(__file__).resolve().parents[2]
LAPTOP = doctor.Machine(
    "macOS", "Apple M4 Pro, 24 GB", "mps", memory_gb=24, in_use_gb=10, disk_gb=90
)


@pytest.fixture
def no_network(monkeypatch):
    """Every attempt to reach another computer fails."""

    def refuse(*_):
        raise AssertionError("this command must work offline")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


class Show:
    """Stands in for the browser, and remembers what it was asked to open."""

    def __init__(self):
        self.opened = []

    def __call__(self, address):
        self.opened.append(address)


def test_the_help_lists_all_four():
    assert {"doctor", "clip", "world", "score"} <= set(COMMANDS)


# ---- doctor ----


@pytest.mark.parametrize(
    "changes, track",
    [
        ({}, "Laptop"),
        ({"device": "cpu"}, "Laptop"),
        ({"device": "cuda", "gpu": "RTX 4060", "gpu_gb": 8}, "Laptop"),
        ({"device": "cuda", "gpu": "RTX 4090", "gpu_gb": 23.6}, "Single GPU"),
        ({"device": "cuda", "gpu": "A100", "gpu_gb": 79.2}, "Scale-up"),
    ],
)
def test_the_track_fits_the_hardware(changes, track):
    assert doctor.suggest(replace(LAPTOP, **changes))[0] == track


def test_the_doctor_says_plainly_what_will_not_run():
    def limits(**changes):
        return "\n".join(doctor.limits(replace(LAPTOP, **changes)))

    assert "24 GB" in limits() and "laptop.toml" not in limits()
    assert "laptop.toml" in limits(device="cpu") and "cloud_start.ipynb" in limits(device="cpu")
    assert "8 GB of memory" in limits(memory_gb=8)
    assert "disk" in limits(disk_gb=2) and "disk" not in limits()
    big = {"device": "cuda", "gpu": "RTX 4090", "gpu_gb": 23.6}
    assert "baseline" not in limits(**big) and "baseline" in limits()


def test_a_full_computer_gets_advice():
    assert "Close other programs" in doctor.advice(replace(LAPTOP, in_use_gb=22))
    assert "Close other programs" not in doctor.advice(LAPTOP)


def test_doctor_runs_here(capsys):
    assert doctor.main(["--device", "cpu"]) == 0
    shown = capsys.readouterr().out
    assert torch.__version__ in shown and "Suggested track" in shown
    assert "uv run flowworld clip" in shown


def test_doctor_notices_a_device_that_calculates_wrong_things(capsys):
    assert doctor.main(["--device", "cpu"], works=lambda device: False) == 3
    assert "wrong answer" in capsys.readouterr().err


# ---- clip ----


def test_the_first_clip_works_offline(tmp_path, monkeypatch, no_network, capsys):
    monkeypatch.chdir(tmp_path)
    show = Show()
    assert clip.main([], show=show) == 0
    file = tmp_path / "runs/clips/red-ball.gif"
    assert file.exists() and show.opened == [file.as_uri()]
    assert "red-ball.gif" in capsys.readouterr().out


def test_a_second_clip_never_replaces_the_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        assert clip.main(["white", "triangle", "--steps", "1", "--no-open"]) == 0
    names = sorted(path.name for path in (tmp_path / "runs/clips").iterdir())
    assert names == ["white-triangle-2.gif", "white-triangle.gif"]


@pytest.mark.parametrize("words", [["green", "ball"], ["ball"], ["red", "ball", "--steps", "0"]])
def test_a_wrong_wish_gets_a_clear_answer(words, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert clip.main([*words, "--no-open"]) == 2
    assert "red ball" in capsys.readouterr().err or "--steps" in words
    assert not (tmp_path / "runs").exists()


def test_the_bundled_model_draws_what_we_ask_for():
    """It had only a short training, so the bar is low. One step is far too few."""
    model, wishes = clip.first_model(), torch.arange(12)
    good = score_asked(clip.draw_clips(model, LABELS, steps=10, seed=0), wishes)
    hasty = score_asked(clip.draw_clips(model, LABELS, steps=1, seed=0), wishes)
    assert good["shape"] > 0.8 and good["steady"] > 0.7
    assert hasty["shape"] < 0.2


def test_the_same_seed_gives_the_same_clip():
    model = clip.first_model()
    first, again, other = (
        clip.draw_clips(model, ["blue square"], steps=2, seed=seed) for seed in (1, 1, 2)
    )
    assert (first == again).all() and (first != other).any()


def test_the_bundled_file_is_the_one_in_the_list():
    record = tomllib.loads((ROOT / "artifacts/manifest.toml").read_text(encoding="utf-8"))
    (entry,) = record["bundled"]
    data = (ROOT / entry["file"]).read_bytes()
    assert ROOT / entry["file"] == clip.FIRST_MODEL
    assert len(data) == entry["bytes"] < 10e6
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert entry["license"] and entry["made_by"] == "ch05"


# ---- world ----


def test_world_saves_and_describes_a_clip(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    show, truth = Show(), make_clip(3)
    assert world.main(["--seed", "3"], show=show) == 0
    shown = capsys.readouterr().out
    assert truth.caption in shown and "pixels per frame" in shown
    assert show.opened == [(tmp_path / "runs/clips/world-3.gif").as_uri()]


def test_world_with_all_features_has_sound(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert world.main(["--features", "collisions,hiding,actions,sound", "--no-open"]) == 0
    assert (tmp_path / "runs/clips/world-0.mp4").stat().st_size > 1000
    shown = capsys.readouterr().out
    assert "Your buttons" in shown and "wall" in shown


def test_an_unknown_feature_suggests_the_right_one(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert world.main(["--features", "colisions", "--no-open"]) == 2
    assert "collisions" in capsys.readouterr().err


# ---- score ----


def test_a_real_clip_gets_full_marks_from_its_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for seed in range(4):
        world.main(["--seed", str(seed), "--no-open"])
        found = score.score_file(tmp_path / f"runs/clips/world-{seed}.gif")
        assert min(found["shape"], found["steady"], found["motion"]) >= 0.99
    assert score.main(["runs/clips/world-0.gif"]) == 0
    assert "real clips" in capsys.readouterr().out


def test_larger_pictures_are_read_too(tmp_path):
    settings = WorldSettings(size=64)
    save_gif(tmp_path / "large.gif", clip.enlarge(make_clip(1, (), settings).frames))
    assert score.read_clip(tmp_path / "large.gif").shape == (16, 64, 64, 3)


def test_a_broken_clip_is_marked(tmp_path, capsys):
    save_gif(tmp_path / "frozen.gif", clip.enlarge(frozen(make_clip(0)).frames))
    assert score.main([str(tmp_path / "frozen.gif")]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("speed_ratio"))
    assert "outside" in line


@pytest.mark.parametrize("features", ["collisions", "hiding"])
def test_several_objects_are_refused(features, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    world.main(["--features", features, "--no-open"])
    assert score.main(["runs/clips/world-0.gif"]) == 2
    assert "one object" in capsys.readouterr().err


def test_a_picture_that_is_no_clip_is_refused(tmp_path, capsys):
    rng = np.random.default_rng(0)
    save_gif(tmp_path / "grid.gif", rng.integers(0, 255, (3, 50, 70, 3), dtype=np.uint8))
    assert score.main([str(tmp_path / "grid.gif")]) == 2
    assert score.main([str(tmp_path / "nothing.gif")]) == 2
    assert "nothing.gif" in capsys.readouterr().err


def make_run(folder, sha="a" * 64, **metrics):
    folder.mkdir(parents=True)
    record = {"settings_sha": sha, "minutes": 1.0, "metrics": metrics}
    (folder / "result.json").write_text(json.dumps(record), encoding="utf-8")
    return str(folder)


def test_a_run_without_a_reference_says_so(tmp_path, capsys):
    assert score.main([make_run(tmp_path / "ch05", shape=0.9)], results=tmp_path) == 0
    shown = capsys.readouterr().out
    assert "0.90" in shown and "not yet measured" in shown


def test_a_run_is_compared_with_the_same_settings(tmp_path, capsys):
    reference = {
        "id": "ch05-laptop",
        "kind": "reference",
        "owner": "ch05",
        "command": "x",
        "settings_sha": "a" * 64,
        "git_commit": "b" * 40,
        "seeds": [0, 1, 2],
        "hardware": "x",
        "torch": "2",
        "date": "2027-01-01",
        "metrics": {
            "shape": {"low": 0.9, "high": 0.95, "unit": "0-1"},
            "motion": {"low": 0.9, "high": 0.95, "unit": "0-1"},
        },
        "minutes": 1,
        "peak_memory_gb": 1,
        "cost_usd": 0,
    }
    results = tmp_path / "results"
    results.mkdir()
    (results / "ch05-laptop.json").write_text(json.dumps(reference), encoding="utf-8")
    run = make_run(tmp_path / "ch05", shape=0.92, motion=0.4)
    assert score.main([run], results=results) == 0
    lines = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line}
    assert "inside" in lines["shape"] and "outside" in lines["motion"]
    other = make_run(tmp_path / "ch05-2", sha="c" * 64, shape=0.92)
    score.main([other], results=results)
    assert "not yet measured" in capsys.readouterr().out


def test_a_folder_without_a_result_is_explained(tmp_path, capsys):
    assert score.main([str(tmp_path)]) == 2
    assert "result.json" in capsys.readouterr().err
