"""The whole recipe, from clips to a finished video, with tiny stand-ins for the large parts."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers", reason="needs: uv sync --group compare")
from diffusers import AutoencoderKLWan, WanTransformer3DModel  # noqa: E402
from transformers import BatchEncoding, UMT5Config, UMT5EncoderModel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finetune  # noqa: E402

from flowworld.core.checkpoint import load_checkpoint  # noqa: E402
from flowworld.data.read_video import find_videos, read_video  # noqa: E402

SIZE = ["--height", "32", "--width", "32", "--frames", "5"]


def tokenizer(texts, max_length, **_):
    """One number for each letter, and zeros at the end."""
    max_length = 24
    ids = torch.zeros(len(texts), max_length, dtype=torch.long)
    for row, text in zip(ids, texts, strict=True):
        letters = torch.tensor([ord(letter) % 60 + 2 for letter in text] + [1])[:max_length]
        row[: len(letters)] = letters
    return BatchEncoding({"input_ids": ids, "attention_mask": (ids > 0).long()})


def stand_in(package, kind, folder, **_):
    torch.manual_seed(7)  # like a file on disk: always the same weights
    if kind == "AutoTokenizer":
        return tokenizer
    if kind == "UMT5EncoderModel":
        small = dict(d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2, vocab_size=64)
        return UMT5EncoderModel(UMT5Config(**small))
    if kind == "AutoencoderKLWan":
        return AutoencoderKLWan(base_dim=8, num_res_blocks=1)
    return WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, text_dim=8, freq_dim=16, ffn_dim=32,
        num_layers=2,
    )  # fmt: skip


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(finetune, "load", stand_in)
    monkeypatch.chdir(tmp_path)

    def command(*words):
        finetune.main([*words, "--device", "cpu"])

    return command


@pytest.mark.parametrize("kind", ["video", "world"])
def test_from_clips_to_a_finished_video(run, kind):
    world = ["--world"] if kind == "world" else []
    run("practice", "clips", "--count", "3", *SIZE)
    assert len(find_videos("clips")) == 3
    assert Path("clips/0000.txt").read_text().startswith("practice world: a ")
    run("prepare", "clips", "clips.safetensors", *SIZE)
    data, facts = load_checkpoint("clips.safetensors")
    assert data["latents"].shape == (3, 2, 16, 4, 4)  # 5 frames are 2 latent frames
    assert data["buttons"].shape == (3, 2, 4)
    assert not torch.equal(data["words"][0], data["no_words"][0])
    assert facts["settings"]["clips"] == 3
    run("train", "clips.safetensors", "out", "--steps", "2", "--rank", "2", *world)
    run("train", "clips.safetensors", "out", "--steps", "4", "--rank", "2", "--resume", *world)
    assert json.loads(Path("out/report.json").read_text())["steps"] == 4
    tables, _ = load_checkpoint("out/tables.safetensors")
    assert all("up" in name or "down" in name or "table" in name for name in tables)
    run("sample", "out", "practice world: a red ball, fast", "--pressed", "4 1", *SIZE)
    for name in ("before", "after"):
        assert read_video(f"out/{name}.mp4", 32, 16).shape == (5, 32, 32, 3)


def test_clips_that_do_not_fit_are_left_out(run, capsys):
    run("practice", "clips", "--count", "1", *SIZE)
    with pytest.raises(SystemExit, match="no usable clip"):
        run("prepare", "clips", "a.safetensors", "--height", "32", "--width", "32", "--frames", "9")
    assert "too short" in capsys.readouterr().out
    Path("clips/0000.txt").unlink()
    with pytest.raises(SystemExit, match="caption"):
        run("prepare", "clips", "a.safetensors", *SIZE)


def test_other_settings_cannot_go_on_with_old_tables(run):
    run("practice", "clips", "--count", "1", *SIZE)
    run("prepare", "clips", "a.safetensors", *SIZE)
    run("train", "a.safetensors", "out", "--steps", "1", "--rank", "2")
    with pytest.raises(SystemExit, match="other settings"):
        run("train", "a.safetensors", "out", "--steps", "2", "--rank", "4", "--resume")


@pytest.mark.parametrize("wrong", [["--frames", "8"], ["--height", "40"]])
def test_impossible_sizes_are_refused_early(run, wrong):
    with pytest.raises(SystemExit):
        run("prepare", "clips", "a.safetensors", *wrong)
