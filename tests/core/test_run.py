"""Run folders, regular samples, time limits, resuming, and exit codes (contracts/cli.md)."""

import json

import pytest
import torch

from flowworld.core.config import ConfigError, load_config
from flowworld.core.run import CheckFailed, Run, guarded, parse_command


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "smoke.toml"
    path.write_text("[run]\nseed = 5\n[train]\nsteps = 6\n[log]\nsave_every_minutes = 0\n")
    return load_config(path)


def train(run, stop_after=None):
    """A tiny training loop. It can stop halfway, as if the computer was switched off."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    for step in run.steps(model, optimizer):
        loss = (model(torch.randn(4, 2)) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        run.log(step, loss=loss.item())
        if step == stop_after:
            return None
    return [p.detach().clone() for p in model.parameters()]


def losses(run):
    lines = (run.folder / "log.jsonl").read_text().splitlines()
    return {row["step"]: row["loss"] for row in map(json.loads, lines)}


def test_folder_has_every_file_in_the_contract(config, tmp_path):
    run = Run(config, "demo", root=tmp_path, device="cpu")
    train(run)
    run.finish({"motion": 0.5})
    names = {p.name for p in run.folder.iterdir()}
    assert names == {"settings.json", "log.jsonl", "samples", "checkpoints", "result.json"}
    saved = json.loads((run.folder / "settings.json").read_text())
    assert saved["train"]["steps"] == 6
    result = json.loads((run.folder / "result.json").read_text())
    assert result["metrics"] == {"motion": 0.5} and result["seed"] == 5
    assert result["minutes"] >= 0 and result["peak_memory_gb"] > 0


def test_a_stopped_run_resumes_with_identical_results(config, tmp_path):
    whole = Run(config, "whole", root=tmp_path, device="cpu")
    expected = train(whole)
    first = Run(config, "halves", root=tmp_path, device="cpu")
    assert train(first, stop_after=2) is None
    second = Run(config, "halves", root=tmp_path, device="cpu", resume=True)
    assert second.folder == first.folder
    actual = train(second)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert losses(second) == losses(whole)


def test_resuming_with_other_settings_or_without_a_run_stops(config, tmp_path):
    with pytest.raises(ConfigError, match="nothing to resume"):
        Run(config, "none", root=tmp_path, device="cpu", resume=True)
    train(Run(config, "demo", root=tmp_path, device="cpu"))
    config.train.lr = 0.5
    with pytest.raises(ConfigError, match="train.lr"):
        Run(config, "demo", root=tmp_path, device="cpu", resume=True)


def test_an_earlier_run_is_never_overwritten(config, tmp_path):
    first = Run(config, "demo", root=tmp_path, device="cpu")
    second = Run(config, "demo", root=tmp_path, device="cpu")
    assert (first.folder.name, second.folder.name) == ("demo", "demo-2")


def test_time_limit_stops_cleanly_and_saves(config, tmp_path):
    config.run.max_hours = 0.0
    run = Run(config, "short", root=tmp_path, device="cpu")
    train(run)
    assert run.hit_time_limit and list(losses(run)) == [0]
    assert list((run.folder / "checkpoints").iterdir())


def test_samples_are_due_at_the_start_and_then_at_intervals(config, tmp_path):
    config.log.sample_every_minutes = 5
    now = [0.0]
    run = Run(config, "demo", root=tmp_path, device="cpu", clock=lambda: now[0])
    assert run.sample_due() and not run.sample_due()
    now[0] = 301.0
    assert run.sample_due()


@pytest.mark.parametrize(
    "error, code",
    [
        (None, 0),
        (RuntimeError("bug"), 1),
        (ConfigError("typo"), 2),
        (CheckFailed("motion too low"), 3),
        (torch.OutOfMemoryError("full"), 4),
        (RuntimeError("MPS backend out of memory"), 4),
    ],
)
def test_exit_codes_match_the_contract(error, code, capsys):
    def main():
        if error:
            raise error

    assert guarded(main) == code
    if code == 4:
        text = capsys.readouterr().err
        assert text.index("train.batch") < text.index("model.width")


def test_command_line_is_shared_by_every_run(tmp_path):
    path = tmp_path / "a.toml"
    path.write_text("[run]\nseed = 0\n")
    argv = ["--config", str(path), "--device", "cpu", "--resume", "train.steps=9"]
    config, device, resume = parse_command(argv)
    assert (config.train.steps, device.type, resume) == (9, "cpu", True)


def test_two_models_in_one_run_resume_each_from_its_own_save(config, tmp_path):
    def both(run, stop_after=None):
        weights = []
        for part in ("one", "two"):
            torch.manual_seed(1)
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
            with run.meter:  # a block inside a block
                for step in run.steps(model, optimizer, part):
                    loss = (model(torch.randn(4, 2)) ** 2).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if (part, step) == stop_after:
                        return None
            weights += [p.detach().clone() for p in model.parameters()]
        return weights

    expected = both(Run(config, "whole", root=tmp_path, device="cpu"))
    assert both(Run(config, "halves", root=tmp_path, device="cpu"), ("two", 3)) is None
    actual = both(Run(config, "halves", root=tmp_path, device="cpu", resume=True))
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_a_stop_between_the_two_renames_of_a_save_loses_nothing(config, tmp_path):
    train(Run(config, "demo", root=tmp_path, device="cpu"), stop_after=3)
    saves = tmp_path / "demo" / "checkpoints"
    (saves / "last").rename(saves / "new")
    run = Run(config, "demo", root=tmp_path, device="cpu", resume=True)
    train(run)
    assert list(losses(run)) == list(range(6)) and not (saves / "new").exists()
