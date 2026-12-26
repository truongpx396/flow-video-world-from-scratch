"""The stage runner: order, breaks, and files that no longer fit together."""

import json
from dataclasses import replace

import pytest
import torch

from flowworld.capstone.stages import Capstone, Job, digest
from flowworld.capstone.tiers import STAGES, TRAINED, load_tier
from flowworld.cli.main import main
from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.config import ConfigError


def fake_jobs(done: list[str], stop_at: str | None = None) -> dict[str, Job]:
    """Quick stages. Each one writes a text that depends on the result of the stage before."""

    def job(number, name):
        def do(work):
            done.append(name)
            if name == stop_at:
                raise KeyboardInterrupt
            before = work.folder / f"{STAGES[number - 1]}.txt"
            source = before.read_text() if number else "start"
            (work.folder / f"{name}.txt").write_text(f"{name}({source})")

        return Job(name, (f"{name}.txt",), do)

    return {name: job(number, name) for number, name in enumerate(STAGES)}


def run(folder, stop_at=None, resume=True, say=lambda text: None, tier=None):
    """Start the runner. Returns the stages that really worked."""
    done = []
    jobs = fake_jobs(done, stop_at)
    capstone = Capstone(tier or load_tier("smoke"), jobs, folder, "cpu", resume=resume)
    if stop_at:
        with pytest.raises(KeyboardInterrupt):
            capstone.run(say)
    else:
        capstone.run(say)
    return done, capstone


def test_stages_run_in_order_and_only_once(tmp_path):
    done, capstone = run(tmp_path, resume=False)
    assert tuple(done) == STAGES
    assert (capstone.folder / "score.txt").read_text().count("(") == len(STAGES)
    assert run(tmp_path)[0] == []


def test_a_stopped_run_goes_on_at_the_same_stage(tmp_path):
    done, capstone = run(tmp_path, stop_at="world", resume=False)
    assert done == ["data", "compress", "base", "world"]
    assert capstone.records["world"]["finished"] is False
    assert run(tmp_path)[0] == ["world", "sound", "fast", "score"]


def test_a_new_autoencoder_makes_everything_after_it_out_of_date(tmp_path):
    _, capstone = run(tmp_path, resume=False)
    records, new = json.loads(capstone.path.read_text()), capstone.folder / "compress.txt"
    new.write_text("clips from a new autoencoder")
    records["compress"]["files"]["compress.txt"] = digest(new)  # finished, with a new result
    capstone.path.write_text(json.dumps(records))
    said = []
    assert run(tmp_path, say=said.append)[0] == ["base", "world", "sound", "fast", "score"]
    assert sum("out of date" in text for text in said) == 5


def test_a_damaged_file_is_made_again_but_the_same_result_changes_nothing(tmp_path):
    _, capstone = run(tmp_path, resume=False)
    (capstone.folder / "compress.txt").write_text("half of a fi")
    assert run(tmp_path)[0] == ["compress"]


def test_a_stage_also_looks_at_files_from_much_earlier(tmp_path):
    """`base` and `world` never hear anything. With new sound, `sound` must still run again."""
    done = []
    jobs = fake_jobs(done)
    jobs["base"] = replace(jobs["base"], do=lambda work: (work.folder / "base.txt").write_text("b"))
    Capstone(load_tier("smoke"), jobs, tmp_path, "cpu").run(lambda text: None)
    done.clear()
    capstone = Capstone(load_tier("smoke"), jobs, tmp_path, "cpu", resume=True)
    (capstone.folder / "compress.txt").write_text("new sound")
    capstone.records["compress"]["files"]["compress.txt"] = digest(capstone.folder / "compress.txt")
    capstone.run(lambda text: None)
    assert "sound" in done and "compress" not in done


def test_a_missing_file_is_made_again(tmp_path):
    _, capstone = run(tmp_path, resume=False)
    (capstone.folder / "fast.txt").unlink()
    assert run(tmp_path)[0] == ["fast"]


def test_another_plan_cannot_resume(tmp_path):
    run(tmp_path, resume=False)
    with pytest.raises(ConfigError, match="plan"):
        run(tmp_path, tier=load_tier("smoke", ["plan.base_steps=21"]))


def test_the_hours_of_a_break_count(tmp_path):
    _, capstone = run(tmp_path, stop_at="base", resume=False)
    record = capstone.records["base"]
    capstone.write("base", record | {"hours": 2.0})
    _, capstone = run(tmp_path)
    assert capstone.records["base"]["hours"] >= 2.0


@pytest.mark.parametrize("name", ["smoke", "laptop", "baseline"])
def test_every_tier_builds_the_whole_world(name):
    tier = load_tier(name)
    assert set(tier.config.world.features) == {"collisions", "hiding", "actions", "sound"}
    assert sum(getattr(tier.plan, f"{one}_hours") for one in TRAINED) <= tier.config.run.max_hours


def test_a_wrong_plan_is_named():
    with pytest.raises(ConfigError, match="Did you mean `plan.clips`"):
        load_tier("smoke", ["plan.clip=3"])
    with pytest.raises(ConfigError, match="max_hours"):
        load_tier("smoke", ["plan.base_hours=9.0"])


def test_the_pro_tier_is_coming(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["capstone", "--tier", "pro"]) == 0
    assert "coming" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_predict_starts_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["capstone", "--tier", "smoke", "--device", "cpu", "--predict"]) == 0
    assert "Expected time" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()


SMALL = ["plan.clips=8", "plan.exam_clips=2", "plan.play_seconds=0.2", "plan.base_steps=2"]
SMALL += ["plan.world_steps=2", "plan.sound_steps=2", "plan.fast_steps=2"]
SMALL += ["plan.sound_codec_steps=4", "train.batch=2"]


@pytest.mark.parametrize("latent", [False, True])
def test_one_command_builds_a_world_and_goes_on_after_a_change(
    tmp_path, monkeypatch, capsys, latent
):
    monkeypatch.chdir(tmp_path)
    more = ["model.space=latent", "model.patch=2", "plan.picture_codec_steps=4"] if latent else []
    command = ["capstone", "--tier", "smoke", "--device", "cpu", *SMALL, *more]
    assert main(command) == 0
    folder = tmp_path / "runs" / "capstone-smoke"
    assert (folder / "report-card.json").is_file() and (folder / "report-card.md").is_file()
    assert (folder / "samples" / "world_0.mp4").is_file()
    capsys.readouterr()

    assert main([*command, "--resume"]) == 0
    assert capsys.readouterr().out.count("finished earlier") == len(STAGES)

    # Somebody trains a new autoencoder. All clips that the old one has compressed are now useless.
    path = folder / "compress" / "codecs.safetensors"
    weights, facts = load_checkpoint(path)
    weights = {name: x * 1.01 if x.is_floating_point() else x for name, x in weights.items()}
    save_checkpoint(path, weights, facts["settings"], facts["data"])
    old = (folder / "compress" / "tones.npy").read_bytes()
    assert main([*command, "--resume"]) == 0
    said = capsys.readouterr().out
    assert said.count("finished earlier") == 1  # only the clips themselves. All others look again
    assert "the autoencoders are here already" in said
    assert (folder / "compress" / "tones.npy").read_bytes() != old
    now = load_checkpoint(path)[0]
    assert all(torch.equal(now[name], x) for name, x in weights.items())
