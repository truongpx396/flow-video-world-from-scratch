"""Settings files: readable, strict, and easy to change (contracts/config.md)."""

import pytest

from flowworld.core.config import ConfigError, load_config

SMALL = '[run]\nseed = 0\n\n[world]\nfeatures = ["actions"]\n\n[train]\nsteps = 100\n'


@pytest.fixture
def small(tmp_path):
    path = tmp_path / "small.toml"
    path.write_text(SMALL)
    return path


def test_reads_values_and_keeps_defaults_for_the_rest(small):
    config = load_config(small)
    assert (config.run.seed, config.train.steps, config.world.features) == (0, 100, ["actions"])
    assert config.world.size == 32


@pytest.mark.parametrize(
    "line, suggestion", [("stepz = 5", "train.steps"), ("batches = 5", "train.batch")]
)
def test_unknown_key_stops_and_suggests_the_closest(small, line, suggestion):
    small.write_text(SMALL + line + "\n")
    with pytest.raises(ConfigError, match=suggestion):
        load_config(small)


def test_unknown_section_stops(small):
    small.write_text(SMALL + "[trian]\nsteps = 1\n")
    with pytest.raises(ConfigError, match="train"):
        load_config(small)


def test_seed_is_required(tmp_path):
    path = tmp_path / "no_seed.toml"
    path.write_text("[train]\nsteps = 1\n")
    with pytest.raises(ConfigError, match="run.seed"):
        load_config(path)


def test_changes_from_the_command_line(small):
    config = load_config(small, ["train.steps=500", "train.lr=2e-3", 'world.features=["sound"]'])
    assert (config.train.steps, config.train.lr) == (500, 2e-3)
    assert config.world.features == ["sound"]
    assert load_config(small, ["train.optimizer=muon+adamw"]).train.optimizer == "muon+adamw"


@pytest.mark.parametrize("change", ["train.stepz=5", "steps=5", "train.steps", "train.steps=many"])
def test_bad_changes_stop(small, change):
    with pytest.raises(ConfigError):
        load_config(small, [change])


@pytest.mark.parametrize(
    "change", ['model.attention="ful"', 'world.features=["flying"]', "train.steps=1.5"]
)
def test_values_outside_the_allowed_ones_stop(small, change):
    with pytest.raises(ConfigError):
        load_config(small, [change])


def test_extends_works_one_level_only(small, tmp_path):
    child = tmp_path / "child.toml"
    child.write_text('extends = "small.toml"\n[train]\nbatch = 4\n')
    config = load_config(child)
    assert (config.train.steps, config.train.batch) == (100, 4)
    grandchild = tmp_path / "grandchild.toml"
    grandchild.write_text('extends = "child.toml"\n')
    with pytest.raises(ConfigError, match="one level"):
        load_config(grandchild)


def test_fingerprint_changes_only_with_the_settings(small):
    same, other = load_config(small), load_config(small, ["train.steps=101"])
    assert load_config(small).sha() == same.sha() != other.sha()
    assert len(same.sha()) == 64
