"""The project installs, its command starts, and tests are repeatable."""

import importlib
import random

import numpy as np
import pytest
import torch

from flowworld.cli.main import main


@pytest.mark.parametrize("name", ["core", "world", "cli", "flow", "models", "train"])
def test_every_part_of_the_library_imports(name):
    assert importlib.import_module(f"flowworld.{name}").__doc__


def test_command_prints_its_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("flowworld ")


@pytest.mark.parametrize("attempt", [1, 2])
def test_seeds_are_fixed(attempt):
    # Both attempts must see the first numbers after seed 0.
    assert random.random() == random.Random(0).random()
    assert np.random.rand() == np.random.RandomState(0).rand()
    assert torch.equal(torch.rand(3), torch.rand(3, generator=torch.Generator().manual_seed(0)))
