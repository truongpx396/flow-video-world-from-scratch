"""The diagram colors stay distinct for color-blind readers, and match the code (FR-065)."""

import importlib.util
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from flowworld.world.colors import COLORS

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "docs" / "conventions.md").read_text("utf-8")
spec = importlib.util.spec_from_file_location("c", ROOT / "tests" / "world" / "test_colors.py")
eyes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eyes)


def rgb(code):
    return tuple(int(code[i : i + 2], 16) for i in (1, 3, 5))


@pytest.mark.parametrize("seen_as", eyes.SEEN_AS)
def test_every_pair_of_diagram_colors_looks_different(seen_as):
    table = dict(re.findall(r"^\| ([^|]+) \| `(#\w{6})` \|", PAGE, re.M))
    assert len(table) == 7
    for (a, x), (b, y) in itertools.combinations(table.items(), 2):
        matrix = eyes.SEEN_AS[seen_as]
        distance = np.linalg.norm(eyes.lab(rgb(x), matrix) - eyes.lab(rgb(y), matrix))
        assert distance > 15, f"{a} and {b} are {distance:.0f} apart"


def test_object_colors_match_the_code():
    for name, color in COLORS.items():
        code = "".join(f"{part:02X}" for part in color)
        assert f"{name} `#{code}`" in PAGE
