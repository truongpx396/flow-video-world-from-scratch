"""Every pair of colors stays distinct, also for color-blind learners (FR-065)."""

import itertools

import numpy as np
import pytest

from flowworld.world.colors import BACKGROUND, COLORS, WALL

# How colors look with the three common kinds of color blindness, at full strength.
# Matrices for linear light from Machado, Oliveira, and Fernandes (2009).
SEEN_AS = {
    "normal": np.eye(3),
    "red-blind": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "green-blind": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "blue-blind": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}
CLEARLY_DIFFERENT = 25  # CIELAB distance. About 2 is the smallest difference people can see.


def lab(rgb, matrix):
    """Color in CIELAB, where distance is close to how different two colors look."""
    c = np.asarray(rgb) / 255
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    linear = np.clip(np.asarray(matrix) @ linear, 0, 1)
    to_xyz = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    )
    xyz = to_xyz @ linear / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


@pytest.mark.parametrize("eyes", SEEN_AS)
def test_every_pair_looks_different(eyes):
    everything = {**COLORS, "background": BACKGROUND, "wall": WALL}
    for (a, first), (b, second) in itertools.combinations(everything.items(), 2):
        distance = np.linalg.norm(lab(first, SEEN_AS[eyes]) - lab(second, SEEN_AS[eyes]))
        assert distance > CLEARLY_DIFFERENT, f"{a} and {b} are {distance:.0f} apart"
