"""Draw the objects of the Practice World with smooth edges."""

import numpy as np

SHAPES = ("ball", "square", "triangle")
SQUARE_HALF = 0.886  # a square with this half-side has the same area as a ball of radius 1
TRIANGLE_TIP = 1.35  # distance from the center of the triangle to each corner


def extents(shape: str, radius: float) -> tuple[float, float, float, float]:
    """How far the shape reaches from its center: left, right, up, down."""
    if shape == "ball":
        return (radius,) * 4
    if shape == "square":
        return (SQUARE_HALF * radius,) * 4
    tip = TRIANGLE_TIP * radius
    side = tip * np.sqrt(3) / 2
    return side, side, tip, tip / 2


def coverage(shape: str, centers: np.ndarray, radius, size: int) -> np.ndarray:
    """How much of each pixel the shape covers, from 0 to 1.

    `centers` has shape [..., 2] as (x, y) in pixels. `radius` is a number, or one per center.
    The result has shape [..., size, size].
    """
    centers = np.asarray(centers, dtype=np.float64)
    r = np.broadcast_to(np.asarray(radius, np.float64), centers.shape[:-1])[..., None, None]
    grid = np.arange(size, dtype=np.float64)
    dx = grid[None, :] - centers[..., 0, None, None]
    dy = grid[:, None] - centers[..., 1, None, None]
    if shape == "ball":
        return np.clip(r + 0.5 - np.sqrt(dx**2 + dy**2), 0, 1)
    if shape == "square":
        half = SQUARE_HALF * r
        return _between(dx, -half, half) * _between(dy, -half, half)
    if shape == "triangle":
        return _triangle(dx, dy, TRIANGLE_TIP * r)
    raise ValueError(f"unknown shape `{shape}`. Choose from {', '.join(SHAPES)}")


def _between(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Exact overlap of the pixel from x - 0.5 to x + 0.5 with the range from low to high."""
    return np.clip(np.minimum(x + 0.5, high) - np.maximum(x - 0.5, low), 0, 1)


def _triangle(dx: np.ndarray, dy: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """An upright triangle. Each pixel is measured along 8 lines, because corners are sharp."""
    total = np.zeros(np.broadcast_shapes(dx.shape, dy.shape, tip.shape))
    points = (np.arange(8) - 3.5) / 8
    for oy in points:
        y = dy + oy
        # Half the width of the triangle at this height: 0 at the tip, widest at the bottom.
        half = np.where((y >= -tip) & (y <= tip / 2), (y + tip) / np.sqrt(3), 0)
        total += _between(dx, -half, half)
    return total / 8
