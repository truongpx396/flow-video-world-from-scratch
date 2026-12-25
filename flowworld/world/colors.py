"""The object colors. Color-blind learners can tell every pair apart (tests/world/test_colors.py).

Color is still never the only clue: shapes differ too, and captions name both.
"""

BACKGROUND = (0, 0, 0)
WALL = (120, 20, 120)  # the wall that hides objects. No object has this color
COLORS = {
    "red": (230, 60, 50),
    "blue": (60, 110, 255),
    "yellow": (250, 200, 30),
    "white": (240, 240, 240),
}
