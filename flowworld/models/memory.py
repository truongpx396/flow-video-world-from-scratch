# Generated from chapters/ch13_long_worlds/main.py. Edit that file instead.
"""Library code explained in chapter 13."""

class KeyFrames:
    """A rule: look at the `recent` frames, and at every `every`-th one of the last `reach`."""

    def __init__(self, recent=8, every=4, reach=32):
        self.recent, self.every, self.reach = recent, every, reach

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        ago = now - then
        return (ago >= 0) & ((ago < self.recent) | ((then % self.every == 0) & (ago < self.reach)))
