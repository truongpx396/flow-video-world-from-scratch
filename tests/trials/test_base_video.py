"""Trial T1 can give a score. Trial T5 uses the same scores."""

import numpy as np
import torch

from flowworld.world.clip import make_clip
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES
from trials.t01_base_video.run import LABELS, grade


def test_real_clips_get_a_good_grade_and_wrong_labels_do_not():
    clips = [make_clip(seed) for seed in range(8)]
    things = [clip.objects[0] for clip in clips]
    label = torch.tensor(
        [SHAPES.index(a["shape"]) * len(COLORS) + list(COLORS).index(a["color"]) for a in things]
    )
    frames = np.stack([clip.frames for clip in clips])
    scores = grade(frames, label)
    assert min(scores["shape"], scores["steady"], scores["motion"]) > 0.95
    assert grade(frames, (label + 1) % LABELS)["shape"] < 0.05
