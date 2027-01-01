"""Generated from chapters/ch00_first_clip/main.py. Edit that file instead.

Run: python chapters/ch00_first_clip/summary.py --config chapters/ch00_first_clip/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np

from flowworld.cli.clip import draw_clips, first_model
from flowworld.world.batches import LABELS, grid, save_gif, to_frames
from flowworld.world.scores import score_asked


from flowworld.core.estimate import Estimate, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Draw twelve clips with the finished model, save them, and score them."""
    config, device, _ = parse_command(argv)
    run = Run(config, "ch00", device=device, data="practice-world-1")
    flow, seed = config.flow, config.run.seed
    model = first_model(device)

    one_step = seconds_per_step(lambda: draw_clips(model, LABELS, steps=1), warmup=1, repeats=3)
    questions = 2 * flow.steps - 1  # each step looks twice, except for the last one
    print(f"Device: {device.type} | seed: {seed} | folder: {run.folder}")
    print(Estimate(one_step * questions / 60, memory_gb=run.meter.peak_gb))

    with run.meter:
        clips = draw_clips(model, LABELS, flow.steps, flow.guidance, seed)
    save_gif(run.samples / "movie.gif", grid(clips, columns=4), config.world.fps)
    scores = score_asked(clips, range(len(LABELS)))
    run.finish(scores)
    print({name: round(value, 2) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
