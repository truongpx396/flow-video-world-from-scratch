"""Say what a run will take before it starts: time, memory, download, and cost."""

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Estimate:
    """`None` means that we do not know yet. It is never replaced by a guess."""

    minutes: float | None
    memory_gb: float | None = None
    download_mb: float = 0.0
    cost_usd: float = 0.0

    def __str__(self) -> str:
        unknown = "not yet measured"
        memory = unknown if self.memory_gb is None else f"{self.memory_gb:.1f} GB"
        download = f"{self.download_mb:.0f} MB" if self.download_mb else "none"
        cost = f"US${self.cost_usd:.2f}" if self.cost_usd else "none"
        minutes = unknown if self.minutes is None else in_words(self.minutes)
        return (
            f"Expected time: {minutes} | memory: {memory} | download: {download} | cost: {cost}"
        )


def in_words(minutes: float) -> str:
    """95 -> `1 h 35 min`."""
    if minutes < 1:
        return "under 1 min"
    hours, rest = divmod(round(minutes), 60)
    return f"{hours} h {rest} min" if hours else f"{rest} min"


def seconds_per_step(
    step: Callable[[], object],
    warmup: int = 3,
    repeats: int = 5,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Median time of one step. The first steps are slower, so they are not counted.

    On a GPU, `step` must wait for the result, for example with `loss.item()`.
    """
    for _ in range(warmup):
        step()
    ticks = [clock()]
    for _ in range(repeats):
        step()
        ticks.append(clock())
    times = sorted(b - a for a, b in zip(ticks, ticks[1:], strict=False))
    return times[len(times) // 2]


def estimate_training(
    seconds: float,
    steps: int,
    max_hours: float,
    memory_gb: float | None = None,
    download_mb: float = 0.0,
    usd_per_hour: float = 0.0,
) -> Estimate:
    """Estimate a training run from its measured time per step. `max_hours` is a hard limit."""
    hours = min(seconds * steps / 3600, max_hours)
    return Estimate(hours * 60, memory_gb, download_mb, hours * usd_per_hour)
