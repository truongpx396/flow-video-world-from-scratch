"""From a budget to a plan: how large a model, how much data, how long, and how much money.

Chapter 17 explains each step. All assumptions are named, because a plan stands on them.
"""

import difflib
import math
from dataclasses import dataclass

from flowworld.core.config import ConfigError


@dataclass(frozen=True)
class Gpu:
    """A graphics card: its best speed with 16-bit numbers, and its memory."""

    name: str
    tflops: float  # million million calculations per second, dense (without tricks for zeros)
    memory_gb: float
    source: str


ADA = "https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf"
A100 = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/"
    "nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf"
)
H100 = "https://www.nvidia.com/en-us/data-center/h100/"  # it lists 1,979 with sparsity, so half
GPUS = {
    "t4": Gpu("NVIDIA T4", 65, 16, ADA),
    "l4": Gpu("NVIDIA L4", 121, 24, ADA),
    "rtx4090": Gpu("NVIDIA GeForce RTX 4090", 165.2, 24, ADA),
    "a100": Gpu("NVIDIA A100 80GB", 312, 80, A100),
    "h100": Gpu("NVIDIA H100 SXM", 989.5, 80, H100),
}
# Width and depth of models that keep their proportions while they grow.
SIZES = [(128, 4), (192, 6), (256, 8), (384, 8), (512, 10), (640, 12), (768, 16), (1024, 20)]
SIZES += [(1152, 28), (1536, 32), (2048, 40)]
SHARE = 0.3  # how much of the best speed a real training reaches. We assume 15 to 45 percent
LOW, HIGH = 0.15, 0.45
TOKENS_PER_WEIGHT = 400  # video tokens in the training for each weight, as in the capstone plans
VIEWS = 100  # how often the training sees each clip, always with new noise
SAVED = 24  # numbers that one token leaves in memory, per width and block, for the way back


@dataclass(frozen=True)
class Clips:
    """What the model looks at: `frames` pictures with `patches` tokens each."""

    frames: int = 32
    patches: int = 64

    @property
    def tokens(self) -> int:
        return self.frames * self.patches


def count_weights(width: int, depth: int) -> int:
    """The weights in the blocks: 3 + 1 for attention, 8 for thinking, and 6 for the condition."""
    return 18 * width * width * depth


def work_per_clip(width: int, depth: int, clips: Clips, full: bool = False) -> int:
    """Calculations for one clip on the way forward. One multiplication with its sum counts as 2."""
    layers = 12 * clips.tokens * width * width * depth  # each token goes through these weights
    if full:  # every token looks at every token
        looks = depth * clips.tokens
    else:  # half of the blocks look at one frame, and the others at one place in all frames
        looks = (depth - depth // 2) * clips.patches + depth // 2 * clips.frames
    return 2 * (layers + 2 * clips.tokens * width * looks)


def training_work(width: int, depth: int, clips: Clips, count: float) -> float:
    """Calculations to train on `count` clips. The way back costs twice the way forward."""
    return 3 * work_per_clip(width, depth, clips) * count


def memory_gb(width: int, depth: int, clips: Clips, batch: int) -> float:
    """Weights, gradients, two averages of AdamW, and a smooth copy: 5 times 4 bytes per weight.

    To this, add what each token leaves for the way back, with 2 bytes per number.
    """
    fixed = 20 * count_weights(width, depth)
    return (fixed + 2 * SAVED * batch * clips.tokens * width * depth) / 1024**3


@dataclass
class Plan:
    """A training plan, and what it is built on."""

    gpu: Gpu
    width: int
    depth: int
    clips: Clips
    batch: int
    steps: int
    different_clips: int
    hours: float
    slow_hours: float  # if the card reaches only LOW of its best speed
    quick_hours: float  # if it reaches HIGH
    memory_gb: float
    disk_gb: float
    cost_usd: float

    @property
    def weights(self) -> int:
        return count_weights(self.width, self.depth)


def find_gpu(name: str) -> Gpu:
    """The card with this name, or a helpful message."""
    key = name.lower().replace(" ", "").replace("-", "").removeprefix("nvidia")
    if key in GPUS:
        return GPUS[key]
    match = difflib.get_close_matches(key, GPUS, n=1, cutoff=0.5)
    hint = f". Did you mean `{match[0]}`?" if match else ""
    known = f"Known: {', '.join(GPUS)}, and this"
    raise ConfigError(f"we do not know the card `{name}`{hint or '.'} {known}")


def hours_for(width, depth, clips: Clips, count: float, gpu: Gpu, share: float = SHARE) -> float:
    """How long the training on `count` clips takes."""
    return training_work(width, depth, clips, count) / (gpu.tflops * 1e12 * share) / 3600


def clips_for(width: int, depth: int, clips: Clips, tokens_per_weight: float) -> float:
    """How many clips a model of this size should see."""
    return tokens_per_weight * count_weights(width, depth) / clips.tokens


def make_plan(
    hours: float,
    gpu: Gpu,
    clips: Clips = Clips(),  # noqa: B008  (it cannot be changed)
    share: float = SHARE,
    tokens_per_weight: float = TOKENS_PER_WEIGHT,
    usd_per_hour: float = 0.0,
    weights: float | None = None,
) -> Plan:
    """The largest model that can finish its lessons in time. Or the size that you wish for."""
    if not hours > 0:
        raise ConfigError("the budget must be more than 0 hours")
    if min(clips.frames, clips.patches, share, tokens_per_weight) <= 0 or share > 1:
        raise ConfigError("frames, patches, and assumptions must be larger than 0, a share up to 1")

    def needs(size) -> float:
        return hours_for(*size, clips, clips_for(*size, clips, tokens_per_weight), gpu, share)

    fitting = [size for size in SIZES if needs(size) <= hours]
    if weights is not None:
        wish = min(SIZES, key=lambda size: abs(math.log(count_weights(*size) / weights)))
        if wish not in fitting:
            raise ConfigError(
                f"a model with {count_weights(*wish) / 1e6:.0f} million weights needs about "
                f"{needs(wish):,.0f} hours on this card, and you have {hours:g}"
            )
        fitting = [wish]
    if not fitting:
        raise ConfigError(
            f"this budget is too small. Our smallest model needs about {needs(SIZES[0]):.1g} hours "
            "on this card. Use the laptop settings of a chapter instead"
        )
    width, depth = fitting[-1]
    batch = 64
    while batch and memory_gb(width, depth, clips, batch) > 0.8 * gpu.memory_gb:
        batch //= 2
    if not batch:
        raise ConfigError(
            f"the model fits into your time, but not into {gpu.memory_gb:g} GB of memory. Use "
            "shorter clips, or gradient checkpointing (chapter 08)"
        )
    count = clips_for(width, depth, clips, tokens_per_weight)
    different = max(1, round(count / VIEWS))
    needed = [hours_for(width, depth, clips, count, gpu, one) for one in (share, LOW, HIGH)]
    return Plan(
        gpu, width, depth, clips, batch, math.ceil(count / batch), different, *needed,
        memory_gb=memory_gb(width, depth, clips, batch),
        disk_gb=different * clips.tokens * 16 * 2 / 1024**3,  # 16 latents per token, 2 bytes each
        cost_usd=needed[0] * usd_per_hour,
    )  # fmt: skip


def published_sizes(work: float) -> dict[str, float]:
    """The best number of weights for this much work, from two papers with other models.

    Images: arXiv 2410.08184, equation 5. Videos: arXiv 2411.17470, equation 14. Both were fitted
    between about 1e17 and 6e18 calculations.
    """
    return {"images": 0.0009 * work**0.5681, "videos": 1.5787 * work**0.4146}
