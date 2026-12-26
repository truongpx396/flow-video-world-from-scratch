"""The settings of a tier: the usual sections, and one more that plans the stages."""

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from flowworld.core.config import (
    Config,
    ConfigError,
    apply_change,
    build_config,
    check_value,
    closest,
    read_toml,
)

FOLDER = Path(__file__).with_name("tiers")
TIERS = ("smoke", "laptop", "baseline", "pro")
STAGES = ("data", "compress", "base", "world", "sound", "fast", "score")
TRAINED = ("base", "world", "sound", "fast")  # these stages train the one large model
COMING = """The pro tier is coming.
It will learn a world from recorded game videos, on one data-center GPU.
It opens when somebody has finished and measured a complete run (at most 50 hours or US$300).
Until then, choose --tier smoke, --tier laptop, or --tier baseline."""


@dataclass
class Plan:
    """How much work each stage does. The hours are limits: a stage may end earlier."""

    clips: int  # clips in the training data
    sound_codec_steps: int
    base_steps: int
    world_steps: int
    sound_steps: int
    fast_steps: int
    base_hours: float
    world_hours: float
    sound_hours: float
    fast_hours: float
    picture_codec_steps: int = 0  # only with `model.space = "latent"`
    fast_batch: int = 2  # clips per step of the last stage, which runs three models
    draw_steps: int = 2  # steps per frame of the finished world
    exam_clips: int = 64  # test videos, four times longer than the clips
    play_seconds: float = 60.0  # how long we measure the speed


@dataclass
class Tier:
    """One size of the capstone."""

    name: str
    config: Config
    plan: Plan

    def as_text(self) -> str:
        """All settings. Two runs with the same text do the same work."""
        everything = {"tier": self.name, "plan": asdict(self.plan), **asdict(self.config)}
        return json.dumps(everything, indent=2, sort_keys=True) + "\n"

    def sha(self) -> str:
        """A fingerprint of all settings, for the report card."""
        return hashlib.sha256(self.as_text().encode()).hexdigest()


def load_tier(name: str, changes: list[str] | tuple[str, ...] = ()) -> Tier:
    """Read `tiers/<name>.toml`, and apply changes such as `plan.clips=100`."""
    values = read_toml(FOLDER / f"{name}.toml")
    for change in changes:
        apply_change(values, change)
    raw, allowed = values.pop("plan", {}), {f.name: f for f in fields(Plan)}
    for key, value in raw.items():
        if key not in allowed:
            known = [f"plan.{one}" for one in allowed]
            raise ConfigError(f"unknown setting `plan.{key}`{closest(f'plan.{key}', known)}")
        raw[key] = check_value(f"plan.{key}", value, allowed[key])
    tier = Tier(name, build_config(values), Plan(**raw))
    latent = tier.config.model.space == "latent"
    if latent != bool(tier.plan.picture_codec_steps):
        raise ConfigError("`plan.picture_codec_steps` belongs only to `model.space = latent`")
    limits = sum(getattr(tier.plan, f"{stage}_hours") for stage in TRAINED)
    if limits > tier.config.run.max_hours:
        raise ConfigError(f"the stages may take {limits:g} hours, more than `run.max_hours`")
    return tier
