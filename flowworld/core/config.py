"""Read settings files (TOML) into plain dataclasses. Unknown names are errors, not surprises."""

import difflib
import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


class ConfigError(Exception):
    """The settings are wrong. The message says what to change."""


def one_of(default, *allowed):
    """A setting that accepts only the listed values."""
    return field(default=default, metadata={"allowed": (default, *allowed)})


def list_of(*allowed):
    """A list setting whose entries must come from the listed values. Empty by default."""
    return field(default_factory=list, metadata={"allowed": allowed})


@dataclass
class RunSettings:
    seed: int
    max_hours: float = 3.0  # training stops cleanly at this limit and saves


@dataclass
class WorldSettings:
    features: list[str] = list_of("collisions", "hiding", "actions", "sound")
    size: int = 32  # pixels per side
    frames: int = 16
    fps: int = 10
    audio_rate: int = 16_000


@dataclass
class ModelSettings:
    width: int = 192
    depth: int = 6
    heads: int = 6
    patch: int = 4
    attention: str = one_of("split", "full")
    causal: bool = False
    space: str = one_of("pixels", "latent")
    conditions: list[str] = list_of("label", "text", "image", "action")
    sound: str = one_of("none", "two-stream", "one-stream")


@dataclass
class FlowSettings:
    time_sampling: str = one_of("logit-normal", "uniform")
    frame_noise: str = one_of("shared", "per-frame")
    steps: int = 20  # sampling steps
    guidance: float = 1.0


@dataclass
class TrainSettings:
    steps: int = 1000
    batch: int = 32
    optimizer: str = one_of("adamw", "muon+adamw")
    lr: float = 1e-3
    precision: str = one_of("auto", "float32", "bf16")
    start_from: str = ""  # optional checkpoint id


@dataclass
class LogSettings:
    sample_every_minutes: float = 5.0
    save_every_minutes: float = 5.0


@dataclass
class Config:
    run: RunSettings
    world: WorldSettings = field(default_factory=WorldSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    flow: FlowSettings = field(default_factory=FlowSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    log: LogSettings = field(default_factory=LogSettings)

    def sha(self) -> str:
        """A fingerprint of every setting. Equal settings give equal fingerprints."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


SECTIONS = {f.name: f.type for f in fields(Config)}


def load_config(path: str | Path, changes: list[str] | tuple[str, ...] = ()) -> Config:
    """Read a settings file, then apply changes such as `train.steps=500`."""
    path = Path(path)
    values = read_toml(path)
    if "extends" in values:
        parent = read_toml(path.parent / values.pop("extends"))
        if "extends" in parent:
            raise ConfigError(f"{path}: `extends` works one level only")
        for section, entries in values.items():
            if not isinstance(entries, dict):
                raise ConfigError(f"{path}: `{section}` must be inside a section")
            parent.setdefault(section, {}).update(entries)
        values = parent
    for change in changes:
        apply_change(values, change)
    return build_config(values)


def read_toml(path: Path) -> dict:
    """Read one TOML file, with a clear message when that is not possible."""
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"settings file not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from None


def apply_change(values: dict, change: str) -> None:
    """Apply one `section.key=value` change to the raw values."""
    name, equals, text = change.partition("=")
    section, dot, key = name.partition(".")
    if not equals or not dot:
        raise ConfigError(f"write changes as section.key=value, not `{change}`")
    try:
        value = tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        value = text  # plain words need no quotes on the command line
    values.setdefault(section, {})[key] = value


def build_config(values: dict) -> Config:
    """Turn raw values into a checked Config."""
    known = [f"{name}.{f.name}" for name, kind in SECTIONS.items() for f in fields(kind)]
    parts = {}
    for section, entries in values.items():
        if section not in SECTIONS or not isinstance(entries, dict):
            raise ConfigError(f"unknown section `{section}`{closest(section, list(SECTIONS))}")
        allowed = {f.name: f for f in fields(SECTIONS[section])}
        for key, value in entries.items():
            if key not in allowed:
                name = f"{section}.{key}"
                raise ConfigError(f"unknown setting `{name}`{closest(name, known)}")
            entries[key] = check_value(f"{section}.{key}", value, allowed[key])
        parts[section] = entries
    if "seed" not in parts.get("run", {}):
        raise ConfigError("`run.seed` is required, so that every run can be repeated")
    return Config(**{name: SECTIONS[name](**entries) for name, entries in parts.items()})


def check_value(name: str, value, setting):
    """Check the type and the allowed values of one setting."""
    if setting.type is float and type(value) is int:
        value = float(value)
    kind = list if setting.type == list[str] else setting.type
    if type(value) is not kind:
        raise ConfigError(f"`{name}` must be {kind.__name__}, not {value!r}")
    allowed = setting.metadata.get("allowed")
    for entry in value if kind is list else [value]:
        if allowed and entry not in allowed:
            raise ConfigError(f"`{name}` must be one of {', '.join(allowed)}, not {entry!r}")
    return value


def closest(name: str, known: list[str]) -> str:
    """A `did you mean` hint, or nothing when no name is close."""
    match = difflib.get_close_matches(name, known, n=1, cutoff=0.5)
    return f". Did you mean `{match[0]}`?" if match else ""
