"""Save and load models. The files use safetensors, which cannot run code when loaded."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def save_checkpoint(path: str | Path, weights: dict, settings: dict, data: str) -> None:
    """Save weights together with the settings and the data that made them."""
    facts = {"settings": json.dumps(settings, sort_keys=True), "data": data}
    _save(Path(path), weights, facts)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[dict, dict]:
    """Return (weights, {"settings": ..., "data": ...})."""
    weights, facts = _load(path, device)
    if "settings" not in facts or "data" not in facts:
        raise ValueError(f"{path} does not say which settings and data made it")
    return weights, {"settings": json.loads(facts["settings"]), "data": facts["data"]}


def save_training(
    folder: str | Path, model, optimizer, progress: dict, settings: dict, data: str
) -> None:
    """Save everything needed to continue exactly: weights, optimizer, and random state."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_checkpoint(folder / "model.safetensors", model.state_dict(), settings, data)
    state = optimizer.state_dict()
    tensors = {"random.cpu": torch.get_rng_state()}
    device = next(model.parameters()).device
    if device.type != "cpu":
        tensors["random.device"] = getattr(torch, device.type).get_rng_state()
    for index, entries in state["state"].items():
        for name, value in entries.items():
            tensors[f"optimizer.{index}.{name}"] = torch.as_tensor(value)
    facts = {"groups": json.dumps(state["param_groups"]), "progress": json.dumps(progress)}
    _save(folder / "training.safetensors", tensors, facts)


def load_training(folder: str | Path, model, optimizer) -> dict:
    """Restore what `save_training` saved, and return the progress."""
    folder = Path(folder)
    model.load_state_dict(load_checkpoint(folder / "model.safetensors")[0])
    tensors, facts = _load(folder / "training.safetensors", "cpu")
    state: dict = {}
    for name, value in tensors.items():
        if name.startswith("optimizer."):
            _, index, key = name.split(".", 2)
            state.setdefault(int(index), {})[key] = value
    optimizer.load_state_dict({"state": state, "param_groups": json.loads(facts["groups"])})
    torch.set_rng_state(tensors["random.cpu"])
    if "random.device" in tensors:
        device = next(model.parameters()).device
        getattr(torch, device.type).set_rng_state(tensors["random.device"])
    return json.loads(facts["progress"])


def _save(path: Path, tensors: dict, facts: dict[str, str]) -> None:
    """Write to a temporary file first, so a crash never leaves half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    copies = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
    save_file(copies, temporary, metadata=facts)
    os.replace(temporary, path)


def _load(path: str | Path, device: str) -> tuple[dict, dict]:
    with safe_open(path, framework="pt", device=device) as file:
        return {name: file.get_tensor(name) for name in file.keys()}, file.metadata() or {}
