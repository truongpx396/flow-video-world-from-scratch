# Generated from chapters/ch08_faster/main.py. Edit that file instead.
"""Library code explained in chapter 08."""

import time
from contextlib import contextmanager
from functools import partial

import torch

from flowworld.core.device import pick_precision


def wait_for(device):
    """Wait until the graphics chip has finished everything that we asked for."""
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()


class Stopwatch:
    """Adds up the seconds of each named part of the work."""

    def __init__(self, device):
        self.device, self.seconds = device, {}

    @contextmanager
    def part(self, name):
        wait_for(self.device)
        start = time.perf_counter()
        yield
        wait_for(self.device)
        self.seconds[name] = self.seconds.get(name, 0) + time.perf_counter() - start


def lower_precision(device, name="auto"):
    """Calculate with fewer bits inside a `with` block. The weights keep all their bits."""
    kind = pick_precision(name, device)
    return torch.autocast(device.type, dtype=kind, enabled=kind != torch.float32)


def compiled(model, *example):
    """A faster version of the model, or the same model and the reason why it did not work."""
    try:
        fast = torch.compile(model)
        fast(*example).mean().backward()
        model.zero_grad()
        return fast, ""
    except Exception as error:  # each device has its own reasons
        return model, f"{type(error).__name__}: {str(error).splitlines()[0][:80]}"


class Again(torch.autograd.Function):
    """Runs a block forward without keeping its results. Repeats it on the way backward."""

    @staticmethod
    def forward(ctx, block, x, condition, *rest):
        ctx.block, ctx.rest, ctx.kind = block, rest, x.device.type
        ctx.lower = torch.is_autocast_enabled(ctx.kind)
        ctx.format = torch.get_autocast_dtype(ctx.kind)
        ctx.save_for_backward(x, condition)
        return block(x, condition, *rest)

    @staticmethod
    def backward(ctx, gradient):
        x, condition = (value.detach().requires_grad_() for value in ctx.saved_tensors)
        with torch.enable_grad(), torch.autocast(ctx.kind, ctx.format, enabled=ctx.lower):
            answer = ctx.block(x, condition, *ctx.rest)
        torch.autograd.backward(answer, gradient)  # also adds to the gradients of the weights
        return None, x.grad, condition.grad, *[None] * len(ctx.rest)


def save_memory(model):
    """Switch it on for all blocks of a model."""
    for block in model.blocks:
        block.forward = partial(Again.apply, block.forward)
    return model


def kept_megabytes(model, make_loss):
    """How much a forward pass keeps for the way backward, without the weights."""
    seen, total = {p.untyped_storage().data_ptr() for p in model.parameters()}, 0

    def keep(value):
        nonlocal total
        place = value.untyped_storage()
        if place.data_ptr() not in seen:
            seen.add(place.data_ptr())
            total += place.nbytes()
        return value

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda value: value):
        loss = make_loss()
    del loss
    return total / 1e6
