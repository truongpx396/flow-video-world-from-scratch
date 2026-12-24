# Generated from chapters/ch02_flow_points/main.py. Edit that file instead.
"""Library code explained in chapter 02."""

import torch


def mix(data, noise, t):
    """Return the point at flow time `t` on each path, and the velocity of each path."""
    t = t.view(-1, *[1] * (data.dim() - 1))  # one time per example, such as [B, 1] for dots
    x_t = (1 - t) * noise + t * data
    velocity = data - noise
    return x_t, velocity


def pick_times(count, how="uniform", device="cpu"):
    """Random flow times between 0 and 1, one per example."""
    if how == "uniform":
        return torch.rand(count, device=device)
    if how == "logit-normal":  # more values near the middle
        return torch.sigmoid(torch.randn(count, device=device))
    raise ValueError(f"times must be `uniform` or `logit-normal`, not `{how}`")


def flow_loss(model, data, times="uniform"):
    """How far the model's arrows are from the true ones: the average squared mistake."""
    noise = torch.randn_like(data)
    t = pick_times(len(data), times, data.device)
    x_t, velocity = mix(data, noise, t)
    return ((model(x_t, t) - velocity) ** 2).mean()


@torch.no_grad()
def sample(model, noise, steps=20):
    """Follow the model's arrows from noise (t = 0) to data (t = 1). Returns every moment."""
    moments = [noise]
    for i in range(steps):
        t = torch.full((len(noise),), i / steps, device=noise.device)
        moments.append(moments[-1] + model(moments[-1], t) / steps)
    return moments
