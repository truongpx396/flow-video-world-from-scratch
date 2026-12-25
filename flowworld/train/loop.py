# Generated from chapters/ch02_flow_points/main.py. Edit that file instead.
"""Library code explained in chapter 02."""

import torch

from flowworld.core.estimate import estimate_training, seconds_per_step


def announce(run, make_loss):
    """Say what the run will take, before it starts. A few steps are timed, but not used."""
    settings = run.config

    def one_step():
        loss = make_loss()
        loss.backward()
        loss.item()  # wait until a graphics chip has really finished

    seconds = seconds_per_step(one_step)
    run.meter.look()
    estimate = estimate_training(
        seconds, settings.train.steps, settings.run.max_hours, memory_gb=run.meter.peak_gb
    )
    print(f"Device: {run.device.type} | seed: {settings.run.seed} | folder: {run.folder}")
    print(estimate)


def train(run, model, make_loss, show=None):
    """Train for `train.steps` steps. `make_loss()` gets a batch and returns its loss."""
    settings = run.config.train
    announce(run, make_loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    for step in run.steps(model, optimizer):
        calm = min(1, 5 * (1 - step / settings.steps))  # slow down in the last fifth
        optimizer.param_groups[0]["lr"] = settings.lr * calm
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if show and run.sample_due():
            show(step, loss.item())
