# Generated from chapters/ch03_points_to_pictures/main.py. Edit that file instead.
"""Library code explained in chapter 03."""

import torch

from flowworld.flow.paths import flow_loss


def forget_some(label, nothing, share=0.1):
    """Replace a random share of the labels with the number that means "no label"."""
    hide = torch.rand(len(label), device=label.device) < share
    return torch.where(hide, nothing, label)


def label_loss(model, data, label, times="uniform"):
    """The flow matching loss for a model that also gets a label."""
    label = forget_some(label, model.labels)
    return flow_loss(lambda x_t, t: model(x_t, t, label), data, times)


def guided(model, label, guidance=1.0):
    """Return a model with only `x_t` and `t` as inputs that follows the label more strongly."""

    def velocity(x_t, t):
        with_label = model(x_t, t, label)
        if guidance == 1:
            return with_label  # nothing to add, so save half of the work
        without = model(x_t, t)
        return without + guidance * (with_label - without)

    return velocity
