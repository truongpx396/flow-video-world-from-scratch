# Generated from chapters/ch08_faster/main.py. Edit that file instead.
"""Library code explained in chapter 08."""

import copy

import torch


def equal_directions(matrix, rounds=5):
    """Make all directions of a matrix about equally strong."""
    x = matrix.T if matrix.shape[0] > matrix.shape[1] else matrix
    x = x / (x.norm() + 1e-7)  # now no direction is stronger than 1
    for _ in range(rounds):
        square = x @ x.T
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    return x.T if matrix.shape[0] > matrix.shape[1] else x


class MuonAdamW(torch.optim.Optimizer):
    """Muon for the matrices inside the blocks, and AdamW for everything else."""

    def __init__(self, model, lr=1e-3, decay=0.01):
        inside, others = [], []
        for name, weights in model.named_parameters():
            if weights.requires_grad:
                matrix = weights.dim() == 2 and "blocks." in name
                (inside if matrix else others).append(weights)
        groups = [{"params": inside, "muon": True}, {"params": others, "muon": False}]
        super().__init__([g for g in groups if g["params"]], {"lr": lr, "decay": decay})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for weights in group["params"]:
                if weights.grad is None:
                    continue
                state = self.state[weights]
                rule = muon_step if group["muon"] else adamw_step
                change = rule(weights.grad, state)
                weights.mul_(1 - group["lr"] * group["decay"]).sub_(group["lr"] * change)


def muon_step(gradient, state):
    """Average the gradients, make all directions equal, and use a size that fits AdamW."""
    average = state.setdefault("average", torch.zeros_like(gradient))
    average.lerp_(gradient, 0.05)
    step = equal_directions(gradient.lerp(average, 0.95))
    return step * 0.2 * max(gradient.shape) ** 0.5


def adamw_step(gradient, state):
    """Average the gradients, and divide by their usual size."""
    average = state.setdefault("average", torch.zeros_like(gradient))
    square = state.setdefault("square", torch.zeros_like(gradient))
    state["count"] = count = int(state.get("count", 0)) + 1
    average.lerp_(gradient, 0.1)
    square.lerp_(gradient**2, 0.001)
    return (average / (1 - 0.9**count)) / ((square / (1 - 0.999**count)).sqrt() + 1e-8)


class WeightAverage:
    """A copy of the model that follows it slowly. Use the copy to make clips."""

    def __init__(self, model, keep=0.999):
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.keep, self.count = keep, 0

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        keep = min(self.keep, self.count / (self.count + 10))
        for ours, new in zip(self.model.parameters(), model.parameters(), strict=True):
            ours.lerp_(new, 1 - keep)
