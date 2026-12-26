# Generated from chapters/ch19_finetune/main.py. Edit that file instead.
"""Library code explained in chapter 19."""

import copy

import torch
import torch.nn.functional as F

from flowworld.flow.paths import mix


def preference_loss(better, worse, better_before, worse_before, strength):
    """Four errors [B]: on the better and the worse clips, from the model and from the copy."""
    change = (better - better_before) - (worse - worse_before)
    return -F.logsigmoid(-0.5 * strength * change).mean()


def pair_up(marks, alike=None):
    """Make pairs of clips. Returns the numbers of the better and of the worse ones.

    `alike` is one value per clip, and clips with similar values meet. Without it, chance decides.
    """
    order = torch.randperm(len(marks)) if alike is None else alike.argsort().cpu()
    first, second = order[: len(order) // 2 * 2].view(-1, 2).T
    marks = marks.cpu()
    better = torch.where(marks[first] >= marks[second], first, second)
    worse = first + second - better
    clear = marks[better] > marks[worse]  # a pair without a winner teaches nothing
    return better[clear], worse[clear]


def follow_the_judge(model, clips, pairs, steps, batch, lr, strength, more=()):
    """One round of tuning. `more` are facts per clip, such as labels. Returns the last loss."""
    copy_before = copy.deepcopy(model).requires_grad_(False)
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr)
    loss = None
    for _ in range(steps if len(pairs[0]) else 0):
        some = torch.randint(len(pairs[0]), (batch,))
        t = torch.rand(batch, device=clips.device)
        noise, errors = torch.randn(batch, *clips.shape[1:], device=clips.device), []
        for one in (model, copy_before):
            for side in pairs:  # the better clips first
                x_t, way = mix(clips[side[some]], noise, t)
                answer = one(x_t, t, *(fact[side[some]] for fact in more))
                errors.append((answer - way).square().flatten(1).mean(dim=1))
        loss = preference_loss(*errors, strength)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimizer.step()
    return None if loss is None else loss.item()
