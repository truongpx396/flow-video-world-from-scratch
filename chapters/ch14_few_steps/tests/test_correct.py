"""The guess, the push, the jumps, and the fast world, checked against known answers."""

import pytest
import torch

from flowworld.flow.few_step import FastWorld, after, go_on, guess, quick_draw
from flowworld.flow.paths import flow_loss
from flowworld.flow.rollout import World, roll_out
from flowworld.flow.samplers import euler_step, generate
from flowworld.models.actions import ActionDiT
from flowworld.train.distill import distill_loss, push
from flowworld.train.shortcut import ShortcutDiT, jump_draw, number_of, shortcut_loss


def make_model(kind=ShortcutDiT, seed=0):
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(seed)
    model = kind(width=48, depth=4, heads=4, window=4, size=8)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model


def two_spots(left):
    """The perfect model for one number: `left` of all data are at -1, and the rest at +1."""

    def velocity(x_t, t):
        noise = [(x_t - t[:, None] * spot) / (1 - t[:, None]) for spot in (-1, 1)]
        heavy = torch.tensor([left, 1 - left]).log() - 0.5 * torch.cat(noise, 1) ** 2
        clean = heavy.softmax(1) @ torch.tensor([[-1.0], [1.0]])
        return (clean - x_t) / (1 - t[:, None])

    return velocity


def test_the_push_by_hand():
    x_t, t = torch.zeros(1, 1), torch.full((1,), 0.5)
    teacher, critic = (guess(two_spots(left), x_t, t).item() for left in (0.5, 0.8))
    assert teacher == pytest.approx(0) and critic == pytest.approx(-0.6)


def test_a_teacher_that_agrees_with_the_critic_corrects_nothing():
    fake = torch.randn(64, 1)
    assert not push(fake, two_spots(0.5), two_spots(0.5)).any()
    model, frames = make_model(), torch.randn(3, 3, 8, 8)
    view = after(model, torch.randn(1, 4, 3, 8, 8), torch.randint(5, (1, 4)))
    assert not push(frames, view, view).any()


def test_the_push_goes_to_the_forgotten_spot():
    torch.manual_seed(0)
    fake = torch.where(torch.rand(4000, 1) < 0.8, -1.0, 1.0)
    assert push(fake, two_spots(0.5), two_spots(0.8)).mean() > 0.05


def test_a_step_downhill_moves_the_result_by_the_push(monkeypatch):
    direction = torch.randn(8, 2)
    monkeypatch.setattr("flowworld.train.distill.push", lambda *_: direction)
    place = torch.zeros(8, 2, requires_grad=True)

    def student(x_t, t):
        return place - x_t  # its result is always `place`

    distill_loss(student, None, lambda x, t: torch.zeros_like(x), torch.randn(8, 2), 1).backward()
    assert torch.allclose(-place.grad * 8, direction)


def test_student_and_critic_learn_only_their_own_lesson():
    student, critic, teacher = (make_model(seed=seed) for seed in range(3))
    teacher.requires_grad_(False)
    clip, hints, noise = (
        torch.rand(1, 3, 3, 8, 8),
        torch.zeros(1, 3).long(),
        torch.randn(2, 3, 8, 8),
    )
    views = [after(one, clip, hints) for one in (student, teacher, critic)]
    distill_loss(*views, noise, steps=2).backward()
    assert all(x.grad is None for x in teacher.parameters())
    assert student.leave.weight.grad.any() and critic.leave.weight.grad.any()
    assert not torch.equal(student.leave.weight.grad, critic.leave.weight.grad)


def test_quick_draw_by_hand():
    """A perfect model of one point finds it at once, and the last guess is returned."""
    seen = []

    def model(x_t, t):
        seen.append((x_t, t))
        return (3 - x_t) / (1 - t[:, None])

    noise = torch.randn(5, 2)
    assert torch.allclose(quick_draw(model, noise, steps=4), torch.full((5, 2), 3.0))
    assert [t[0].item() for _, t in seen] == [0, 0.25, 0.5, 0.75]
    assert torch.equal(seen[0][0], noise)
    seen.clear()
    quick_draw(model, noise, steps=4, stop=2)
    assert len(seen) == 2


def test_only_the_last_step_has_gradients():
    weight, calls = torch.ones(1, requires_grad=True), []

    def model(x_t, t):
        calls.append(torch.is_grad_enabled())
        return weight * x_t

    assert quick_draw(model, torch.randn(4, 2), steps=3).requires_grad
    assert calls == [False, False, True]
    with torch.no_grad():
        assert not quick_draw(model, torch.randn(4, 2), steps=3).requires_grad


def test_the_sizes_of_the_jumps():
    jumps = torch.tensor([0, 1 / 128, 1 / 8, 1 / 4, 1 / 2, 1])
    assert number_of(jumps).tolist() == [0, 0, 0, 1, 2, 3]


def test_tiny_steps_are_usual_flow_matching():
    """Without jumps, the loss is the one of chapter 02, and 8 small jumps are 8 Euler steps."""
    view, asked = after(make_model(), torch.randn(2, 4, 3, 8, 8)), {}
    data, noise = torch.randn(6, 3, 8, 8), torch.randn(6, 3, 8, 8)

    def model(x_t, t, jump):
        asked["all"] = (x_t, t, jump)
        return view(x_t, t, jump=jump)

    with torch.no_grad():
        loss = shortcut_loss(model, view, data, share=0)
        x_t, t, jump = asked["all"]
        velocity = (data - x_t) / (1 - t[:, None, None, None])  # the arrow from here to the data
        assert not jump.any()
        assert torch.allclose(loss, (view(x_t, t) - velocity).square().mean(), rtol=1e-3)
        steps = generate(view, noise, 8, euler_step)
        assert torch.allclose(jump_draw(view, noise, 8), steps, atol=1e-5)


def test_a_jump_learns_from_two_half_jumps():
    asked = {}

    def steady(x_t, t, jump):
        asked.setdefault("half", []).append((x_t, t, jump))
        return 4 * t.view(-1, 1) + 1

    def model(x_t, t, jump):
        asked["whole"] = (x_t, t, jump)
        return 4 * (t + jump / 4).view(-1, 1) + 1  # the average of the two arrows

    assert shortcut_loss(model, steady, torch.randn(500, 2), share=1) < 1e-10
    (x, t, half), (x_next, t_next, _) = asked["half"]
    assert set(half.tolist()) == {0.5, 0.25, 0.125}
    assert torch.allclose(t_next, t + half) and torch.allclose(
        x_next, x + half[:, None] * (4 * t[:, None] + 1)
    )
    assert torch.equal(asked["whole"][2], 2 * half) and torch.equal(asked["whole"][1], t)
    assert (t + 2 * half <= 1).all() and not (t % (2 * half)).any()  # on the grid


def test_at_first_the_size_of_the_jump_changes_nothing():
    torch.manual_seed(0)
    new = ShortcutDiT(width=48, depth=2, heads=4, window=4, size=8)
    old = ActionDiT(width=48, depth=2, heads=4, window=4, size=8)
    old.load_state_dict({k: x for k, x in new.state_dict().items() if "length" not in k})
    for model in (new, old):
        torch.nn.init.constant_(model.leave.weight, 0.01)
    x, t = torch.randn(2, 4, 3, 8, 8), torch.rand(2, 4)
    assert torch.equal(new(x, t, jump=torch.ones(2, 4)), old(x, t))


def test_the_size_of_the_last_jump_is_forgotten():
    model, x, t = make_model(), torch.randn(1, 2, 3, 8, 8), torch.rand(1, 2)
    before = model(x, t)
    assert not torch.equal(model(x, t, jump=torch.ones(1, 2)), before)
    assert torch.equal(model(x, t), before)


@pytest.mark.parametrize("method", [quick_draw, jump_draw])
def test_playing_and_training_give_the_same_frames(method):
    model = make_model().requires_grad_(False)
    clip, hints = torch.rand(1, 4, 3, 8, 8), torch.randint(5, (1, 4))
    noise = torch.randn(3, 3, 8, 8)
    at_once = method(after(model, clip, hints), noise, steps=1).clamp(-1, 1)
    world = FastWorld(model, 1, method)
    for number in range(1, 4):
        world.read(clip[:, number - 1 : number], hints[:, number - 1 : number])
        frame = world.draw(noise[number - 1 : number], hints[:, number : number + 1])[0]
        assert torch.allclose(frame, at_once[number - 1 : number], atol=1e-5)


def test_go_on_agrees_with_the_rollout_of_chapter_11():
    model = make_model().requires_grad_(False)
    start, hints = torch.rand(2, 2, 3, 8, 8), torch.randint(5, (2, 9))
    torch.manual_seed(1)
    ours = go_on(World(model, 2), start, 9, hints)
    torch.manual_seed(1)
    noise = torch.stack([torch.randn(2, 3, 8, 8) for _ in range(7)], 1)
    assert torch.allclose(ours, roll_out(model, start, 9, 2, hints, noise), atol=1e-6)


def test_the_critic_learns_with_the_usual_loss():
    """The loss is the push part plus the flow matching loss on the student's results."""
    zero, noise = (lambda x_t, t: torch.zeros_like(x_t)), torch.randn(500, 2)
    torch.manual_seed(2)
    loss = distill_loss(zero, zero, zero, noise, steps=1)  # its results are the noise itself
    assert loss == pytest.approx(2.0, abs=0.3)  # data - noise has the size 1 + 1
    assert flow_loss(zero, noise) == pytest.approx(2.0, abs=0.3)
