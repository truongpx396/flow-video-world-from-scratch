"""The prompt reaches the model, an empty one works, and a starting picture stays as it is."""

import pytest
import torch

from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss
from flowworld.models.text import WORDS, TextReader, read_words
from flowworld.world.clip import make_clip

WAYS = ("add", "cross", "row")


def make_model(way="cross", **options):
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = PromptDiT(width=48, depth=2, heads=4, frames=4, way=way, **options)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model


def test_every_caption_of_our_world_can_be_read():
    for features in ([], ["collisions"]):
        words = read_words([make_clip(seed, features).caption for seed in range(300)])
        assert words.shape == (300, 12) and (words[:, 0] == 1).all()
        assert words.max() < len(WORDS) and (words[:, 1] == WORDS.index("a")).all()


def test_words_become_the_right_numbers():
    row = read_words(["A red ball, fast"], length=6)[0].tolist()
    assert [WORDS[number] for number in row] == ["(start)", "a", "red", "ball", "fast", "(nothing)"]


def test_unknown_words_and_long_prompts_are_errors():
    with pytest.raises(ValueError, match="crimson"):
        read_words(["a crimson ball"])
    with pytest.raises(ValueError, match="do not know"):
        read_words(["(nothing)"])
    with pytest.raises(ValueError, match="only 11 fit"):
        read_words(["a " * 12])


def test_the_order_of_words_matters():
    torch.manual_seed(0)
    reader = TextReader(width=32)
    pair = read_words(["a red ball and a blue square", "a blue ball and a red square"])
    one, two = reader(pair).mean(1)
    assert not torch.allclose(one, two, atol=1e-3)


@pytest.mark.parametrize("way", WAYS)
def test_another_prompt_gives_another_answer(way):
    model, x, t = make_model(way), torch.randn(2, 4, 3, 32, 32), torch.rand(2)
    ball, square = (model(x, t, read_words([p] * 2)) for p in ("a red ball", "a blue square"))
    assert ball.shape == x.shape and not torch.allclose(ball, square)


@pytest.mark.parametrize("way", WAYS)
def test_an_empty_prompt_works(way):
    model, x, t = make_model(way), torch.randn(2, 4, 3, 32, 32), torch.rand(2)
    assert torch.equal(model(x, t), model(x, t, read_words(["", ""])))


@pytest.mark.parametrize("way", WAYS)
def test_each_clip_follows_its_own_prompt(way):
    model, x, t = make_model(way), torch.randn(2, 4, 3, 32, 32), torch.rand(2)
    words = read_words(["a red ball", "a blue square"])
    together = model(x, t, words)
    for i in range(2):
        alone = model(x[i : i + 1], t[i : i + 1], words[i : i + 1])
        assert torch.allclose(together[i : i + 1], alone, atol=1e-5)


@pytest.mark.parametrize("way", WAYS)
def test_a_new_model_ignores_the_words_and_answers_black(way):
    model, x = PromptDiT(48, 2, 4, frames=4, way=way), torch.randn(1, 4, 3, 32, 32)
    assert (model(x, torch.rand(1), read_words(["a red ball"])) == -1).all()
    assert (PromptDiT(48, 2, 4, frames=4, way=way, first_guess=0)(x, torch.rand(1)) == 0).all()


def test_latents_work_too():
    model = make_model(patch=2, size=16, channels=4)
    x = torch.randn(1, 4, 4, 16, 16)
    assert model(x, torch.rand(1), read_words(["a red ball"])).shape == x.shape


@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_the_first_frame_is_kept(guidance):
    model, noise = make_model(), torch.randn(2, 4, 3, 32, 32)
    picture, words = torch.randn(2, 3, 32, 32), read_words(["a red ball", ""])
    made = make_clips(model, noise, words, guidance, steps=3, picture=picture)
    assert torch.equal(made[:, 0], picture)
    assert not torch.allclose(made[:, 1:], noise[:, 1:])
    other = make_clips(model, noise, words, guidance, steps=3, picture=-picture)
    assert not torch.allclose(made[:, 1:], other[:, 1:])  # the other frames look at it


class Spy(torch.nn.Module):
    """Notes what the loss gives to the model."""

    def forward(self, x_t, t, words):
        self.x_t, self.t, self.words = x_t, t, words
        return torch.zeros_like(x_t)


def test_the_loss_drops_prompts_and_finishes_first_frames():
    torch.manual_seed(0)
    spy, clips = Spy(), torch.randn(400, 3, 1, 4, 4)
    words = read_words(["a red ball"] * 400)
    prompt_loss(spy, clips, words, drop=0.25, picture=0.5)
    empty = (spy.words == read_words([""])).all(1)
    assert 0.15 < empty.float().mean() < 0.35
    assert torch.equal(spy.words[~empty], words[~empty])
    finished = spy.t[:, 0] == 1
    assert 0.4 < finished.float().mean() < 0.6
    assert torch.equal(spy.x_t[finished, 0], clips[finished, 0])
    assert (spy.t[:, 1:] < 1).all() and torch.equal(spy.t[:, 1], spy.t[:, 2])


def test_finished_frames_do_not_count_in_the_loss():
    class Cheater(torch.nn.Module):
        """Right everywhere except in the first frame."""

        def forward(self, x_t, t, words):
            answer = (clips - x_t) / (1 - t).clamp_min(1e-6)[..., None, None, None]
            answer[:, 0] = 1000
            return answer

    clips = torch.randn(8, 3, 1, 4, 4)
    loss = prompt_loss(Cheater(), clips, read_words([""] * 8), picture=1.0, times="uniform")
    assert loss < 1e-3
