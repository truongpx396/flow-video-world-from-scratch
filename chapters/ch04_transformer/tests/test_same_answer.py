"""The fast attention gives the same answer as our simple one."""

import pytest
import torch

from flowworld.models.attention import Attention


@pytest.mark.parametrize("masked", [False, True])
def test_simple_and_fast_attention_agree(masked):
    torch.manual_seed(0)
    fast, simple = Attention(32, heads=4), Attention(32, heads=4, simple=True)
    simple.load_state_dict(fast.state_dict())
    x = torch.randn(3, 5, 12, 32)  # an extra dimension, as in chapter 05
    mask = torch.ones(12, 12, dtype=torch.bool).tril() if masked else None
    assert torch.allclose(fast(x, mask=mask), simple(x, mask=mask), atol=1e-5)
