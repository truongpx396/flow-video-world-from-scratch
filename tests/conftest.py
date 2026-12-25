"""Settings shared by all tests."""

import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def fixed_seeds():
    """Start every test from the same random numbers, so a failure can be repeated."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)  # also seeds the GPU
