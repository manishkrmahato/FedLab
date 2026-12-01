import numpy as np
import pytest
import torch

from fedlab.data import Examples
from fedlab.runtime import configure_cpu


@pytest.fixture(scope="session", autouse=True)
def cpu():
    configure_cpu(1)


@pytest.fixture
def labels():
    return np.repeat(np.arange(10), 36)


@pytest.fixture
def synthetic(labels):
    rng = torch.Generator().manual_seed(888)
    images = torch.randint(0, 256, (len(labels), 28, 28), generator=rng, dtype=torch.uint8)
    return Examples(images, torch.from_numpy(labels), "synthetic-fixture")
