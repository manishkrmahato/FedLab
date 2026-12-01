"""The shared CPU model and explicit parameter snapshots."""

import torch
from torch import nn


def fashion_cnn(seed: int) -> nn.Sequential:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        ).to(device="cpu", dtype=torch.float32)


def parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().flatten() for parameter in model.parameters()])


@torch.no_grad()
def load_parameters(model: nn.Module, snapshot: torch.Tensor) -> None:
    tensors = list(model.parameters())
    for parameter, piece in zip(
        tensors,
        snapshot.split([tensor.numel() for tensor in tensors]),
        strict=True,
    ):
        parameter.copy_(piece.reshape_as(parameter))
