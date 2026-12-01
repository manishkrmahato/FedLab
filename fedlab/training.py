"""Minibatch generation and shared plain-SGD training."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Examples


@dataclass
class Work:
    steps: int = 0
    examples: int = 0


def batches(
    indices: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
    *,
    steps: int | None = None,
    epochs: int | None = None,
) -> Iterator[np.ndarray]:
    if (steps is None) == (epochs is None):
        raise ValueError("Choose one step or epoch budget")
    if not len(indices) or min(batch_size, steps if steps is not None else epochs) < 1:
        raise ValueError("Batches require nonempty data and positive work budgets")
    if steps is not None:
        for _ in range(steps):
            yield rng.choice(indices, size=batch_size, replace=True)
    else:
        for _ in range(epochs):
            shuffled = rng.permutation(indices)
            for start in range(0, len(shuffled), batch_size):
                yield shuffled[start : start + batch_size]


def proximal_penalty(model: nn.Module, reference: torch.Tensor, mu: float) -> torch.Tensor:
    local = torch.cat([parameter.flatten() for parameter in model.parameters()])
    return (mu / 2) * (local - reference.detach()).square().sum()


def train_batches(
    model: nn.Module,
    data: Examples,
    index_batches: Iterable[np.ndarray],
    rate: float,
    work: Work,
    *,
    reference: torch.Tensor | None = None,
    mu: float = 0.0,
    correction: torch.Tensor | None = None,
) -> None:
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    model_parameters = tuple(model.parameters())
    correction_pieces = None
    if correction is not None:
        correction_pieces = correction.detach().split([p.numel() for p in model_parameters])
    for indices in index_batches:
        inputs, targets = data.batch(indices)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), targets)
        work.examples += len(indices)
        if mu:
            if reference is None:
                raise ValueError("FedProx needs a frozen global reference")
            loss = loss + proximal_penalty(model, reference, mu)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite local loss")
        loss.backward()
        if correction_pieces is not None:
            with torch.no_grad():
                for parameter, piece in zip(model_parameters, correction_pieces, strict=True):
                    parameter.grad.add_(piece.reshape_as(parameter))
        optimizer.step()
        work.steps += 1
