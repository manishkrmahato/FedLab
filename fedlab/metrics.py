"""Prediction, client, and parameter-update summaries."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Examples


@dataclass(frozen=True)
class Predictions:
    count: int
    correct: int
    loss: float
    accuracy: float
    macro_f1: float
    confusion: list[list[int]]


def macro_f1(confusion: torch.Tensor) -> float:
    true_positive = confusion.diag()
    denominator = confusion.sum(0) + confusion.sum(1)
    return (2 * true_positive.to(torch.float64) / denominator.clamp_min(1)).mean().item()


@torch.inference_mode()
def evaluate(
    model: nn.Module, data: Examples, indices: np.ndarray, *, batch_size: int = 256
) -> Predictions:
    if not len(indices) or batch_size < 1:
        raise ValueError("Evaluation requires nonempty data and a positive batch size")
    model.eval()
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    loss = 0.0
    for start in range(0, len(indices), batch_size):
        inputs, labels = data.batch(indices[start : start + batch_size])
        logits = model(inputs)
        loss += F.cross_entropy(logits, labels, reduction="none").double().sum().item()
        predicted = logits.argmax(dim=1)
        confusion += torch.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10)
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    correct = int(confusion.trace())
    return Predictions(
        len(indices),
        correct,
        loss / len(indices),
        correct / len(indices),
        macro_f1(confusion),
        confusion.tolist(),
    )


def summarize_clients(predictions: list[Predictions]) -> dict:
    if not predictions:
        raise ValueError("Client evaluation requires at least one client")
    accuracy = np.array([result.accuracy for result in predictions])
    return {
        "clients": [
            {
                "client": client,
                "count": result.count,
                "correct": result.correct,
                "accuracy": result.accuracy,
            }
            for client, result in enumerate(predictions)
        ],
        "weighted_accuracy": sum(p.correct for p in predictions)
        / sum(p.count for p in predictions),
        "mean_accuracy": float(accuracy.mean()),
        "worst_accuracy": float(accuracy.min()),
        "p10_accuracy": float(np.quantile(accuracy, 0.1, method="linear")),
    }


def evaluate_clients(
    model: nn.Module,
    data: Examples,
    holdout: tuple[np.ndarray, ...],
    *,
    batch_size: int = 256,
) -> dict:
    return summarize_clients(
        [evaluate(model, data, indices, batch_size=batch_size) for indices in holdout]
    )


def update_proxies(updates: list[torch.Tensor]) -> tuple[float | None, float | None]:
    if not updates:
        return None, None
    matrix = torch.stack(updates).double()
    displacement = torch.linalg.vector_norm(matrix, dim=1).mean().item()
    if len(updates) < 2:
        return None, displacement
    centered = matrix - matrix.mean(dim=0)
    return centered.square().sum(dim=1).mean().sqrt().item(), displacement
