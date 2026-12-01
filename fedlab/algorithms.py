"""Federated aggregation, including SCAFFOLD Algorithm 1 Option II."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ServerState:
    model: torch.Tensor
    control: torch.Tensor | None = None
    client_controls: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class Update:
    client: int
    samples: int
    model_delta: torch.Tensor
    control_delta: torch.Tensor | None = None


def initialize(model: torch.Tensor, clients: int, *, scaffold: bool) -> ServerState:
    snapshot = model.detach().clone()
    if scaffold:
        return ServerState(
            snapshot,
            torch.zeros_like(snapshot),
            tuple(torch.zeros_like(snapshot) for _ in range(clients)),
        )
    return ServerState(snapshot)


def option_ii_delta(
    model_delta: torch.Tensor, server_control: torch.Tensor, steps: int, rate: float
) -> torch.Tensor:
    if steps < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("SCAFFOLD Option II requires positive executed steps and local rate")
    # Subtracting the old client control gives this equivalent delta form.
    return (-server_control - model_delta / (steps * rate)).detach()


def aggregation_weights(updates: list[Update], *, uniform: bool) -> list[float]:
    if not updates:
        return []
    if any(update.samples <= 0 for update in updates):
        raise ValueError("Every responder must have positive training size")
    if uniform:
        return [1 / len(updates)] * len(updates)
    total = sum(update.samples for update in updates)
    return [update.samples / total for update in updates]


def _check_vector(vector: torch.Tensor, reference: torch.Tensor) -> None:
    if (vector.shape, vector.dtype, vector.device) != (
        reference.shape,
        reference.dtype,
        reference.device,
    ):
        raise ValueError("Update tensor does not match server state")
    if not torch.isfinite(vector).all():
        raise FloatingPointError("Nonfinite update or candidate server tensor")


@torch.no_grad()
def aggregate(
    state: ServerState,
    updates: list[Update],
    *,
    total_clients: int,
    uniform: bool = False,
    server_rate: float = 1.0,
) -> ServerState:
    if total_clients < 1 or not math.isfinite(server_rate) or server_rate <= 0:
        raise ValueError("Total clients and server learning rate must be positive")
    scaffold = state.control is not None
    if scaffold and len(state.client_controls) != total_clients:
        raise ValueError("SCAFFOLD client controls must cover the entire population")
    if not scaffold and (state.client_controls or server_rate != 1.0):
        raise ValueError("Only SCAFFOLD uses controls and a configurable server rate")
    ordered = sorted(updates, key=lambda update: update.client)
    client_ids = {update.client for update in ordered}
    if len(client_ids) != len(ordered) or any(
        not 0 <= client < total_clients for client in client_ids
    ):
        raise ValueError("Updates require unique client IDs in the population")
    weights = aggregation_weights(ordered, uniform=uniform or scaffold)
    model = state.model.clone()
    control = state.control.clone() if scaffold else None
    client_controls = [tensor.clone() for tensor in state.client_controls]
    model_delta = torch.zeros_like(model)
    control_delta = torch.zeros_like(control) if scaffold else None
    for update, weight in zip(ordered, weights, strict=True):
        _check_vector(update.model_delta, model)
        model_delta.add_(update.model_delta, alpha=weight)
        if scaffold:
            if update.control_delta is None:
                raise ValueError("SCAFFOLD responder is missing its control delta")
            _check_vector(update.control_delta, control)
            control_delta.add_(update.control_delta)
            new_client_control = client_controls[update.client]
            new_client_control.add_(update.control_delta)
            _check_vector(new_client_control, control)
        elif update.control_delta is not None:
            raise ValueError("Unexpected control delta outside SCAFFOLD")
    if ordered:
        model.add_(model_delta, alpha=server_rate)
        _check_vector(model, state.model)
        if scaffold:
            control.add_(control_delta, alpha=1 / total_clients)
            _check_vector(control, state.control)
    return ServerState(model, control, tuple(client_controls))
