"""Synchronous client availability, work, communication and round execution."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .algorithms import ServerState, Update, aggregate, option_ii_delta
from .config import RunConfig
from .data import Examples
from .metrics import update_proxies
from .models import load_parameters, parameters
from .partition import generator
from .training import Work, batches, train_batches


@dataclass(frozen=True)
class Participation:
    invited: tuple[int, ...]
    responders: tuple[int, ...]

    @property
    def dropped(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.invited) - set(self.responders)))


def participation(cfg: RunConfig, round_index: int) -> Participation:
    selected = generator(cfg.seed, 4, round_index).permutation(cfg.clients)[: cfg.invited]
    availability = generator(cfg.seed, 5, round_index).random(cfg.clients)
    invited = tuple(sorted(map(int, selected)))
    return Participation(
        invited, tuple(client for client in invited if availability[client] >= cfg.dropout)
    )


def payload(
    model: torch.Tensor,
    selection: Participation,
    *,
    scaffold: bool,
    uploaded: int | None = None,
) -> dict[str, int]:
    size = model.numel() * model.element_size()
    downlink = len(selection.invited) * size
    uplink = (len(selection.responders) if uploaded is None else uploaded) * size
    return {
        "model_downlink_bytes": downlink,
        "model_uplink_bytes": uplink,
        "control_downlink_bytes": downlink if scaffold else 0,
        "control_uplink_bytes": uplink if scaffold else 0,
        "payload_bytes": (downlink + uplink) * (2 if scaffold else 1),
    }


def execute_round(
    cfg: RunConfig,
    state: ServerState,
    scratch: nn.Module,
    data: Examples,
    fit: tuple[np.ndarray, ...],
    round_index: int,
    event: dict,
) -> ServerState:
    started = perf_counter()
    selection = participation(cfg, round_index)
    scaffold = cfg.algorithm == "scaffold"
    work = Work()
    event.update(
        invited=selection.invited, responders=selection.responders, dropped=selection.dropped
    )
    updates = []
    try:
        for client in selection.responders:
            load_parameters(scratch, state.model)
            correction = state.control - state.client_controls[client] if scaffold else None
            index_batches = batches(
                fit[client],
                generator(cfg.seed, 6, round_index, client),
                cfg.batch_size,
                steps=cfg.local_steps or None,
                epochs=cfg.local_epochs or None,
            )
            previous_steps = work.steps
            train_batches(
                scratch,
                data,
                index_batches,
                cfg.local_rate,
                work,
                reference=state.model,
                mu=cfg.mu,
                correction=correction,
            )
            model_delta = parameters(scratch) - state.model
            control_delta = None
            if scaffold:
                control_delta = option_ii_delta(
                    model_delta, state.control, work.steps - previous_steps, cfg.local_rate
                )
            updates.append(Update(client, len(fit[client]), model_delta, control_delta))
        next_state = aggregate(
            state,
            updates,
            total_clients=cfg.clients,
            uniform=cfg.algorithm == "uniform_fedavg",
            server_rate=cfg.server_rate,
        )
        dispersion, displacement = update_proxies([update.model_delta for update in updates])
        event.update(
            update_dispersion=dispersion, model_displacement=displacement, aggregated=bool(updates)
        )
        return next_state
    finally:
        event.update(
            payload(state.model, selection, scaffold=scaffold, uploaded=len(updates)),
            steps=work.steps,
            examples=work.examples,
            seconds=perf_counter() - started,
            uploaded_clients=[update.client for update in updates],
        )
