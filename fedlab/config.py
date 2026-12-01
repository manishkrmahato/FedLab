"""Run configuration for a single matched-seed condition."""

import math
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

ALGORITHMS = {"fedavg", "uniform_fedavg", "fedprox", "scaffold", "central"}


@dataclass(frozen=True)
class RunConfig:
    algorithm: str = "fedavg"
    seed: int = 101
    split_seed: int = 20261201
    partition: str = "dirichlet"
    alpha: float = 0.5
    clients: int = 10
    invited: int = 10
    dropout: float = 0.0
    rounds: int = 12
    local_steps: int = 5
    local_epochs: int = 0
    batch_size: int = 64
    local_rate: float = 0.1
    mu: float = 0.0
    server_rate: float = 1.0
    fit_per_class: int = 4_800
    validation_per_class: int = 600
    holdout_per_class: int = 600
    subset: bool = False
    min_fit: int = 64
    min_holdout: int = 30
    evaluate_every: int = 5
    evaluation_batch_size: int = 256
    threads: int = 4
    checkpoints: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            expected = type(field.default)
            allowed = (int, float) if expected is float else (expected,)
            if type(value) not in allowed:
                raise ValueError(f"{field.name} must be {expected.__name__}")
            if expected is float and not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        if self.partition not in {"iid", "dirichlet", "fixed_volume"}:
            raise ValueError(f"Unknown partition: {self.partition}")
        if not 0 <= self.seed < 2**63 or not 0 <= self.split_seed < 2**63:
            raise ValueError("Seeds must be nonnegative signed 64-bit integers")
        if not 1 <= self.invited <= self.clients or not 0 <= self.dropout <= 1:
            raise ValueError("Invitations must be within the population and dropout in [0, 1]")
        if not (
            self.batch_size > 0
            and self.rounds > 0
            and self.evaluate_every > 0
            and self.evaluation_batch_size > 0
            and self.threads > 0
        ):
            raise ValueError("Round, batch, evaluation and thread budgets must be positive")
        if (
            min(
                self.fit_per_class,
                self.validation_per_class,
                self.holdout_per_class,
                self.min_fit,
                self.min_holdout,
            )
            < 1
        ):
            raise ValueError("Split quotas and client minima must be positive")
        if min(self.local_steps, self.local_epochs) < 0 or bool(self.local_steps) == bool(
            self.local_epochs
        ):
            raise ValueError("Set exactly one positive local step or epoch budget")
        if self.algorithm == "central" and (
            self.local_epochs or self.dropout or self.invited != self.clients
        ):
            raise ValueError(
                "Centralized reference uses a full-participation-equivalent step budget"
            )
        if self.local_rate <= 0 or self.server_rate <= 0 or self.alpha <= 0 or self.mu < 0:
            raise ValueError("Rates and alpha must be positive, and mu must be nonnegative")
        if self.algorithm != "fedprox" and self.mu != 0:
            raise ValueError("Only FedProx accepts a nonzero mu")
        if self.algorithm != "scaffold" and self.server_rate != 1:
            raise ValueError("Only SCAFFOLD accepts a non-unit server rate")


def load_config(path: Path, overrides: list[str]) -> RunConfig:
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    for override in overrides:
        value = tomllib.loads(override)
        if len(value) != 1:
            raise ValueError("Each --set must contain one TOML key and value")
        cfg.update(value)
    return replace(RunConfig(), **cfg)
