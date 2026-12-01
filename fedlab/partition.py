"""Stratified global splits and class-conditional client partitions."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


def generator(seed: int, *stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))


def index_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(len(array).to_bytes(8, "little"))
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Pools:
    fit: np.ndarray
    validation: np.ndarray
    holdout: np.ndarray


@dataclass(frozen=True)
class Partition:
    pools: Pools
    fit: tuple[np.ndarray, ...]
    holdout: tuple[np.ndarray, ...]
    attempt: int
    recipe: str

    @property
    def fingerprint(self) -> str:
        return index_hash(
            self.pools.fit, self.pools.validation, self.pools.holdout, *self.fit, *self.holdout
        )

    def manifest(self, labels: np.ndarray) -> dict:
        clients = []
        for client, (fit, holdout) in enumerate(zip(self.fit, self.holdout, strict=True)):
            clients.append(
                {
                    "client": client,
                    "fit_count": len(fit),
                    "holdout_count": len(holdout),
                    "fit_label_counts": np.bincount(labels[fit], minlength=10).tolist(),
                    "holdout_label_counts": np.bincount(labels[holdout], minlength=10).tolist(),
                    "fit_hash": index_hash(fit),
                    "holdout_hash": index_hash(holdout),
                }
            )
        return {
            "recipe": self.recipe,
            "attempt": self.attempt,
            "hash": self.fingerprint,
            "pool_hashes": {
                name: index_hash(getattr(self.pools, name))
                for name in ("fit", "validation", "holdout")
            },
            "clients": clients,
        }


def stratified_pools(
    labels: np.ndarray, counts: tuple[int, int, int], seed: int, *, subset: bool = False
) -> Pools:
    if len(counts) != 3 or any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("Fitting, validation and holdout quotas must be positive integers")
    classes = np.unique(labels)
    if not np.array_equal(classes, np.arange(len(classes))) or not len(classes):
        raise ValueError("Labels must be consecutive integers starting at zero")
    rng = generator(seed, 0)
    fit, validation, holdout = [], [], []
    first, second, third = map(int, np.cumsum(counts))
    for label in classes:
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < third or (not subset and len(indices) != third):
            raise ValueError(
                f"Split quotas {counts} do not cover the {len(indices)} label-{label} examples"
            )
        fit.append(indices[:first])
        validation.append(indices[first:second])
        holdout.append(indices[second:third])
    return Pools(*(np.sort(np.concatenate(parts)) for parts in (fit, validation, holdout)))


def _largest_remainders(totals: np.ndarray, proportions: np.ndarray) -> np.ndarray:
    expected = totals[:, None] * proportions
    counts = np.floor(expected).astype(int)
    for row, total in enumerate(totals):
        order = np.argsort(-(expected[row] - counts[row]), kind="stable")
        counts[row, order[: total - counts[row].sum()]] += 1
    return counts


def _equal_volume(totals: np.ndarray, proportions: np.ndarray, quota: int) -> np.ndarray:
    # Positive support allows iterative scaling to both sets of margins.
    scaled = np.maximum(proportions, np.finfo(float).tiny).copy()
    for _ in range(10_000):
        scaled *= (totals / scaled.sum(axis=1))[:, None]
        scaled *= quota / scaled.sum(axis=0)
        if np.max(np.abs(scaled.sum(axis=1) - totals)) < 1e-8:
            break
    else:
        raise ValueError("Fixed-volume projection did not converge for these proportions")

    base = np.floor(scaled).astype(int)
    classes, clients = base.shape
    row_left = totals - base.sum(axis=1)
    col_left = quota - base.sum(axis=0)
    if not row_left.sum() and not col_left.sum():
        return base
    margins = np.vstack(
        (np.repeat(np.eye(classes), clients, axis=1), np.tile(np.eye(clients), (1, classes)))
    )
    solution = linprog(
        -(scaled - base).ravel(),
        A_eq=margins,
        b_eq=np.r_[row_left, col_left],
        bounds=(0, 1),
        method="highs",
    )
    if not solution.success:
        raise ValueError(f"Fixed-volume integer allocation failed: {solution.message}")
    increments = np.rint(solution.x)
    if np.max(np.abs(solution.x - increments)) > 1e-7:
        raise ValueError("Fixed-volume solver did not return an integral allocation")
    counts = base + increments.reshape(base.shape).astype(int)
    if not (np.array_equal(counts.sum(axis=1), totals) and np.all(counts.sum(axis=0) == quota)):
        raise ValueError("Fixed-volume allocation did not preserve exact margins")
    return counts


def _assign(
    labels: np.ndarray, pool: np.ndarray, counts: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, ...]:
    parts = [[] for _ in range(counts.shape[1])]
    for label, row in enumerate(counts):
        indices = rng.permutation(pool[labels[pool] == label])
        for blocks, chunk in zip(parts, np.split(indices, np.cumsum(row)[:-1]), strict=True):
            blocks.append(chunk)
    return tuple(np.sort(np.concatenate(blocks)) for blocks in parts)


def partition_clients(
    labels: np.ndarray,
    pools: Pools,
    *,
    clients: int,
    recipe: str,
    seed: int,
    alpha: float = 0.5,
    min_fit: int = 64,
    min_holdout: int = 30,
    max_attempts: int = 1_000,
) -> Partition:
    if min(clients, min_fit, min_holdout, max_attempts) < 1:
        raise ValueError("Client count, size minima and attempt limit must be positive")
    if recipe not in {"iid", "dirichlet", "fixed_volume"}:
        raise ValueError(f"Unknown partition recipe: {recipe}")
    if recipe != "iid" and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("Dirichlet alpha must be finite and positive")
    for pool, minimum, name in (
        (pools.fit, min_fit, "fit"),
        (pools.holdout, min_holdout, "holdout"),
    ):
        if len(pool) < clients * minimum:
            raise ValueError(f"{name} pool cannot supply {minimum} examples to {clients} clients")
        if recipe == "fixed_volume" and len(pool) % clients:
            raise ValueError(
                f"Fixed-volume {name} pool size {len(pool)} is not divisible by {clients}"
            )

    rng = generator(seed, 1)
    classes = int(labels.max()) + 1
    fit_totals = np.bincount(labels[pools.fit], minlength=classes)
    holdout_totals = np.bincount(labels[pools.holdout], minlength=classes)
    for attempt in range(1, (max_attempts if recipe == "dirichlet" else 1) + 1):
        if recipe == "iid":
            counts = []
            for totals in (fit_totals, holdout_totals):
                table = np.repeat((totals // clients)[:, None], clients, axis=1)
                for label, remainder in enumerate(totals % clients):
                    table[label, rng.permutation(clients)[:remainder]] += 1
                counts.append(table)
            fit_counts, holdout_counts = counts
        else:
            proportions = rng.dirichlet(np.full(clients, alpha), size=classes)
            if not np.isfinite(proportions).all():
                raise ValueError(
                    f"Nonfinite Dirichlet proportions on attempt {attempt}; check alpha"
                )
            if recipe == "fixed_volume":
                fit_counts = _equal_volume(fit_totals, proportions, len(pools.fit) // clients)
                holdout_counts = _equal_volume(
                    holdout_totals, proportions, len(pools.holdout) // clients
                )
            else:
                fit_counts = _largest_remainders(fit_totals, proportions)
                holdout_counts = _largest_remainders(holdout_totals, proportions)
        if (
            fit_counts.sum(axis=0).min() >= min_fit
            and holdout_counts.sum(axis=0).min() >= min_holdout
        ):
            fit = _assign(labels, pools.fit, fit_counts, generator(seed, 2))
            holdout = _assign(labels, pools.holdout, holdout_counts, generator(seed, 3))
            return Partition(pools, fit, holdout, attempt, recipe)
    raise ValueError(
        f"{recipe} partition could not meet fit/holdout minima {min_fit}/{min_holdout} "
        f"for {clients} clients after {attempt} attempts (seed={seed}, alpha={alpha})"
    )
