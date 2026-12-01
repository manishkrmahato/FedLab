"""Validation-only runs and their reproducible artifacts."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from .algorithms import ServerState, initialize
from .artifacts import digest, load_checkpoint, read_json, verify_indices, write_json
from .config import RunConfig
from .data import Examples, load_fashion_training, sha256_file
from .metrics import evaluate
from .models import fashion_cnn, load_parameters, parameters
from .partition import Partition, generator, partition_clients, stratified_pools
from .runtime import memory_snapshot
from .simulation import Participation, execute_round, payload
from .training import Work, batches, train_batches


def _git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _event(path: Path, event: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, allow_nan=False) + "\n")


def _write_partition(directory: Path, partition: Partition, labels: np.ndarray) -> None:
    write_json(directory / "partition.json", partition.manifest(labels))
    arrays = {name: getattr(partition.pools, name) for name in ("fit", "validation", "holdout")}
    for name, client_indices in (("fit", partition.fit), ("holdout", partition.holdout)):
        arrays.update(
            {f"{name}_{client}": indices for client, indices in enumerate(client_indices)}
        )
    np.savez_compressed(directory / "indices.npz", **arrays)


@contextmanager
def _claim(lock: Path):
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"Another process owns {lock.stem}") from error
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_experiment(
    cfg: RunConfig,
    output: Path,
    *,
    data_root: Path = Path("data/fashion-mnist"),
    data: Examples | None = None,
    resume: bool = False,
    stop_after: int | None = None,
) -> dict:
    """Run or continue one condition with validation as its only evaluation split."""
    with _claim(output.parent / ".locks" / f"{output.name}.lock"):
        return _run(cfg, output, data_root, data, resume, stop_after)


def execution_info() -> dict:
    source = Path(__file__).resolve().parent
    lock = source.parent / "uv.lock"
    return {
        "source_hashes": {p.name: sha256_file(p) for p in sorted(source.glob("*.py"))},
        "lock_hash": sha256_file(lock) if lock.is_file() else None,
        "host": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "dataloader_workers": 0,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "mkldnn": torch.backends.mkldnn.enabled,
            "torch_build": torch.__config__.show(),
            "dependencies": {
                key: version(key) for key in ("torchvision", "scipy", "pandas", "matplotlib")
            },
        },
    }


def _run(cfg, output, data_root, data, resume, stop_after):
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    resources_start = memory_snapshot()
    workspace_free_start = shutil.disk_usage(output).free
    system_minimum = resources_start.get("available_ram_bytes")
    config = asdict(cfg)
    config_hash = digest(config)
    git_status = _git("status", "--porcelain")
    execution = execution_info()
    manifest = {
        "schema": 2,
        "status": "running",
        "config": config,
        "config_hash": config_hash,
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": None if git_status is None else bool(git_status),
        **execution,
        "rng": "NumPy PCG64 SeedSequence(seed, stream, keys); torch CPU model seed",
        "resources_start": resources_start,
        "workspace_free_start": workspace_free_start,
    }
    manifest_path = output / "manifest.json"
    events_path = output / "events.jsonl"
    manifest["execution_hash"] = digest(execution)
    manifest["checkpoints"] = {}
    manifest["resume_history"] = []
    previous = read_json(manifest_path) if resume else None
    if previous is not None and (
        previous["status"] not in {"interrupted", "running"}
        or previous["schema"] != 2
        or previous["config_hash"] != config_hash
        or previous["execution_hash"] != manifest["execution_hash"]
    ):
        raise ValueError(
            "Resume requires an interrupted run with identical config, code and runtime"
        )
    if not resume:
        write_json(manifest_path, manifest)
    totals = dict(
        steps=0,
        examples=0,
        payload_bytes=0,
        training_seconds=0.0,
        evaluation_seconds=0.0,
        checkpoint_seconds=0.0,
        completed_units=0,
        successful_rounds=0,
    )
    resume_verified = not resume
    try:
        setup_start = perf_counter()
        data = data if data is not None else load_fashion_training(data_root)
        if data.identity.startswith("fashion-mnist/test:"):
            raise ValueError("The official test split is sealed for training and development runs")
        labels = data.labels.numpy()
        quotas = (cfg.fit_per_class, cfg.validation_per_class, cfg.holdout_per_class)
        pools = stratified_pools(labels, quotas, cfg.split_seed, subset=cfg.subset)
        partition = partition_clients(
            labels,
            pools,
            clients=cfg.clients,
            recipe=cfg.partition,
            seed=cfg.seed,
            alpha=cfg.alpha,
            min_fit=cfg.min_fit,
            min_holdout=cfg.min_holdout,
        )
        scratch = fashion_cnn(cfg.seed)
        initial = parameters(scratch)
        state = initialize(initial, cfg.clients, scaffold=cfg.algorithm == "scaffold")
        manifest.update(
            dataset=data.identity,
            partition_hash=partition.fingerprint,
            initial_hash=hashlib.sha256(initial.numpy().tobytes()).hexdigest(),
            parameter_count=initial.numel(),
            model_bytes=initial.numel() * initial.element_size(),
            setup_seconds=perf_counter() - setup_start,
        )
        first_unit = 0
        if previous is not None:
            manifest["resume_history"] = list(previous["resume_history"])
            attempt_number = len(manifest["resume_history"]) + 1
            archive = output / "recovery"
            archive.mkdir(exist_ok=True)
            saved = previous["checkpoints"]
            history = events_path.read_bytes() if events_path.exists() else b""
        if previous is not None and saved:
            if any(
                manifest[key] != previous.get(key)
                for key in ("dataset", "partition_hash", "initial_hash")
            ):
                raise ValueError("Resume partition, dataset or initial weights changed")
            verify_indices(output, previous)
            for entry in saved.values():
                if sha256_file(output / entry["file"]) != entry["sha256"]:
                    raise ValueError(f"Checkpoint checksum mismatch in {entry['file']}")
            first_unit = max(map(int, saved))
            checkpoint = load_checkpoint(
                output / saved[str(first_unit)]["file"], manifest, unit=first_unit
            )
            prefix = history[: checkpoint["event_offset"]]
            if hashlib.sha256(prefix).hexdigest() != checkpoint["event_prefix_hash"]:
                raise ValueError("Event history does not match recovery checkpoint")
            state = ServerState(
                checkpoint["model"], checkpoint["control"], checkpoint["client_controls"]
            )
            totals.update(checkpoint["totals"])
            manifest["checkpoints"] = dict(saved)
            if cfg.algorithm == "central":
                load_parameters(scratch, state.model)
        elif previous is not None:
            if any(
                key in previous and previous[key] != manifest[key]
                for key in ("dataset", "partition_hash", "initial_hash")
            ):
                raise ValueError("Resume partition, dataset or initial weights changed")
            prefix = b""
        if previous is not None:
            archived = Path(mkdtemp(prefix=f"attempt-{attempt_number:03}-", dir=archive))
            (archived / "events.jsonl").write_bytes(history)
            write_json(archived / "manifest.json", previous)
            manifest["resume_history"].append(
                {
                    "attempt": attempt_number,
                    "from_unit": first_unit,
                    "previous_status": previous["status"],
                    "wall_seconds": previous.get("wall_seconds"),
                }
            )
            temporary = events_path.with_suffix(".tmp")
            temporary.write_bytes(prefix)
            temporary.replace(events_path)
            resume_verified = True
            write_json(manifest_path, manifest)
        if previous is None or not saved:
            _write_partition(output, partition, labels)

        def validate(unit: int) -> None:
            stamp = perf_counter()
            load_parameters(scratch, state.model)
            result = evaluate(scratch, data, pools.validation, batch_size=cfg.evaluation_batch_size)
            duration = perf_counter() - stamp
            totals["evaluation_seconds"] += duration
            _event(
                events_path,
                {
                    "kind": "validation",
                    "unit": unit,
                    "seconds": duration,
                    "cumulative_steps": totals["steps"],
                    "cumulative_examples": totals["examples"],
                    "cumulative_payload_bytes": totals["payload_bytes"],
                    "successful_rounds": totals["successful_rounds"],
                    "training_seconds": totals["training_seconds"],
                    **asdict(result),
                },
            )
            if cfg.checkpoints:
                stamp = perf_counter()
                checkpoint = output / f"checkpoint-{unit:04}.pt"
                temporary = checkpoint.with_suffix(".tmp")
                prefix = events_path.read_bytes()
                torch.save(
                    {
                        "schema": 2,
                        "unit": unit,
                        "model": state.model,
                        "control": state.control,
                        "client_controls": state.client_controls,
                        "config_hash": config_hash,
                        "partition_hash": partition.fingerprint,
                        "dataset": data.identity,
                        "execution_hash": manifest["execution_hash"],
                        "event_offset": len(prefix),
                        "event_prefix_hash": hashlib.sha256(prefix).hexdigest(),
                        "totals": dict(totals),
                    },
                    temporary,
                )
                temporary.replace(checkpoint)
                duration = perf_counter() - stamp
                totals["checkpoint_seconds"] += duration
                manifest["checkpoints"][str(unit)] = {
                    "file": checkpoint.name,
                    "sha256": sha256_file(checkpoint),
                }
                write_json(manifest_path, manifest)
                _event(
                    events_path,
                    {
                        "kind": "checkpoint",
                        "unit": unit,
                        "seconds": duration,
                        "file": checkpoint.name,
                        "bytes": checkpoint.stat().st_size,
                    },
                )

        if previous is None or not saved:
            validate(0)
        for round_index in range(first_unit, cfg.rounds):
            central = cfg.algorithm == "central"
            event = {"kind": "central_block" if central else "round", "unit": round_index + 1}
            try:
                if central:
                    stamp = perf_counter()
                    work = Work()
                    try:
                        index_batches = batches(
                            pools.fit,
                            generator(cfg.seed, 6, round_index, 0),
                            cfg.batch_size,
                            steps=cfg.clients * cfg.local_steps,
                        )
                        train_batches(scratch, data, index_batches, cfg.local_rate, work)
                        snapshot = parameters(scratch)
                        if not torch.isfinite(snapshot).all():
                            raise FloatingPointError("Nonfinite centralized parameters")
                        state = initialize(snapshot, cfg.clients, scaffold=False)
                    finally:
                        event.update(
                            payload(state.model, Participation((), ()), scaffold=False),
                            steps=work.steps,
                            examples=work.examples,
                            seconds=perf_counter() - stamp,
                        )
                else:
                    state = execute_round(
                        cfg, state, scratch, data, partition.fit, round_index, event
                    )
                event["status"] = "complete"
                totals["completed_units"] += 1
                totals["successful_rounds"] += int(event.get("aggregated", False))
            except BaseException:
                event["status"] = "incomplete"
                raise
            finally:
                for field in ("steps", "examples", "payload_bytes"):
                    totals[field] += event.get(field, 0)
                    event[f"cumulative_{field}"] = totals[field]
                totals["training_seconds"] += event.get("seconds", 0)
                snapshot = memory_snapshot()
                event["resources"] = snapshot
                available = snapshot.get("available_ram_bytes")
                if available is not None:
                    system_minimum = (
                        available if system_minimum is None else min(system_minimum, available)
                    )
                _event(events_path, event)
            if (round_index + 1) % cfg.evaluate_every == 0 or round_index + 1 == cfg.rounds:
                validate(round_index + 1)
            if stop_after == round_index + 1:
                raise KeyboardInterrupt("Requested rehearsal interruption")
        manifest["status"] = "complete"
        retained = ["events.jsonl", "indices.npz", "partition.json"]
        retained.extend(item["file"] for item in manifest["checkpoints"].values())
        manifest["artifact_hashes"] = {name: sha256_file(output / name) for name in retained}
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        if resume_verified:
            elapsed = perf_counter() - start
            manifest.update(
                totals=totals,
                wall_seconds=elapsed,
                attempt_wall_seconds=elapsed
                + sum(point["wall_seconds"] or 0 for point in manifest["resume_history"]),
                resources_end=memory_snapshot(),
                minimum_sampled_ram_bytes=system_minimum,
                workspace_free_end=shutil.disk_usage(output).free,
                artifact_bytes_before_final_manifest=sum(
                    p.stat().st_size for p in output.rglob("*") if p.is_file()
                ),
            )
            write_json(manifest_path, manifest)
    return manifest
