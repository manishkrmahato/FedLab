"""Content fingerprints and validation for frozen experimental artifacts."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data import sha256_file
from .partition import index_hash


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_indices(output: Path, manifest: dict) -> None:
    with np.load(output / "indices.npz", allow_pickle=False) as arrays:
        clients = manifest["config"]["clients"]
        names = ["fit", "validation", "holdout"] + [
            f"{pool}_{i}" for pool in ("fit", "holdout") for i in range(clients)
        ]
        fingerprint = index_hash(*(arrays[name] for name in names))
    if fingerprint != manifest["partition_hash"]:
        raise ValueError(f"Partition fingerprint mismatch in {output}")
    if read_json(output / "partition.json")["hash"] != fingerprint:
        raise ValueError(f"Partition summary mismatch in {output}")


def verify_complete(output: Path, config_hash: str | None = None) -> dict:
    manifest = read_json(output / "manifest.json")
    if manifest["schema"] != 2 or manifest["status"] != "complete":
        raise ValueError(f"Expected a completed schema-2 run in {output}")
    config = manifest["config"]
    if digest(config) != manifest["config_hash"] or (
        config_hash is not None and config_hash != manifest["config_hash"]
    ):
        raise ValueError(f"Configuration fingerprint mismatch in {output}")
    if (
        digest({field: manifest[field] for field in ("source_hashes", "lock_hash", "host")})
        != manifest["execution_hash"]
    ):
        raise ValueError(f"Execution fingerprint mismatch in {output}")
    expected_files = {"events.jsonl", "indices.npz", "partition.json"}
    for item in manifest["checkpoints"].values():
        expected_files.add(item["file"])
        if manifest["artifact_hashes"].get(item["file"]) != item["sha256"]:
            raise ValueError(f"Checkpoint checksum metadata mismatch in {output}")
    if set(manifest["artifact_hashes"]) != expected_files:
        raise ValueError(f"Incomplete artifact inventory in {output}")
    for filename, checksum in manifest["artifact_hashes"].items():
        if Path(filename).name != filename or sha256_file(output / filename) != checksum:
            raise ValueError(f"Artifact checksum mismatch in {output / filename}")
    verify_indices(output, manifest)
    rows = read_events(output / "events.jsonl")
    training = [row for row in rows if row["kind"] in ("round", "central_block")]
    if [row["unit"] for row in training] != list(range(1, config["rounds"] + 1)):
        raise ValueError(f"Missing or duplicate training units in {output}")
    totals = {"steps": 0, "examples": 0, "payload_bytes": 0, "successful_rounds": 0}
    for row in training:
        if row["status"] != "complete":
            raise ValueError(f"Non-completed unit in {output}")
        if row["payload_bytes"] != sum(
            row[f"{field}_bytes"]
            for field in ("model_downlink", "model_uplink", "control_downlink", "control_uplink")
        ):
            raise ValueError(f"Invalid directional payload total in {output}")
        for field in ("steps", "examples", "payload_bytes"):
            totals[field] += row[field]
            if row[f"cumulative_{field}"] != totals[field]:
                raise ValueError(f"Inconsistent cumulative {field} in {output}")
        totals["successful_rounds"] += int(row.get("aggregated", False))
    if any(manifest["totals"][key] != value for key, value in totals.items()):
        raise ValueError(f"Manifest totals mismatch in {output}")
    expected = set(range(0, config["rounds"], config["evaluate_every"])) | {config["rounds"]}
    observed = [row["unit"] for row in rows if row["kind"] == "validation"]
    if observed != sorted(expected):
        raise ValueError(f"Inconsistent validation checkpoints in {output}")
    if config["checkpoints"] and set(manifest["checkpoints"]) != {str(i) for i in expected}:
        raise ValueError(f"Missing saved evaluation checkpoints in {output}")
    return manifest


def load_checkpoint(path: Path, manifest: dict, *, unit: int) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = ("config_hash", "partition_hash", "dataset", "execution_hash")
    if (
        state["schema"] != 2
        or state["unit"] != unit
        or any(state[key] != manifest[key] for key in expected)
    ):
        raise ValueError(f"Incompatible checkpoint {path}")
    vectors = (state["model"], *state["client_controls"])
    if manifest["config"]["algorithm"] == "scaffold":
        if (
            state["control"] is None
            or len(state["client_controls"]) != manifest["config"]["clients"]
        ):
            raise ValueError(f"Missing SCAFFOLD control state in {path}")
        vectors += (state["control"],)
    elif state["control"] is not None or state["client_controls"]:
        raise ValueError(f"Unexpected control state in {path}")
    for vector in vectors:
        if (
            vector.shape != (manifest["parameter_count"],)
            or vector.dtype != torch.float32
            or not torch.isfinite(vector).all()
        ):
            raise ValueError(f"Invalid checkpoint tensor in {path}")
    if not math.isfinite(state["totals"]["training_seconds"]):
        raise ValueError(f"Invalid checkpoint training counter in {path}")
    return state
