"""Evaluate only preselected and integrity-checked checkpoints."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .artifacts import digest, load_checkpoint, read_events, read_json, verify_complete, write_json
from .data import Examples, load_fashion_test, load_fashion_training, sha256_file
from .experiment import execution_info
from .metrics import evaluate, evaluate_clients
from .models import fashion_cnn, load_parameters
from .runtime import configure_cpu
from .study import primary_plan, verify_primary_plan


def freeze(root: Path, destination: Path, *, fixture: bool = False) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    plan = read_json(root / "plan.json")
    if fixture:
        if plan["stage"] != "rehearsal":
            raise ValueError("Fixture evaluation requires a rehearsal plan")
    elif (
        plan["stage"] != "primary"
        or len(plan["runs"]) != 100
        or plan["template_hash"] != digest(primary_plan())
        or not plan["selection_hash"]
    ):
        raise ValueError("Official evaluation requires the reviewed, resolved 100-run primary plan")
    if not fixture:
        verify_primary_plan(plan)
    environment = read_json(root / "execution.json")
    chosen = {}
    for row in plan["runs"]:
        directory = root / row["id"]
        manifest = verify_complete(directory, row["config_hash"])
        if any(manifest[key] != value for key, value in environment.items()):
            raise ValueError(f"Frozen run differs from batch execution fingerprint at {row['id']}")
        if not fixture and not manifest["dataset"].startswith("fashion-mnist/train:"):
            raise ValueError(
                "Official evaluation requires verified Fashion-MNIST training artifacts"
            )
        final = manifest["config"]["rounds"]
        units = sorted(map(int, manifest["checkpoints"]))
        if not units or units[-1] != final:
            raise ValueError(f"Final budget checkpoint missing for {row['id']}")
        chosen[row["id"]] = {
            "manifest_hash": sha256_file(directory / "manifest.json"),
            "global_units": units,
            "client_unit": final,
        }
    frozen = {
        "schema": 1,
        "mode": "fixture" if fixture else "official",
        "plan_hash": digest(plan),
        "runs": chosen,
    }
    write_json(destination, frozen)
    return frozen


def replay(
    root: Path,
    frozen_path: Path,
    output: Path,
    *,
    data_root: Path,
    approve_official: bool = False,
    fixture_data: Examples | None = None,
) -> dict:
    frozen = read_json(frozen_path)
    plan = read_json(root / "plan.json")
    fixture = frozen["mode"] == "fixture"
    if frozen["schema"] != 1 or digest(plan) != frozen["plan_hash"]:
        raise ValueError("Frozen plan does not match the training plan")
    if fixture:
        if plan["stage"] != "rehearsal":
            raise ValueError("Fixture replay requires rehearsal artifacts")
    elif (
        not approve_official
        or frozen["mode"] != "official"
        or plan["stage"] != "primary"
        or len(plan["runs"]) != 100
        or plan["template_hash"] != digest(primary_plan())
        or fixture_data is not None
    ):
        raise ValueError("Official replay requires explicit approval and a frozen primary plan")
    if not fixture:
        verify_primary_plan(plan)
    if output.exists():
        raise FileExistsError(output)
    if set(frozen["runs"]) != {row["id"] for row in plan["runs"]}:
        raise ValueError("Frozen run roster differs from the training plan")
    manifests = {}
    for row in plan["runs"]:
        directory = root / row["id"]
        chosen = frozen["runs"][row["id"]]
        if sha256_file(directory / "manifest.json") != chosen["manifest_hash"]:
            raise ValueError(f"Manifest changed after freeze for {row['id']}")
        manifest = verify_complete(directory, row["config_hash"])
        if (
            chosen["global_units"] != sorted(map(int, manifest["checkpoints"]))
            or chosen["client_unit"] != manifest["config"]["rounds"]
        ):
            raise ValueError("Frozen checkpoint selection violates the fixed budget rule")
        manifests[row["id"]] = manifest
    settings = plan["runs"][0]["config"]
    configure_cpu(settings["threads"])
    if any(
        manifest["execution_hash"] != digest(execution_info()) for manifest in manifests.values()
    ):
        raise ValueError("Replay runtime differs from the frozen training environment")
    train = fixture_data if fixture_data is not None else load_fashion_training(data_root)
    if any(manifest["dataset"] != train.identity for manifest in manifests.values()):
        raise ValueError("Replay fitting archive differs from the training archive")
    if train.identity.startswith("fashion-mnist/test:"):
        raise ValueError("Cannot use official test as a replay fitting archive")
    test = None if fixture else load_fashion_test(data_root)

    results = []
    holdout_references = {}
    for row in plan["runs"]:
        directory = root / row["id"]
        chosen = frozen["runs"][row["id"]]
        manifest = manifests[row["id"]]
        config = manifest["config"]
        model = fashion_cnn(config["seed"])
        with np.load(directory / "indices.npz", allow_pickle=False) as arrays:
            global_indices = arrays["validation"] if fixture else np.arange(len(test.labels))
            local = tuple(arrays[f"holdout_{i}"] for i in range(config["clients"]))
        history = {
            point["unit"]: point
            for point in read_events(directory / "events.jsonl")
            if point["kind"] == "validation"
        }
        points = []
        for unit in chosen["global_units"]:
            item = manifest["checkpoints"][str(unit)]
            state = load_checkpoint(directory / item["file"], manifest, unit=unit)
            load_parameters(model, state["model"])
            metric = evaluate(
                model,
                train if fixture else test,
                global_indices,
                batch_size=config["evaluation_batch_size"],
            )
            counters = {
                key: history[unit][key]
                for key in (
                    "cumulative_steps",
                    "cumulative_examples",
                    "cumulative_payload_bytes",
                    "successful_rounds",
                    "training_seconds",
                )
            }
            points.append({"unit": unit, **counters, **asdict(metric)})
        clients = None
        if not fixture or not train.identity.startswith("fashion-mnist/train:"):
            clients = evaluate_clients(
                model, train, local, batch_size=config["evaluation_batch_size"]
            )
            if config["algorithm"] == "central":
                # Reuse the pooled final model across client views without duplicating global results.
                views = {}
                for peer in plan["runs"]:
                    if (
                        peer["config"]["seed"] != config["seed"]
                        or peer["config"]["algorithm"] != "fedavg"
                    ):
                        continue
                    peer_dir = root / peer["id"]
                    with np.load(peer_dir / "indices.npz", allow_pickle=False) as arrays:
                        indices = tuple(
                            arrays[f"holdout_{i}"] for i in range(peer["config"]["clients"])
                        )
                    key = manifests[peer["id"]]["partition_hash"]
                    if key not in views:
                        views[key] = evaluate_clients(
                            model, train, indices, batch_size=config["evaluation_batch_size"]
                        )
                holdout_references[row["id"]] = views
        results.append(
            {
                "id": row["id"],
                "condition": row["condition"],
                "config": config,
                "partition": read_json(directory / "partition.json"),
                "points": points,
                "clients": clients,
                "client_unit": chosen["client_unit"],
            }
        )
    report = {
        "schema": 1,
        "mode": "fixture" if fixture else "official-test",
        "plan_hash": frozen["plan_hash"],
        "freeze_hash": digest(frozen),
        "evaluation_dataset": train.identity if fixture else test.identity,
        "runs": results,
        "pooled_holdout_views": holdout_references,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
