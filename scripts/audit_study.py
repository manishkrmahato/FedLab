"""Independently audit the frozen roster, data membership and realized work."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from fedlab.artifacts import (
    digest,
    load_checkpoint,
    read_events,
    read_json,
    verify_complete,
    write_json,
)
from fedlab.data import FASHION_TEST, load_fashion_training, sha256_file
from fedlab.partition import index_hash
from fedlab.study import verify_primary_plan

CHECKPOINTS = tuple(range(0, 51, 5))
MODEL_BYTES = 81_960


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_score(point, denominator):
    confusion = np.asarray(point["confusion"])
    require(
        confusion.shape == (10, 10)
        and np.issubdtype(confusion.dtype, np.integer)
        and confusion.min() >= 0
        and confusion.sum() == denominator,
        "Invalid confusion matrix",
    )
    correct = int(confusion.trace())
    total_by_class = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = float(np.sum(2 * confusion.diagonal() / total_by_class.clip(min=1)) / 10)
    require(
        point["count"] == denominator
        and point["correct"] == correct
        and math.isclose(point["accuracy"], correct / denominator, abs_tol=1e-14)
        and math.isclose(point["macro_f1"], f1, abs_tol=1e-14)
        and math.isfinite(point["loss"])
        and point["loss"] >= 0,
        "Invalid prediction metrics",
    )


def recompute_unit(cfg, unit):
    if cfg["algorithm"] == "central":
        steps = 50
        return None, (0, 0, 0, 0), steps, steps * 64
    seed = cfg["seed"]
    invitations = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 4, unit - 1])))
    availability = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 5, unit - 1])))
    invited = sorted(map(int, invitations.permutation(10)[: cfg["invited"]]))
    draws = availability.random(10)
    responders = [i for i in invited if draws[i] >= cfg["dropout"]]
    dropped = sorted(set(invited) - set(responders))
    model_down, model_up = MODEL_BYTES * len(invited), MODEL_BYTES * len(responders)
    factor = cfg["algorithm"] == "scaffold"
    steps = len(responders) * 5
    return (
        (invited, responders, dropped),
        (model_down, model_up, factor * model_down, factor * model_up),
        steps,
        steps * 64,
    )


def audit_development(root, preflight_path):
    """Recompute the selection from trial outcomes and the predefined candidate roster."""
    preflight = read_json(preflight_path)
    selection = read_json(root / "selection.json")
    expected_seed_set = {101, 102}
    roster, recorded = set(), []
    for phase, size in (("rates", 24), ("effects", 10)):
        folder = root / phase
        plan = read_json(folder / "plan.json")
        require(
            plan["stage"] == "development" and len(plan["runs"]) == size, "Unexpected tuning roster"
        )
        for row in plan["runs"]:
            directory = folder / row["id"]
            manifest = read_json(directory / "manifest.json")
            cfg = row["config"]
            require(
                manifest["config"] == cfg
                and manifest["config_hash"] == row["config_hash"]
                and manifest["execution_hash"] == preflight["execution_hash"]
                and manifest["dataset"] == preflight["dataset"]
                and cfg["seed"] in expected_seed_set,
                "Tuning provenance mismatch",
            )
            unit = (
                cfg["seed"],
                cfg["algorithm"],
                cfg["partition"],
                cfg["local_rate"],
                cfg["mu"],
                cfg["server_rate"],
            )
            require(unit not in roster, "Duplicate development trial")
            roster.add(unit)
            rows = read_events(directory / "events.jsonl")
            metrics = [x for x in rows if x["kind"] == "validation"]
            for point in metrics:
                verify_score(point, 6000)
            if manifest["status"] == "complete":
                verify_complete(directory, row["config_hash"])
                require(metrics[-1]["unit"] == 50, "Missing budget endpoint")
            else:
                require(
                    manifest["status"] == "failed"
                    and cfg["algorithm"] == "scaffold"
                    and manifest["error"].startswith("FloatingPointError:"),
                    "Unexpected tuning failure or interruption",
                )
            recorded.append(
                {
                    "id": row["id"],
                    "config": cfg,
                    "status": manifest["status"],
                    "error": manifest.get("error"),
                    "last_validation": metrics[-1],
                    "completed_units": manifest["totals"]["completed_units"],
                }
            )

    rates = (0.01, 0.03, 0.1)
    shared = selection["shared_rate"]
    expected = set()
    for seed in expected_seed_set:
        for rate in rates:
            expected.update(
                (seed, "fedavg", recipe, rate, 0.0, 1.0) for recipe in ("iid", "dirichlet")
            )
            expected.add((seed, "central", "iid", rate, 0.0, 1.0))
            expected.add((seed, "scaffold", "dirichlet", rate, 0.0, 1.0))
        expected.update((seed, "fedprox", "dirichlet", shared, mu, 1.0) for mu in (0.01, 0.1, 1.0))
        expected.update((seed, "scaffold", "dirichlet", shared, 0.0, rate) for rate in (0.5, 1.5))
    require(roster == expected, "Development candidates differ from the approved grid")

    def select(method, field, candidates, extra=lambda row: True):
        rankings = []
        for value in candidates:
            rows = [
                r
                for r in recorded
                if r["config"]["algorithm"] == method and r["config"][field] == value and extra(r)
            ]
            require(bool(rows), f"Missing development group for {method} {field}={value}")
            if all(row["status"] == "complete" for row in rows):
                rankings.append(
                    (
                        -mean(row["last_validation"]["accuracy"] for row in rows),
                        mean(row["last_validation"]["loss"] for row in rows),
                        value,
                    )
                )
        return min(rankings)[2]

    eligible = [
        rate
        for rate in rates
        if all(
            row["status"] == "complete"
            for row in recorded
            if row["config"]["algorithm"] == "scaffold"
            and row["config"]["local_rate"] == rate
            and row["config"]["server_rate"] == 1.0
        )
    ]
    actual = {
        "shared_rate": select("fedavg", "local_rate", eligible),
        "central_rate": select("central", "local_rate", rates),
        "mu": select("fedprox", "mu", (0.01, 0.1, 1.0)),
        "exploratory_scaffold_rate": select(
            "scaffold",
            "server_rate",
            (0.5, 1.0, 1.5),
            lambda row: row["config"]["local_rate"] == shared,
        ),
    }
    require(
        all(selection[key] == value for key, value in actual.items()),
        "Independent selection mismatch",
    )
    return {
        "verified_trials": len(recorded),
        "statuses": dict(Counter(row["status"] for row in recorded)),
        "eligible_shared_rates": eligible,
        "selected": actual,
        "selection_sha256": sha256_file(root / "selection.json"),
        "trials": recorded,
    }


def verify_partition(directory, manifest, labels, expected):
    cfg = manifest["config"]
    require(manifest["partition_hash"] == expected["hash"], "Partition differs from preflight")
    partition = read_json(directory / "partition.json")
    require(partition == expected, "Partition summary differs from preflight")
    with np.load(directory / "indices.npz", allow_pickle=False) as arrays:
        pools = [arrays[name] for name in ("fit", "validation", "holdout")]
        combined = np.sort(np.concatenate(pools))
        require(
            [len(pool) for pool in pools] == [48_000, 6_000, 6_000]
            and np.array_equal(combined, np.arange(60_000)),
            "Global split overlap or omission",
        )
        for name, whole in (("fit", pools[0]), ("holdout", pools[2])):
            subsets = [arrays[f"{name}_{i}"] for i in range(10)]
            require(
                np.array_equal(np.sort(np.concatenate(subsets)), whole),
                f"Client {name} overlap or omission",
            )
            for i, subset in enumerate(subsets):
                row = partition["clients"][i]
                require(
                    row["client"] == i
                    and row[f"{name}_count"] == len(subset)
                    and row[f"{name}_hash"] == index_hash(subset)
                    and row[f"{name}_label_counts"]
                    == np.bincount(labels[subset], minlength=10).tolist(),
                    f"Client {i} {name} counts, indices or histogram mismatch",
                )
                if cfg["partition"] in {"iid", "fixed_volume"}:
                    require(
                        len(subset) == (4800 if name == "fit" else 600),
                        "Equal-volume quota mismatch",
                    )


def verify_run(directory, manifest):
    cfg = manifest["config"]
    path = directory / "events.jsonl"
    raw = path.read_bytes()
    history = read_events(path)
    validation = {row["unit"]: row for row in history if row["kind"] == "validation"}
    require(tuple(validation) == CHECKPOINTS, "Unexpected validation units")
    counter_names = ("steps", "examples", "payload_bytes", "successful_rounds")
    totals = dict.fromkeys(counter_names, 0)
    saved = {0: totals.copy()}
    for row in (entry for entry in history if entry["kind"] in {"round", "central_block"}):
        unit = row["unit"]
        selection, expected, steps, examples = recompute_unit(cfg, unit)
        fields = (
            "model_downlink_bytes",
            "model_uplink_bytes",
            "control_downlink_bytes",
            "control_uplink_bytes",
        )
        require(
            tuple(row[field] for field in fields) == expected,
            f"Directional payload mismatch at {unit}",
        )
        require(row["steps"] == steps and row["examples"] == examples, f"Work mismatch at {unit}")
        if selection is not None:
            require(
                tuple(row[key] for key in ("invited", "responders", "dropped")) == selection
                and row["uploaded_clients"] == selection[1]
                and row["aggregated"] == bool(selection[1]),
                f"Participation mismatch at {unit}",
            )
            for field, minimum in (("update_dispersion", 2), ("model_displacement", 1)):
                value = row[field]
                require(
                    (
                        value is None
                        if len(selection[1]) < minimum
                        else value is not None and math.isfinite(value) and value >= 0
                    ),
                    f"Invalid {field} at {unit}",
                )
        require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, f"Invalid time at {unit}")
        totals["steps"] += steps
        totals["examples"] += examples
        totals["payload_bytes"] += sum(expected)
        totals["successful_rounds"] += int(selection is not None and bool(selection[1]))
        if unit in CHECKPOINTS:
            saved[unit] = totals.copy()
    require(
        all(manifest["totals"][key] == value for key, value in totals.items())
        and manifest["totals"]["completed_units"] == 50,
        "Independent totals differ",
    )
    max_control_error = 0.0
    for unit, point in validation.items():
        verify_score(point, 6000)
        entry = manifest["checkpoints"][str(unit)]
        state = load_checkpoint(directory / entry["file"], manifest, unit=unit)
        prefix = raw[: state["event_offset"]]
        require(
            hashlib.sha256(prefix).hexdigest() == state["event_prefix_hash"],
            f"Checkpoint history mismatch at {unit}",
        )
        for key, value in saved[unit].items():
            metric = key if key == "successful_rounds" else f"cumulative_{key}"
            require(
                state["totals"][key] == value and point[metric] == value,
                f"Checkpoint work mismatch at {unit} for {key}",
            )
        if unit == 0:
            require(
                hashlib.sha256(state["model"].numpy().tobytes()).hexdigest()
                == manifest["initial_hash"],
                "Initial model hash mismatch",
            )
        if state["control"] is not None:
            reference = torch.stack(state["client_controls"]).double().mean(dim=0)
            observed = state["control"].double()
            error = (observed - reference).abs().max().item()
            max_control_error = max(max_control_error, error)
            require(
                torch.allclose(observed, reference, rtol=1e-5, atol=1e-6),
                f"SCAFFOLD control mean mismatch at {unit}",
            )
            if unit == 0:
                require(
                    all(
                        tensor.count_nonzero().item() == 0
                        for tensor in (*state["client_controls"], state["control"])
                    ),
                    "SCAFFOLD controls did not start at zero",
                )
    return totals, max_control_error


def audit_training(root, preflight_path, data_root):
    preflight = read_json(preflight_path)
    plan = read_json(root / "plan.json")
    verify_primary_plan(plan)
    require(
        plan["template_hash"] == preflight["primary_manifest_hash"],
        "Template changed after preflight",
    )
    environment = read_json(root / "execution.json")
    require(
        environment["execution_hash"] == preflight["execution_hash"]
        and environment["dataset"] == preflight["dataset"],
        "Execution differs from preflight",
    )
    require(
        all(not (data_root / filename).exists() for filename, _ in FASHION_TEST),
        "Official test archives were staged before the training audit",
    )
    data = load_fashion_training(data_root)
    require(data.identity == environment["dataset"], "Training archive fingerprint mismatch")
    labels = data.labels.numpy()
    initial, outcomes, errors = {}, [], []
    for entry in plan["runs"]:
        run_id = entry["id"]
        cfg = entry["config"]
        directory = root / run_id
        path = directory / "manifest.json"
        try:
            manifest = read_json(path)
            require(
                manifest["config_hash"] == entry["config_hash"]
                and manifest["config"] == cfg
                and manifest["execution_hash"] == environment["execution_hash"]
                and manifest["dataset"] == data.identity
                and manifest["git_revision"].startswith(preflight["git"]),
                "Run provenance mismatch",
            )
            outcome = {
                "id": run_id,
                "condition": entry["condition"],
                "algorithm": cfg["algorithm"],
                "seed": cfg["seed"],
                "status": manifest["status"],
                "resume_history": manifest["resume_history"],
                "error": manifest.get("error"),
                "logged_totals": manifest["totals"],
                "manifest_sha256": sha256_file(path),
            }
            outcomes.append(outcome)
            if manifest["status"] != "complete":
                continue
            verify_complete(directory, entry["config_hash"])
            same_seed = initial.setdefault(cfg["seed"], manifest["initial_hash"])
            require(same_seed == manifest["initial_hash"], "Seed initializations differ")
            expected = preflight["partitions"][f"{cfg['seed']}-{cfg['partition']}-{cfg['alpha']}"]
            verify_partition(directory, manifest, labels, expected)
            require(
                manifest["parameter_count"] == 20_490 and manifest["model_bytes"] == MODEL_BYTES,
                "Model parameter inventory mismatch",
            )
            totals, error = verify_run(directory, manifest)
            outcome.update(recomputed=totals, max_control_error=error, checkpoints=len(CHECKPOINTS))
        except Exception as error:
            errors.append({"id": run_id, "error": f"{type(error).__name__}: {error}"})
            if not outcomes or outcomes[-1]["id"] != run_id:
                outcomes.append({"id": run_id, "status": "missing-or-invalid"})
    counts = dict(Counter(row["status"] for row in outcomes))
    return {
        "schema": 1,
        "plan_hash": digest(plan),
        "counts": counts,
        "errors": errors,
        "seal_ready": not errors and counts == {"complete": 100},
        "training_dataset": data.identity,
        "test_archives_present_at_audit": False,
        "manifest_roster_sha256": sha256_file(root / "plan.json"),
        "runs": outcomes,
    }


def verify_clients(summary, expected):
    local = summary["clients"]
    require(
        [c["client"] for c in local] == list(range(10))
        and [c["count"] for c in local] == expected
        and sum(expected) == 6000,
        "Client holdout denominator mismatch",
    )
    for client in local:
        require(
            0 <= client["correct"] <= client["count"]
            and math.isclose(
                client["accuracy"], client["correct"] / client["count"], abs_tol=1e-14
            ),
            "Invalid client accuracy",
        )
    accuracies = [c["accuracy"] for c in local]
    computed = (
        sum(c["correct"] for c in local) / 6000,
        float(np.mean(accuracies)),
        min(accuracies),
        float(np.quantile(accuracies, 0.1, method="linear")),
    )
    require(
        all(
            math.isclose(summary[key], value, abs_tol=1e-14)
            for key, value in zip(
                ("weighted_accuracy", "mean_accuracy", "worst_accuracy", "p10_accuracy"),
                computed,
                strict=True,
            )
        ),
        "Client summary mismatch",
    )


def audit_evaluation(root, frozen_path, evaluation_path):
    frozen = read_json(frozen_path)
    evaluation = read_json(evaluation_path)
    require(
        evaluation["mode"] == "official-test"
        and evaluation["freeze_hash"] == digest(frozen)
        and evaluation["plan_hash"] == frozen["plan_hash"]
        and evaluation["evaluation_dataset"].startswith("fashion-mnist/test:"),
        "Official evaluation provenance mismatch",
    )
    ids = [row["id"] for row in evaluation["runs"]]
    require(
        len(ids) == len(set(ids)) == 100 and set(ids) == set(frozen["runs"]),
        "Replay roster mismatch",
    )
    references = evaluation["pooled_holdout_views"]
    require(
        set(references)
        == {row["id"] for row in evaluation["runs"] if row["config"]["algorithm"] == "central"},
        "Pooled reference roster mismatch",
    )
    for row in evaluation["runs"]:
        directory = root / row["id"]
        manifest = read_json(directory / "manifest.json")
        require(
            row["config"] == manifest["config"]
            and row["partition"] == read_json(directory / "partition.json")
            and row["client_unit"] == 50
            and tuple(point["unit"] for point in row["points"]) == CHECKPOINTS,
            f"Official evaluation selection mismatch for {row['id']}",
        )
        validation = {
            point["unit"]: point
            for point in read_events(directory / "events.jsonl")
            if point["kind"] == "validation"
        }
        for point in row["points"]:
            verify_score(point, 10_000)
            require(
                all(
                    point[key] == validation[point["unit"]][key]
                    for key in (
                        "cumulative_steps",
                        "cumulative_examples",
                        "cumulative_payload_bytes",
                        "successful_rounds",
                        "training_seconds",
                    )
                ),
                "Replay cost-axis mismatch",
            )
        expected = [client["holdout_count"] for client in row["partition"]["clients"]]
        verify_clients(row["clients"], expected)
        if row["id"] in references:
            denominator_by_hash = {
                peer["partition"]["hash"]: [
                    c["holdout_count"] for c in peer["partition"]["clients"]
                ]
                for peer in evaluation["runs"]
                if peer["config"]["seed"] == row["config"]["seed"]
                and peer["config"]["algorithm"] == "fedavg"
            }
            require(
                set(references[row["id"]]) == set(denominator_by_hash), "Pooled partitions mismatch"
            )
            for key, reference in references[row["id"]].items():
                verify_clients(reference, denominator_by_hash[key])
    return {
        "schema": 1,
        "verified_runs": 100,
        "global_checkpoints": 1100,
        "run_specific_client_denominators": 1000,
        "pooled_reference_client_denominators": 10 * sum(map(len, references.values())),
        "evaluation_sha256": sha256_file(evaluation_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/fashion-mnist"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluation:
        if args.frozen is None:
            parser.error("--evaluation requires --frozen")
        result = audit_evaluation(args.root, args.frozen, args.evaluation)
    else:
        if args.preflight is None:
            parser.error("Training audit requires --preflight")
        result = audit_training(args.root, args.preflight, args.data_root)
    write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "runs"}, indent=2))
    if result.get("errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
