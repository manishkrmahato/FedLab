"""Seed-level summaries and cost-domain comparisons on recorded checkpoints."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from .artifacts import digest, read_events, read_json, verify_complete, write_json
from .study import run_status

TARGET_ACCURACY = 0.80
DOMAINS = (
    "unit",
    "successful_rounds",
    "cumulative_steps",
    "cumulative_examples",
    "cumulative_payload_bytes",
    "training_seconds",
)
ENDPOINTS = (
    "accuracy",
    "loss",
    "macro_f1",
    "worst_accuracy",
    "p10_accuracy",
    "weighted_accuracy",
    "mean_accuracy",
    "update_dispersion",
    "model_displacement",
    "training_seconds",
    "wall_seconds",
    "mean_accuracy_decline",
)


def summary(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "sd": stdev(values) if len(values) > 1 else None,
    }


def paired(left: dict[int, float], right: dict[int, float]) -> dict:
    differences = {seed: left[seed] - right[seed] for seed in sorted(left.keys() & right.keys())}
    result = summary(list(differences.values()))
    interval = None
    if result["n"] >= 2:
        half = t.ppf(0.975, result["n"] - 1) * result["sd"] / np.sqrt(result["n"])
        interval = [result["mean"] - float(half), result["mean"] + float(half)]
    return {**result, "differences": differences, "ci95": interval}


def first_crossing(points: list[dict], target: float = TARGET_ACCURACY) -> dict:
    for point in points:
        if point["accuracy"] >= target:
            return {"reached": True, **{key: point[key] for key in DOMAINS}}
    return {"reached": False, "last_observed_unit": points[-1]["unit"]}


def realized_label_skew(partition: dict) -> dict:
    counts = np.array([row["fit_label_counts"] for row in partition["clients"]])
    pooled = counts.sum(axis=0) / counts.sum()
    per_client = (
        0.5 * np.abs(counts / counts.sum(axis=1, keepdims=True) - pooled).sum(axis=1)
    ).tolist()
    sizes = counts.sum(axis=1)
    return {
        "client_tv": per_client,
        "mean_tv": mean(per_client),
        "fit_size_range": [int(sizes.min()), int(sizes.max())],
    }


def curves(runs: list[dict], domain: str) -> list[dict]:
    """Common observation support and last available checkpoint at each budget."""
    if not runs:
        return []
    points = [run["points"] for run in runs]
    lower = max(row[0][domain] for row in points)
    upper = min(row[-1][domain] for row in points)
    grid = sorted(
        {point[domain] for row in points for point in row if lower <= point[domain] <= upper}
    )
    return [
        {
            "budget": budget,
            **summary(
                [
                    next(point["accuracy"] for point in reversed(row) if point[domain] <= budget)
                    for row in points
                ]
            ),
        }
        for budget in grid
    ]


def paired_cost_curve(left: list[dict], right: list[dict], domain: str) -> list[dict]:
    a, b = ({run["seed"]: run["points"] for run in side} for side in (left, right))
    shared = sorted(a.keys() & b.keys())
    if not shared:
        return []
    histories = [side[seed] for side in (a, b) for seed in shared]
    lower = max(history[0][domain] for history in histories)
    upper = min(history[-1][domain] for history in histories)
    budgets = sorted(
        {p[domain] for history in histories for p in history if lower <= p[domain] <= upper}
    )
    results = []
    for budget in budgets:
        values = [
            {
                seed: next(p["accuracy"] for p in reversed(side[seed]) if p[domain] <= budget)
                for seed in shared
            }
            for side in (a, b)
        ]
        results.append({"budget": budget, **paired(*values)})
    return results


def analyze(root: Path, output: Path, evaluation: Path | None = None) -> dict:
    plan = read_json(root / "plan.json")
    units = {
        (row["condition"], row["config"]["algorithm"], row["config"]["seed"])
        for row in plan["runs"]
    }
    if len(units) != len(plan["runs"]):
        raise ValueError(
            "Distinct settings require separate condition IDs to preserve seed-level inference"
        )
    evaluation_data = None if evaluation is None else read_json(evaluation)
    if evaluation_data is not None and evaluation_data["plan_hash"] != digest(plan):
        raise ValueError("Evaluation results do not match the analyzed run plan")
    evaluation_rows = (
        {} if evaluation_data is None else {row["id"]: row for row in evaluation_data["runs"]}
    )
    if evaluation_data is not None and set(evaluation_rows) != {row["id"] for row in plan["runs"]}:
        raise ValueError("Evaluation file must cover the frozen plan")
    statuses, complete = [], []
    for row in plan["runs"]:
        directory = root / row["id"]
        status = run_status(root, row)
        statuses.append(
            {
                "id": row["id"],
                "condition": row["condition"],
                "seed": row["config"]["seed"],
                "algorithm": row["config"]["algorithm"],
                "status": status,
            }
        )
        if status != "complete":
            if (directory / "manifest.json").is_file():
                statuses[-1]["error"] = read_json(directory / "manifest.json").get("error")
            continue
        manifest = verify_complete(directory, row["config_hash"])
        events = read_events(directory / "events.jsonl")
        raw = [event for event in events if event["kind"] in ("round", "central_block")]
        eval_row = evaluation_rows.get(row["id"])
        points = (
            [event for event in events if event["kind"] == "validation"]
            if eval_row is None
            else eval_row["points"]
        )
        clients = None if eval_row is None else eval_row["clients"]
        score = {key: points[-1][key] for key in ("accuracy", "loss", "macro_f1")}
        score["mean_accuracy_decline"] = mean(
            max(0.0, a["accuracy"] - b["accuracy"])
            for a, b in zip(points[:-1], points[1:], strict=True)
        )
        score.update(
            {
                key: clients[key] if clients else None
                for key in ("worst_accuracy", "p10_accuracy", "weighted_accuracy", "mean_accuracy")
            }
        )
        for name in ("update_dispersion", "model_displacement"):
            valid = [event[name] for event in raw if event.get(name) is not None]
            score[name] = mean(valid) if valid else None
            score[f"{name}_units"] = len(valid)
        score.update(
            training_seconds=manifest["totals"]["training_seconds"],
            wall_seconds=manifest.get("attempt_wall_seconds", manifest["wall_seconds"]),
        )
        partition = read_json(directory / "partition.json")
        run = {
            "id": row["id"],
            "condition": row["condition"],
            "seed": row["config"]["seed"],
            "algorithm": row["config"]["algorithm"],
            "points": points,
            "clients": clients,
            "score": score,
            "partition": partition,
            "realized_skew": realized_label_skew(partition),
            "target": first_crossing(points),
            "totals": manifest["totals"],
            "updates": [
                {
                    "unit": event["unit"],
                    **{key: event.get(key) for key in ("update_dispersion", "model_displacement")},
                }
                for event in raw
            ],
        }
        complete.append(run)
    mode = "provisional-validation" if evaluation_data is None else evaluation_data["mode"]
    report = summarize_observations(complete, statuses, mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


def summarize_observations(complete: list[dict], statuses: list[dict], mode: str) -> dict:
    """Rebuild group statistics from checkpoint and seed observations."""
    groups = defaultdict(list)
    for run in complete:
        groups[(run["condition"], run["algorithm"])].append(run)
    aggregates = []
    for (condition, algorithm), runs in sorted(groups.items()):
        selected_domains = (
            DOMAINS
            if algorithm != "central"
            else ("cumulative_steps", "cumulative_examples", "training_seconds")
        )
        aggregates.append(
            {
                "condition": condition,
                "algorithm": algorithm,
                "seeds": [run["seed"] for run in runs],
                "endpoints": {
                    key: summary(
                        [run["score"][key] for run in runs if run["score"][key] is not None]
                    )
                    for key in ENDPOINTS
                },
                "curves": {name: curves(runs, name) for name in selected_domains},
                "target_reached": sum(run["target"]["reached"] for run in runs),
            }
        )
    pairs = [
        ((condition, first), (condition, second))
        for condition in ("iid-full", "dir01-full", "dir05-full", "fixed01-full")
        for first, second in (
            ("fedprox", "fedavg"),
            ("scaffold", "uniform_fedavg" if condition == "dir01-full" else "fedavg"),
        )
        if not (condition == "dir05-full" and first == "scaffold")
    ]
    pairs += [
        ((condition, method), (reference, method))
        for condition, reference in (
            ("dir01-full", "iid-full"),
            ("fixed01-full", "iid-full"),
            ("dir05-partial", "dir05-full"),
            ("dir05-dropout", "dir05-partial"),
        )
        for method in ("fedavg", "fedprox", "scaffold")
    ]
    contrasts = []
    for left, right in pairs:
        if left not in groups or right not in groups:
            continue
        effects = {}
        for key in ENDPOINTS:
            a, b = (
                {
                    run["seed"]: run["score"][key]
                    for run in groups[side]
                    if run["score"][key] is not None
                }
                for side in (left, right)
            )
            if a and b:
                effects[key] = paired(a, b)
        contrasts.append({"left": left, "right": right, "endpoints": effects})
        contrasts[-1]["cost_curves"] = {
            domain: paired_cost_curve(groups[left], groups[right], domain)
            for domain in DOMAINS
            if domain != "training_seconds"
        }
    pooled = []
    if ("pooled", "central") in groups:
        for (condition, method), runs in sorted(groups.items()):
            if method == "central":
                continue
            pooled.append(
                {
                    "condition": condition,
                    "algorithm": method,
                    "curves": {
                        domain: paired_cost_curve(runs, groups[("pooled", "central")], domain)
                        for domain in ("cumulative_steps", "cumulative_examples")
                    },
                }
            )
    return {
        "schema": 1,
        "mode": mode,
        "target_accuracy": TARGET_ACCURACY,
        "statuses": statuses,
        "runs": complete,
        "conditions": aggregates,
        "contrasts": contrasts,
        "compute_matched_to_pooled": pooled,
    }
