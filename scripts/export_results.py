"""Export the public analysis and record the sources for the local benchmark notes."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from fedlab.artifacts import read_events, read_json, write_json
from fedlab.data import sha256_file


def table(destination, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def development_rows(root):
    rows = []
    for phase in ("rates", "effects"):
        folder = root / phase
        if not (folder / "plan.json").is_file():
            continue
        for trial in read_json(folder / "plan.json")["runs"]:
            path = folder / trial["id"]
            if not (path / "manifest.json").is_file():
                rows.append({"phase": phase, "run_id": trial["id"], "status": "pending"})
                continue
            manifest = read_json(path / "manifest.json")
            history = (
                [
                    point
                    for point in read_events(path / "events.jsonl")
                    if point["kind"] == "validation"
                ]
                if (path / "events.jsonl").is_file()
                else []
            )
            cfg = manifest["config"]
            final = history[-1] if history else {}
            rows.append(
                {
                    "phase": phase,
                    "run_id": trial["id"],
                    "condition": trial["condition"],
                    **{
                        k: cfg[k]
                        for k in (
                            "seed",
                            "algorithm",
                            "partition",
                            "alpha",
                            "local_rate",
                            "mu",
                            "server_rate",
                        )
                    },
                    "status": manifest["status"],
                    "error": manifest.get("error"),
                    "completed_units": manifest["totals"]["completed_units"],
                    "last_validation_unit": final.get("unit"),
                    "last_validation_accuracy": final.get("accuracy"),
                    "last_validation_macro_f1": final.get("macro_f1"),
                    "last_validation_loss": final.get("loss"),
                    "optimizer_steps": manifest["totals"]["steps"],
                    "processed_examples": manifest["totals"]["examples"],
                    "simulated_payload_bytes": manifest["totals"]["payload_bytes"],
                    "source": path / "manifest.json",
                }
            )
    return rows


def export_tables(report, directory):
    runs = {(r["condition"], r["algorithm"], r["seed"]): r for r in report["runs"]}
    endpoints, costs, seeds, pairs, budget_pairs, clients, crossings = [], [], [], [], [], [], []
    for group in report["conditions"]:
        condition, algorithm = group["condition"], group["algorithm"]
        base = {
            "condition": condition,
            "algorithm": algorithm,
            "n_seeds": len(group["seeds"]),
            "evaluation_mode": report["mode"],
        }
        metrics = {
            f"{key}_{stat}": group["endpoints"][key][stat]
            for key in group["endpoints"]
            for stat in ("mean", "sd")
        }
        endpoints.append(base | metrics)
        sample = [runs[condition, algorithm, seed] for seed in group["seeds"]]
        cost = base | {
            "target_accuracy": report["target_accuracy"],
            "target_attained_seeds": group["target_reached"],
        }
        for field in (
            "steps",
            "examples",
            "payload_bytes",
            "successful_rounds",
            "training_seconds",
            "completed_units",
        ):
            values = [r["totals"][field] for r in sample]
            cost.update(
                {
                    f"{field}_mean": mean(values),
                    f"{field}_sd": stdev(values) if len(values) > 1 else None,
                }
            )
        costs.append(cost)
    for status in report["statuses"]:
        base = {
            "run_id": status["id"],
            "condition": status["condition"],
            "algorithm": status["algorithm"],
            "seed": status["seed"],
            "status": status["status"],
            "evaluation_mode": report["mode"],
        }
        run = runs.get((status["condition"], status["algorithm"], status["seed"]))
        if run is None:
            seeds.append(base | {"error": status.get("error")})
            crossings.append(base | {"reached": None, "target_accuracy": report["target_accuracy"]})
            continue
        seeds.append(
            base
            | run["score"]
            | {
                "label_tv_mean": run["realized_skew"]["mean_tv"],
                "fit_size_min": run["realized_skew"]["fit_size_range"][0],
                "fit_size_max": run["realized_skew"]["fit_size_range"][1],
                "optimizer_steps": run["totals"]["steps"],
                "processed_examples": run["totals"]["examples"],
                "simulated_payload_bytes": run["totals"]["payload_bytes"],
            }
        )
        crossings.append(base | {"target_accuracy": report["target_accuracy"]} | run["target"])
        if run["clients"]:
            for record, partition in zip(
                run["clients"]["clients"], run["partition"]["clients"], strict=True
            ):
                clients.append(
                    base
                    | record
                    | {
                        "fit_count": partition["fit_count"],
                        "fit_label_counts": json.dumps(partition["fit_label_counts"]),
                        "holdout_label_counts": json.dumps(partition["holdout_label_counts"]),
                    }
                )
    for comparison in report["contrasts"]:
        base = {
            f"{side}_{key}": value
            for side in ("left", "right")
            for key, value in zip(("condition", "algorithm"), comparison[side], strict=True)
        }
        for metric, point in comparison["endpoints"].items():
            pairs.append(
                base
                | {
                    "metric": metric,
                    "n_pairs": point["n"],
                    "mean_difference": point["mean"],
                    "sd_difference": point["sd"],
                    "ci95_lower": (point["ci95"] or [None, None])[0],
                    "ci95_upper": (point["ci95"] or [None, None])[1],
                    "seed_differences": json.dumps(point["differences"], sort_keys=True),
                }
            )
        for domain, points in comparison["cost_curves"].items():
            if points:
                budget_pairs.append(base | {"domain": domain} | points[-1])
    for comparison in report["compute_matched_to_pooled"]:
        for domain, points in comparison["curves"].items():
            if points:
                budget_pairs.append(
                    {
                        "left_condition": comparison["condition"],
                        "left_algorithm": comparison["algorithm"],
                        "right_condition": "pooled",
                        "right_algorithm": "central",
                        "domain": domain,
                    }
                    | points[-1]
                )
    sources = {
        "global-performance": endpoints,
        "seed-level": seeds,
        "paired-differences": pairs,
        "communication-computation": costs,
        "matched-budget-differences": budget_pairs,
        "client-level": clients,
        "target-crossings": crossings,
        "fixed-volume": [r for r in endpoints if r["condition"] in {"iid-full", "fixed01-full"}],
        "availability": [
            r
            | next(
                cost
                for cost in costs
                if (cost["condition"], cost["algorithm"]) == (r["condition"], r["algorithm"])
            )
            for r in endpoints
            if r["condition"] in {"dir05-full", "dir05-partial", "dir05-dropout"}
        ],
    }
    if not clients:
        sources["client-level"] = [
            {"evaluation_mode": report["mode"], "reason": "Client holdouts remain sealed"}
        ]
    for label, rows in sources.items():
        table(directory / f"{label}.csv", rows)


def inventory(report, audit, trials, analysis_path, audit_path, tests_path, tests, directory):
    completed = [
        row for row in audit["runs"] if row["status"] == "complete" and "recomputed" in row
    ]
    benchmark_rows = []

    def add(metric, value, source, definition, condition="Approved primary matrix", caveat=None):
        benchmark_rows.append(
            {
                "metric": metric,
                "value": value,
                "source": str(source),
                "definition": definition,
                "condition": condition,
                "caveat": caveat,
            }
        )

    add(
        "completed_primary_runs",
        len(completed),
        audit_path,
        "Count of completed, independently audited runs",
    )
    breakdown = dict(Counter(row["status"] for row in trials))
    add(
        "development_trial_statuses",
        breakdown,
        directory / "development-trials.csv",
        "Status count for each candidate and development seed",
        "34-trial validation selection",
        "Numerically failed trials are retained separately from completed trials",
    )
    add(
        "research_seeds",
        sorted({row["seed"] for row in completed}),
        audit_path,
        "Distinct paired seed IDs among audited completed runs",
        caveat="Seeds are the independent replicates",
    )
    methods = sorted({row["algorithm"] for row in completed})
    add(
        "verified_training_configurations",
        methods,
        audit_path,
        "Named methods and aggregation variants with audited real-data runs",
        caveat="Uniform FedAvg is an aggregation variant",
    )
    add(
        "model_parameters", 20_490, audit_path, "Trainable float32 CNN scalars in each verified run"
    )
    for key, name, definition in (
        ("steps", "optimizer_steps", "Executed local or pooled optimizer updates"),
        ("examples", "processed_examples", "Training examples processed, counting repeated draws"),
        ("payload_bytes", "simulated_payload_bytes", "Unicast model and control tensor bytes"),
    ):
        add(
            name,
            sum(row["recomputed"][key] for row in completed),
            audit_path,
            definition,
            caveat="Totals cover completed study runs; payload is simulated"
            if key == "payload_bytes"
            else "Totals cover completed study runs",
        )
    if tests and tests_path:
        add(
            "automated_tests_passed",
            tests,
            tests_path,
            "Pass count in the post-experiment Pytest log",
            condition="Locked Windows CPU verification",
        )
    for comparison in report["contrasts"]:
        point = comparison["endpoints"].get("accuracy", {})
        if point.get("n", 0) < 2:
            continue
        label = f"{' / '.join(comparison['left'])} minus {' / '.join(comparison['right'])}"
        add(
            "paired_accuracy_difference_pp",
            {
                "mean_pp": point["mean"] * 100,
                "ci95_pp": [value * 100 for value in point["ci95"]],
                "pairs": point["n"],
            },
            analysis_path,
            "Mean paired endpoint accuracy difference in percentage points",
            label,
            f"{report['mode']}; descriptive interval",
        )
    for row in report["runs"]:
        if row["target"]["reached"]:
            add(
                "observed_target_crossing",
                row["target"],
                directory / "target-crossings.csv",
                "First recorded checkpoint at or above 80% accuracy, with its realized costs",
                row["id"],
                f"{report['mode']}; checkpoint resolution only",
            )
    return {
        "schema": 1,
        "mode": report["mode"],
        "audit_sha256": sha256_file(audit_path),
        "analysis_sha256": sha256_file(analysis_path),
        "benchmarks": benchmark_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tests-log", type=Path)
    parser.add_argument("--tests-passed", type=int)
    args = parser.parse_args()
    report = read_json(args.analysis)
    audit = read_json(args.audit)
    args.output.mkdir(parents=True, exist_ok=True)
    export_tables(report, args.output)
    trials = development_rows(args.development)
    table(args.output / "development-trials.csv", trials)
    result = inventory(
        report,
        audit,
        trials,
        args.analysis,
        args.audit,
        args.tests_log,
        args.tests_passed,
        args.output,
    )
    write_json(args.output / "benchmark-inventory.json", result)
    print(f"Exported 10 tables and {len(result['benchmarks'])} source-linked inventory entries")


if __name__ == "__main__":
    main()
