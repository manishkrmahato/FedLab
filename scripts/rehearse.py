"""Exercise the complete study workflow on a labeled synthetic fixture."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from fedlab.analysis import analyze
from fedlab.artifacts import load_checkpoint, read_json, write_json
from fedlab.config import RunConfig
from fedlab.data import Examples
from fedlab.experiment import run_experiment
from fedlab.figures import plot_report
from fedlab.final_evaluation import freeze, replay
from fedlab.study import entry, execute, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    labels = torch.arange(10).repeat_interleave(24)
    images = torch.randint(
        0, 80, (len(labels), 28, 28), dtype=torch.uint8, generator=torch.Generator().manual_seed(71)
    )
    for i, label in enumerate(labels):
        images[i, 4:24, 2 * int(label) : 2 * int(label) + 5] += 160
    data = Examples(images, labels, "synthetic-rehearsal-v1")
    config = RunConfig(
        algorithm="scaffold",
        partition="dirichlet",
        clients=2,
        invited=2,
        rounds=4,
        local_steps=2,
        batch_size=8,
        local_rate=0.03,
        threads=8,
        fit_per_class=16,
        validation_per_class=4,
        holdout_per_class=4,
        min_fit=4,
        min_holdout=3,
        evaluate_every=2,
    )
    conditions = (
        ("dir05-dropout", "scaffold", "dirichlet", 0.5, 1, 0.25),
        ("iid-full", "fedavg", "iid", 0.5, 2, 0.0),
        ("dir01-full", "scaffold", "dirichlet", 0.1, 2, 0.0),
        ("dir01-full", "uniform_fedavg", "dirichlet", 0.1, 2, 0.0),
        ("dir05-full", "scaffold", "dirichlet", 0.5, 2, 0.0),
        ("dir05-partial", "scaffold", "dirichlet", 0.5, 1, 0.0),
        ("fixed01-full", "fedavg", "fixed_volume", 0.1, 2, 0.0),
        ("pooled", "central", "iid", 0.5, 2, 0.0),
    )
    template = {
        "schema": 1,
        "stage": "rehearsal",
        "runs": [
            entry(
                name,
                replace(
                    config,
                    algorithm=method,
                    seed=seed,
                    partition=split,
                    alpha=alpha,
                    invited=invited,
                    dropout=dropout,
                ),
            )
            for name, method, split, alpha, invited, dropout in conditions
            for seed in (31, 32)
        ],
    }
    write_json(root / "rehearsal-manifest.json", template)
    plan = resolve(template)
    training = root / "training"
    try:
        execute(plan, training, data=data, stop_after=3)
    except KeyboardInterrupt:
        print("Rehearsal interrupted after unit 3", flush=True)
    else:
        raise AssertionError("Rehearsal did not interrupt")
    execute(plan, training, data=data, resume=True)
    execute(plan, training, data=data, resume=True)
    row = plan["runs"][0]
    resumed = training / row["id"]
    reference = root / "uninterrupted"
    run_experiment(RunConfig(**row["config"]), reference, data=data)
    a, b = [
        load_checkpoint(path / "checkpoint-0004.pt", read_json(path / "manifest.json"), unit=4)
        for path in (resumed, reference)
    ]
    assert all(torch.equal(a[key], b[key]) for key in ("model", "control"))
    assert all(
        torch.equal(x, y) for x, y in zip(a["client_controls"], b["client_controls"], strict=True)
    )
    try:
        freeze(training, root / "forbidden.json")
    except ValueError:
        print("Official evaluation correctly rejected fixture runs", flush=True)
    else:
        raise AssertionError("Fixture runs cannot open the official test stage")
    frozen = root / "frozen-fixture.json"
    evaluation = root / "evaluation.json"
    freeze(training, frozen, fixture=True)
    replay(training, frozen, evaluation, data_root=root, fixture_data=data)
    result = analyze(training, root / "analysis.json", evaluation)
    files = plot_report(root / "analysis.json", root / "figures")
    assert len(files) == 16 and len(result["runs"]) == 16
    print("Verified exact recovery, fixture evaluation, 16 runs and 16 figure files")


if __name__ == "__main__":
    main()
