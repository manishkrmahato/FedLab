"""Trace matched training across CPU thread settings in fresh processes."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_pre_hook

from fedlab import simulation
from fedlab.config import RunConfig
from fedlab.data import load_fashion_training
from fedlab.metrics import evaluate
from fedlab.models import fashion_cnn, load_parameters, parameters
from fedlab.partition import generator, partition_clients, stratified_pools
from fedlab.runtime import configure_cpu
from fedlab.training import batches


def probe(path, threads, algorithm, rounds, mkldnn):
    configure_cpu(threads)
    torch.backends.mkldnn.enabled = mkldnn
    cfg = replace(
        RunConfig(),
        algorithm=algorithm,
        threads=threads,
        rounds=rounds,
        mu=0.1 if algorithm == "fedprox" else 0.0,
    )
    data = load_fashion_training(Path("data/fashion-mnist"))
    labels = data.labels.numpy()
    pools = stratified_pools(labels, (4800, 600, 600), cfg.split_seed)
    split = partition_clients(labels, pools, clients=10, recipe="dirichlet", seed=cfg.seed)
    model = fashion_cnn(cfg.seed)
    initial = parameters(model)
    state = simulation.ServerState(initial)
    if algorithm == "scaffold":
        zero = torch.zeros_like(initial)
        state = simulation.ServerState(initial, zero, tuple(zero.clone() for _ in range(10)))
    first_indices = next(batches(split.fit[0], generator(cfg.seed, 6, 0, 0), 64, steps=1))
    images, targets = data.batch(first_indices)
    double = fashion_cnn(cfg.seed).double()
    precise = F.cross_entropy(double(images.double()), targets)
    precise.backward()
    trace = {
        "initial": initial,
        "double_gradient": torch.cat([p.grad.flatten() for p in double.parameters()]),
        "double_loss": precise.item(),
    }
    reports = []
    batch_digest = sha256()
    loss = F.cross_entropy
    original = simulation.batches
    steps = 0

    def track_batches(*args, **kwargs):
        for indices in original(*args, **kwargs):
            batch_digest.update(np.asarray(indices, dtype="<i8").tobytes())
            yield indices

    def track_loss(logits, labels, *args, **kwargs):
        result = loss(logits, labels, *args, **kwargs)
        if steps < 5:
            trace[f"logits_{steps}"] = logits.detach().clone()
            trace[f"loss_{steps}"] = result.item()
        return result

    def trace_step(optimizer, _args, _kwargs):
        nonlocal steps
        if steps < 5:
            trace[f"before_{steps}"] = parameters(model)
            trace[f"gradient_{steps}"] = torch.cat(
                [p.grad.detach().flatten() for p in optimizer.param_groups[0]["params"]]
            )
        steps += 1

    def trace_updates(state, updates, **kwargs):
        if len(reports) == 0:
            trace["first_local_delta"] = updates[0].model_delta
            trace["first_control_delta"] = updates[0].control_delta
        return original_aggregate(state, updates, **kwargs)

    original_aggregate = simulation.aggregate
    hook = register_optimizer_step_pre_hook(trace_step)
    try:
        for index in range(rounds):
            event = {}
            with (
                patch.object(simulation, "batches", track_batches),
                patch.object(simulation, "aggregate", trace_updates),
                patch.object(F, "cross_entropy", track_loss),
            ):
                state = simulation.execute_round(cfg, state, model, data, split.fit, index, event)
            trace[f"model_{index + 1}"] = state.model
            trace[f"control_{index + 1}"] = state.control
            trace[f"clients_{index + 1}"] = state.client_controls
            if (index + 1) in {1, 2, 5, 10, rounds}:
                load_parameters(model, state.model)
                score = evaluate(model, data, pools.validation)
                event.update(accuracy=score.accuracy, loss=score.loss)
            reports.append(event)
    finally:
        hook.remove()
    torch.save(trace, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "partition_hash": split.fingerprint,
                "batch_hash": batch_digest.hexdigest(),
                "validation_hash": sha256(pools.validation.astype("<i8").tobytes()).hexdigest(),
                "data": data.identity,
                "configuration": torch.__config__.parallel_info(),
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "mkldnn": mkldnn,
                "rounds": reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def compare(path, first, second):
    a, b = [torch.load(path / f"{name}.pt", weights_only=True) for name in (first, second)]
    x, y = [json.loads((path / f"{name}.json").read_text()) for name in (first, second)]
    for key in ("partition_hash", "batch_hash", "validation_hash", "data", "deterministic"):
        assert x[key] == y[key], key
    for r1, r2 in zip(x["rounds"], y["rounds"], strict=True):
        for key in ("invited", "responders", "dropped", "steps"):
            assert r1[key] == r2[key], key
    assert {k: v for k, v in x["config"].items() if k != "threads"} == {
        k: v for k, v in y["config"].items() if k != "threads"
    }
    differences = {}
    for key in a:
        if isinstance(a[key], torch.Tensor):
            differences[key] = (a[key] - b[key]).abs().max().item()
        elif isinstance(a[key], tuple) and a[key]:
            differences[key] = max(
                (u - v).abs().max().item() for u, v in zip(a[key], b[key], strict=True)
            )
        elif isinstance(a[key], float):
            differences[key] = abs(a[key] - b[key])
    return {
        "pair": [first, second],
        "max_abs": differences,
        "first_gradient_vs_double": [
            (v["gradient_0"].double() - v["double_gradient"]).abs().max().item() for v in (a, b)
        ],
        "validation": [
            [
                (i + 1, r["accuracy"], r["loss"])
                for i, r in enumerate(m["rounds"])
                if "accuracy" in r
            ]
            for m in (x, y)
        ],
    }


def followup(path: Path) -> None:
    data = load_fashion_training(Path("data/fashion-mnist"))
    cfg = replace(RunConfig(), algorithm="scaffold", threads=8)
    labels = data.labels.numpy()
    pools = stratified_pools(labels, (4800, 600, 600), cfg.split_seed)
    split = partition_clients(labels, pools, clients=10, recipe="dirichlet", seed=cfg.seed)
    traced = {
        threads: torch.load(path / f"scaffold-{threads}-1.pt", weights_only=True)
        for threads in (4, 8)
    }
    model = fashion_cnn(cfg.seed)
    crossed = []
    for threads in (4, 8):
        configure_cpu(threads)
        for training, trace in traced.items():
            load_parameters(model, trace["model_12"])
            result = evaluate(model, data, pools.validation)
            crossed.append(
                {
                    "training_threads": training,
                    "evaluation_threads": threads,
                    "accuracy": result.accuracy,
                    "loss": result.loss,
                }
            )
    configure_cpu(8)
    continuations = {}
    for threads, trace in traced.items():
        state = simulation.ServerState(trace["model_1"], trace["control_1"], trace["clients_1"])
        for index in range(1, 12):
            state = simulation.execute_round(cfg, state, model, data, split.fit, index, {})
        load_parameters(model, state.model)
        score = evaluate(model, data, pools.validation)
        continuations[threads] = {
            "accuracy": score.accuracy,
            "loss": score.loss,
            "max_delta_from_8t_trace": (state.model - traced[8]["model_12"]).abs().max().item(),
        }
    assert continuations[8]["max_delta_from_8t_trace"] == 0
    output = {"crossed_evaluation": crossed, "round_1_state_transplant_to_8t": continuations}
    (path / "followup.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", nargs=4)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if args.followup:
        followup(args.output)
        return
    if args.case:
        threads, algorithm, rounds, backend = args.case
        probe(args.output, int(threads), algorithm, int(rounds), backend == "on")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [(f"scaffold-{t}-{r}", t, "scaffold", 12, "on") for t in (4, 8) for r in (1, 2)]
    cases += [(f"{a}-{t}", t, a, 12, "on") for a in ("fedavg", "fedprox") for t in (4, 8)]
    cases += [(f"scaffold-native-{t}", t, "scaffold", 1, "off") for t in (4, 8)]
    for name, threads, algorithm, rounds, backend in cases:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.diagnose",
                str(args.output / name),
                "--case",
                str(threads),
                algorithm,
                str(rounds),
                backend,
            ],
            check=True,
        )
        print(name, flush=True)
    pairs = [
        ("scaffold-4-1", "scaffold-4-2"),
        ("scaffold-8-1", "scaffold-8-2"),
        ("scaffold-4-1", "scaffold-8-1"),
        ("fedavg-4", "fedavg-8"),
        ("fedprox-4", "fedprox-8"),
        ("scaffold-native-4", "scaffold-native-8"),
    ]
    (args.output / "comparison.json").write_text(
        json.dumps([compare(args.output, a, b) for a, b in pairs], indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
