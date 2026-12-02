"""Record the inputs and environment before training so the study audit can verify them."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path
from shutil import disk_usage

import numpy as np
import torch

from fedlab.artifacts import digest, read_json, write_json
from fedlab.data import FASHION_TEST, load_fashion_training
from fedlab.experiment import execution_info
from fedlab.partition import partition_clients, stratified_pools
from fedlab.runtime import configure_cpu, memory_snapshot
from fedlab.study import DEVELOPMENT_SEEDS, PRIMARY_SEEDS, primary_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/fashion-mnist"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if any((args.data_root / name).exists() for name, _ in FASHION_TEST):
        raise ValueError("Stage official test archives only after the training audit and seal")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = read_json(Path("configs/primary.json"))
    if (
        plan != primary_plan()
        or len(plan["runs"]) != 100
        or set(PRIMARY_SEEDS) & set(DEVELOPMENT_SEEDS)
    ):
        raise ValueError("Unexpected primary roster or overlapping seed sets")
    configure_cpu(8)
    runtime = execution_info()
    if (
        torch.version.cuda is not None
        or torch.get_default_dtype() != torch.float32
        or torch.get_num_threads() != 8
        or torch.get_num_interop_threads() != 1
        or not torch.backends.mkldnn.enabled
        or not torch.are_deterministic_algorithms_enabled()
    ):
        raise ValueError("Execution differs from the frozen CPU configuration")
    data = load_fashion_training(args.data_root)
    labels = data.labels.numpy()
    pools = stratified_pools(labels, (4800, 600, 600), 20261201)
    if not np.array_equal(
        np.sort(np.r_[pools.fit, pools.validation, pools.holdout]), np.arange(60000)
    ):
        raise ValueError("Global data pools overlap or omit samples")
    partitions = {}
    for seed in PRIMARY_SEEDS:
        for recipe, alpha in (
            ("iid", 0.5),
            ("dirichlet", 0.1),
            ("dirichlet", 0.5),
            ("fixed_volume", 0.1),
        ):
            part = partition_clients(
                labels, pools, clients=10, recipe=recipe, seed=seed, alpha=alpha
            )
            for subsets, total, quota in (
                (part.fit, pools.fit, 4800),
                (part.holdout, pools.holdout, 600),
            ):
                if not np.array_equal(np.sort(np.concatenate(subsets)), total):
                    raise ValueError("Client allocation overlaps or omits examples")
                if recipe in ("iid", "fixed_volume") and any(
                    len(indices) != quota for indices in subsets
                ):
                    raise ValueError("Equal-volume allocation differs from its fixed quota")
            partitions[f"{seed}-{recipe}-{alpha}"] = part.manifest(labels)
    record = {
        "git": revision,
        "dataset": data.identity,
        "official_test_archives_present": False,
        "runtime": runtime,
        "execution_hash": digest(runtime),
        "primary_manifest_hash": digest(plan),
        "development_seeds": DEVELOPMENT_SEEDS,
        "primary_seeds": PRIMARY_SEEDS,
        "condition_counts": Counter(row["condition"] for row in plan["runs"]),
        "memory": memory_snapshot(),
        "free_workspace_bytes": disk_usage(".").free,
        "partitions": partitions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, record)
    print("Recorded the 100-run roster, sealed test status and 20 verified partitions")


if __name__ == "__main__":
    main()
