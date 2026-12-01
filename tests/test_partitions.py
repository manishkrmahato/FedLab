from dataclasses import replace

import numpy as np
import pytest

from fedlab.config import RunConfig, load_config
from fedlab.partition import partition_clients, stratified_pools


@pytest.mark.parametrize("recipe", ["iid", "dirichlet", "fixed_volume"])
def test_partition_integrity_and_reproducibility(labels, recipe):
    pools = stratified_pools(labels, (24, 6, 6), 11)
    assert np.array_equal(
        np.sort(np.r_[pools.fit, pools.validation, pools.holdout]), np.arange(len(labels))
    )
    assert tuple(np.bincount(labels[pools.validation])) == (6,) * 10

    def build(seed):
        return partition_clients(
            labels, pools, clients=5, recipe=recipe, seed=seed, alpha=0.5, min_fit=8, min_holdout=3
        )

    partition = build(31)
    assert partition.fingerprint == build(31).fingerprint
    assert partition.fingerprint != build(32).fingerprint
    for assigned, pool, minimum in [
        (partition.fit, pools.fit, 8),
        (partition.holdout, pools.holdout, 3),
    ]:
        assert np.array_equal(np.sort(np.concatenate(assigned)), pool)
        assert min(map(len, assigned)) >= minimum
    assert (
        np.intersect1d(np.concatenate(partition.fit), np.concatenate(partition.holdout)).size == 0
    )
    manifest = partition.manifest(labels)
    assert manifest["hash"] == partition.fingerprint and manifest["attempt"] >= 1
    assert sum(client["fit_count"] for client in manifest["clients"]) == 240
    if recipe == "iid":
        assert all(4 <= count <= 5 for p in partition.fit for count in np.bincount(labels[p]))
        assert all(1 <= count <= 2 for p in partition.holdout for count in np.bincount(labels[p]))
    elif recipe == "fixed_volume":
        assert [len(p) for p in partition.fit] == [48] * 5
        assert [len(p) for p in partition.holdout] == [12] * 5
        assert any(max(row["fit_label_counts"]) > 5 for row in manifest["clients"])
        assert [row["fit_label_counts"] for row in manifest["clients"]] != [
            row["fit_label_counts"] for row in build(32).manifest(labels)["clients"]
        ]


def test_partition_rejects_capacity_and_exhausted_attempts(labels):
    pools = stratified_pools(labels, (24, 6, 6), 11)
    with pytest.raises(ValueError, match="not divisible"):
        partition_clients(
            labels, pools, clients=7, recipe="fixed_volume", seed=5, min_fit=8, min_holdout=3
        )
    with pytest.raises(ValueError, match="cannot supply"):
        partition_clients(labels, pools, clients=5, recipe="iid", seed=5, min_fit=49, min_holdout=3)
    with pytest.raises(ValueError, match="after 1 attempts"):
        partition_clients(
            labels,
            pools,
            clients=5,
            recipe="dirichlet",
            seed=5,
            min_fit=48,
            min_holdout=12,
            max_attempts=1,
        )
    with pytest.raises(ValueError, match="positive"):
        partition_clients(
            labels, pools, clients=5, recipe="dirichlet", seed=5, alpha=0, min_fit=8, min_holdout=3
        )


def test_config_accepts_labeled_sensitivity_and_rejects_invalid_budget(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('algorithm = "scaffold"\nserver_rate = 0.5\n', encoding="utf-8")
    cfg = load_config(path, ["local_rate=0.03"])
    assert (cfg.algorithm, cfg.server_rate, cfg.local_rate) == ("scaffold", 0.5, 0.03)
    with pytest.raises(ValueError, match="Only SCAFFOLD"):
        replace(cfg, algorithm="fedavg")
    with pytest.raises(ValueError, match="nonzero mu"):
        replace(RunConfig(), mu=0.5)
    with pytest.raises(ValueError, match="exactly one"):
        replace(cfg, local_epochs=1)
    with pytest.raises(ValueError, match="dropout"):
        replace(cfg, dropout=1.25)
