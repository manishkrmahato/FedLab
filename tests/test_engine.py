import json
from dataclasses import replace
from math import log
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from fedlab.config import RunConfig
from fedlab.data import FASHION_TRAIN, load_fashion_training
from fedlab.experiment import run_experiment
from fedlab.metrics import evaluate, evaluate_clients, macro_f1, update_proxies
from fedlab.models import fashion_cnn, load_parameters, parameters
from fedlab.partition import partition_clients, stratified_pools
from fedlab.simulation import Participation, participation, payload


@pytest.fixture
def cfg():
    return RunConfig(
        partition="iid",
        clients=2,
        invited=2,
        rounds=2,
        batch_size=4,
        local_steps=1,
        fit_per_class=24,
        validation_per_class=6,
        holdout_per_class=6,
        min_fit=8,
        min_holdout=3,
        evaluate_every=1,
        threads=1,
    )


def events(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]


def test_model_shape_parameters_and_initialization():
    state = torch.random.get_rng_state()
    model = fashion_cnn(8)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert model(torch.zeros((3, 1, 28, 28))).shape == (3, 10)
    vector = parameters(model)
    assert (vector.numel(), vector.numel() * vector.element_size()) == (20_490, 81_960)
    assert not list(model.buffers())
    assert torch.equal(vector, parameters(fashion_cnn(8)))
    assert not torch.equal(vector, parameters(fashion_cnn(9)))
    load_parameters(model, vector)
    vector.zero_()
    assert parameters(model).count_nonzero()


def test_participation_and_payload_independent_arithmetic():
    cfg = replace(RunConfig(), invited=5)
    normal = participation(cfg, 3)
    assert normal == participation(replace(cfg, algorithm="scaffold"), 3)
    assert len(normal.invited) == len(set(normal.invited)) == 5
    assert set(participation(replace(cfg, invited=3), 3).invited) <= set(normal.invited)
    assert normal.responders == normal.invited
    dropout = participation(replace(cfg, dropout=1), 3)
    assert dropout.invited == normal.invited and not dropout.responders
    assert dropout.dropped == dropout.invited
    partial = participation(replace(cfg, dropout=0.25), 3)
    assert set(partial.responders) <= set(normal.invited)
    wire = payload(torch.zeros(2), Participation((0, 1, 3), (0, 3)), scaffold=True)
    assert wire == dict(
        model_downlink_bytes=24,
        model_uplink_bytes=16,
        control_downlink_bytes=24,
        control_uplink_bytes=16,
        payload_bytes=80,
    )
    assert payload(torch.zeros(2), dropout, scaffold=True)["payload_bytes"] == 80


def test_metrics_and_client_denominators(synthetic):
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    load_parameters(model, torch.zeros_like(parameters(model)))
    subset = np.array([0, 1, 36, 72])
    score = evaluate(model, synthetic, subset, batch_size=3)
    assert score.count == 4 and score.correct == 2 and score.accuracy == 0.5
    assert score.loss == pytest.approx(log(10))
    assert score.macro_f1 == pytest.approx((4 / 6) / 10)
    assert not model.training
    fixture = torch.tensor([[2, 1], [2, 1]])
    assert macro_f1(fixture) == pytest.approx((4 / 7 + 2 / 5) / 2)
    clients = evaluate_clients(model, synthetic, (np.array([0]), np.array([36, 37, 72])))
    assert [row["count"] for row in clients["clients"]] == [1, 3]
    assert clients["mean_accuracy"] == 0.5 and clients["weighted_accuracy"] == 0.25
    assert clients["worst_accuracy"] == 0 and clients["p10_accuracy"] == 0.1
    assert update_proxies([torch.tensor([1.0]), torch.tensor([3.0])]) == (1.0, 2.0)
    assert update_proxies([torch.tensor([3.0, 4.0])]) == (None, 5.0)
    assert update_proxies([]) == (None, None)


@pytest.mark.parametrize(
    "algorithm", ["fedavg", "uniform_fedavg", "fedprox", "scaffold", "central"]
)
def test_synthetic_end_to_end(cfg, synthetic, tmp_path, algorithm):
    run = replace(cfg, algorithm=algorithm, mu=0.1 if algorithm == "fedprox" else 0)
    result = run_experiment(run, tmp_path / algorithm, data=synthetic)
    assert result["status"] == "complete"
    assert result["totals"]["steps"] == 4 and result["totals"]["examples"] == 16
    expected_payload = 0 if algorithm == "central" else 8 * 81_960
    assert result["totals"]["payload_bytes"] == expected_payload * (
        2 if algorithm == "scaffold" else 1
    )
    history = events(tmp_path / algorithm)
    validation = [row for row in history if row["kind"] == "validation"]
    assert [row["unit"] for row in validation] == [0, 1, 2]
    assert [row["count"] for row in validation] == [60] * 3
    assert [row["cumulative_steps"] for row in validation] == [0, 2, 4]
    assert (tmp_path / algorithm / "checkpoint-0002.pt").is_file()


def test_one_client_central_equivalence_and_exact_matched_partition(cfg, synthetic, tmp_path):
    one = replace(cfg, clients=1, invited=1)
    out_a = tmp_path / "avg"
    out_b = tmp_path / "central"
    avg = run_experiment(one, out_a, data=synthetic)
    central = run_experiment(replace(one, algorithm="central"), out_b, data=synthetic)
    assert avg["initial_hash"] == central["initial_hash"]
    assert avg["partition_hash"] == central["partition_hash"]
    a, b = [torch.load(path / "checkpoint-0002.pt", weights_only=True) for path in (out_a, out_b)]
    torch.testing.assert_close(a["model"], b["model"], rtol=1e-5, atol=1e-7)


def test_all_drop_counts_downlink_and_freezes_every_control(cfg, synthetic, tmp_path):
    out = tmp_path / "drop"
    result = run_experiment(replace(cfg, algorithm="scaffold", dropout=1), out, data=synthetic)
    assert result["totals"]["steps"] == 0 and result["totals"]["payload_bytes"] == 8 * 81_960
    a, b = [torch.load(out / f"checkpoint-{unit:04}.pt", weights_only=True) for unit in (0, 2)]
    assert all(torch.equal(a[field], b[field]) for field in ("model", "control"))
    assert all(
        torch.equal(x, y) for x, y in zip(a["client_controls"], b["client_controls"], strict=True)
    )
    for row in (row for row in events(out) if row["kind"] == "round"):
        assert row["dropped"] == [0, 1] and not row["uploaded_clients"]
        assert row["model_uplink_bytes"] == row["control_uplink_bytes"] == 0
        assert not row["aggregated"] and row["update_dispersion"] is None


def test_invalid_partition_run_preserves_failure(cfg, synthetic, tmp_path):
    out = tmp_path / "failed"
    with pytest.raises(ValueError, match="cannot supply"):
        run_experiment(replace(cfg, min_fit=1000), out, data=synthetic)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["totals"]["completed_units"] == 0


def test_runner_rejects_official_test_identity(cfg, synthetic, tmp_path):
    out = tmp_path / "sealed"
    sealed = replace(synthetic, identity="fashion-mnist/test:test-fixture")
    with pytest.raises(ValueError, match="test split is sealed"):
        run_experiment(cfg, out, data=sealed)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["totals"]["steps"] == 0
    assert not (out / "indices.npz").exists()


def test_weighted_fedprox_zero_matches_fedavg_in_full_engine(cfg, synthetic, tmp_path):
    out_a = tmp_path / "weighted"
    out_b = tmp_path / "prox-zero"
    first = run_experiment(cfg, out_a, data=synthetic)
    second = run_experiment(replace(cfg, algorithm="fedprox"), out_b, data=synthetic)
    assert first["partition_hash"] == second["partition_hash"]
    a, b = [torch.load(path / "checkpoint-0002.pt", weights_only=True) for path in (out_a, out_b)]
    assert torch.equal(a["model"], b["model"])


@pytest.mark.parametrize("algorithm", ["scaffold", "central"])
def test_fashion_training_archive_integration(cfg, algorithm, tmp_path):
    root = Path("data/fashion-mnist")
    if not all((root / filename).is_file() for filename, _ in FASHION_TRAIN):
        pytest.skip("Run python -m fedlab prepare-data to cache the two official training archives")
    data = load_fashion_training(root)
    assert data.images.shape == (60_000, 28, 28)
    assert data.identity.startswith("fashion-mnist/train:")
    full = stratified_pools(data.labels.numpy(), (4800, 600, 600), cfg.split_seed)
    controlled = partition_clients(
        data.labels.numpy(), full, clients=10, recipe="fixed_volume", seed=101, alpha=0.1
    )
    assert all(len(fit) == 4800 for fit in controlled.fit)
    assert all(len(holdout) == 600 for holdout in controlled.holdout)
    out = tmp_path / algorithm
    result = run_experiment(
        replace(cfg, algorithm=algorithm, subset=True, rounds=1), out, data=data
    )
    assert result["totals"]["steps"] == 2
    assert all(row["count"] == 60 for row in events(out) if row["kind"] == "validation")
