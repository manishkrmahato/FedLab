from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fedlab.analysis import DOMAINS, analyze, curves, first_crossing, paired
from fedlab.artifacts import read_events, read_json, verify_complete, write_json
from fedlab.config import RunConfig
from fedlab.experiment import run_experiment
from fedlab.final_evaluation import freeze, replay
from fedlab.runtime import configure_cpu
from fedlab.study import development_plans, entry, execute, primary_plan, rank_validation, resolve


@pytest.fixture
def config():
    return RunConfig(
        partition="iid",
        clients=2,
        invited=2,
        rounds=4,
        batch_size=4,
        local_steps=2,
        fit_per_class=24,
        validation_per_class=6,
        holdout_per_class=6,
        min_fit=8,
        min_holdout=3,
        evaluate_every=2,
        threads=1,
    )


@pytest.fixture
def frozen_config(config):
    configure_cpu(8)
    yield replace(config, threads=8)
    configure_cpu(1)


def test_primary_roster_is_exact_and_requires_selection_and_approval(tmp_path):
    plan = primary_plan()
    assert read_json(Path("configs/primary.json")) == plan
    assert len(plan["runs"]) == 100
    with pytest.raises(ValueError, match="Missing validation selection"):
        resolve(plan)
    selection = {"shared_rate": 0.03, "central_rate": 0.1, "mu": 0.1}
    frozen = resolve(plan, selection)
    assert resolve(plan, selection) == frozen
    assert len({row["id"] for row in frozen["runs"]}) == 100
    assert {row["config"]["seed"] for row in frozen["runs"]} == {201, 202, 203, 204, 205}
    assert sum(row["config"]["algorithm"] == "uniform_fedavg" for row in frozen["runs"]) == 5
    assert all(
        row["config"]["local_rate"] == 0.03
        for row in frozen["runs"]
        if row["config"]["algorithm"] != "central"
    )
    changed = resolve(plan, selection | {"shared_rate": 0.01})
    assert changed["runs"][0]["id"] != frozen["runs"][0]["id"]
    with pytest.raises(ValueError, match="authorization"):
        execute(frozen, tmp_path / "blocked")


def _science(directory):
    return [
        {
            key: value
            for key, value in row.items()
            if key not in {"seconds", "training_seconds", "resources"}
        }
        for row in read_events(directory / "events.jsonl")
        if row["kind"] != "checkpoint"
    ]


@pytest.mark.parametrize(
    ("algorithm", "invited", "dropout"),
    [
        ("fedavg", 1, 0.0),
        ("fedprox", 1, 0.25),
        ("scaffold", 1, 0.25),
        ("scaffold", 2, 1.0),
        ("central", 2, 0.0),
    ],
)
def test_exact_recovery_after_uncommitted_unit(
    tmp_path, frozen_config, synthetic, algorithm, invited, dropout
):
    cfg = replace(
        frozen_config,
        algorithm=algorithm,
        invited=invited,
        dropout=dropout,
        mu=0.5 if algorithm == "fedprox" else 0.0,
    )
    baseline, resumed = tmp_path / "baseline", tmp_path / "resumed"
    first = run_experiment(cfg, baseline, data=synthetic)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, resumed, data=synthetic, stop_after=3)
    assert read_json(resumed / "manifest.json")["status"] == "interrupted"
    second = run_experiment(cfg, resumed, data=synthetic, resume=True)
    assert second["resume_history"][0]["from_unit"] == 2
    assert second["host"]["threads"] == 8 and second["host"]["interop_threads"] == 1
    assert len(tuple((resumed / "recovery").rglob("*.jsonl"))) == 1
    assert _science(baseline) == _science(resumed)
    for key in ("steps", "examples", "payload_bytes", "successful_rounds", "completed_units"):
        assert first["totals"][key] == second["totals"][key]
    checkpoints = [
        torch.load(path / "checkpoint-0004.pt", weights_only=True) for path in (baseline, resumed)
    ]
    for key in ("model", "control"):
        a, b = (state[key] for state in checkpoints)
        assert (a is b is None) or torch.equal(a, b)
    for a, b in zip(*(state["client_controls"] for state in checkpoints), strict=True):
        assert torch.equal(a, b)
    verify_complete(resumed)


def test_incompatible_resume_and_artifact_tampering(tmp_path, config, synthetic):
    target = tmp_path / "attempt"
    with pytest.raises(KeyboardInterrupt):
        run_experiment(config, target, data=synthetic, stop_after=2)
    with pytest.raises(ValueError, match="identical config"):
        run_experiment(replace(config, local_rate=0.01), target, data=synthetic, resume=True)
    incomplete = read_json(target / "manifest.json")
    assert incomplete["status"] == "interrupted"
    run_experiment(config, target, data=synthetic, resume=True)
    with pytest.raises(FileExistsError):
        run_experiment(config, target, data=synthetic)
    with (target / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_complete(target)


def test_missing_failed_statuses_and_seed_level_arithmetic(tmp_path, config, synthetic):
    template = {
        "schema": 1,
        "stage": "rehearsal",
        "runs": [
            entry("iid-full", config),
            entry("iid-full", replace(config, seed=102)),
            entry("iid-full", replace(config, seed=103)),
        ],
    }
    plan = resolve(template)
    write_json(tmp_path / "plan.json", plan)
    run_experiment(config, tmp_path / plan["runs"][0]["id"], data=synthetic)
    failed = tmp_path / plan["runs"][1]["id"]
    failed.mkdir()
    write_json(failed / "manifest.json", {"status": "failed", "error": "fixture failure"})
    report = analyze(tmp_path, tmp_path / "analysis.json")
    assert [row["status"] for row in report["statuses"]] == ["complete", "failed", "pending"]
    assert report["conditions"][0]["endpoints"]["accuracy"]["n"] == 1
    result = paired({1: 3, 2: 4, 3: 9, 9: 50}, {1: 2, 2: 2, 3: 6, 8: 50})
    assert result["differences"] == {1: 1, 2: 2, 3: 3}
    assert result["mean"] == 2 and result["sd"] == 1
    assert result["ci95"] == pytest.approx([2 - 4.3026527297 / 3**0.5, 2 + 4.3026527297 / 3**0.5])
    assert paired({1: 4}, {2: 3})["ci95"] is None


def test_threshold_and_cost_support():
    def points(costs, values):
        return [
            {"accuracy": value, **dict.fromkeys(DOMAINS, cost)}
            for cost, value in zip(costs, values, strict=True)
        ]

    a = points([0, 2, 4], [0.2, 0.8, 0.7])
    b = points([0, 1, 3], [0.3, 0.5, 0.79])
    assert first_crossing(a)["unit"] == 2
    assert first_crossing(b) == {"reached": False, "last_observed_unit": 3}
    result = curves([{"points": a}, {"points": b}], "cumulative_payload_bytes")
    assert [point["budget"] for point in result] == [0, 1, 2, 3]
    assert result[-1]["mean"] == pytest.approx((0.8 + 0.79) / 2)


def test_validation_ranking_records_nonfinite_and_reuses_server_rate_one(
    tmp_path, config, synthetic, monkeypatch
):
    import fedlab.experiment as engine

    assert len(development_plans()["rates"]["runs"]) == 24
    effects = development_plans(0.03)["effects"]["runs"]
    assert len(effects) == 10
    assert {
        row["config"]["server_rate"] for row in effects if row["config"]["algorithm"] == "scaffold"
    } == {0.5, 1.5}
    original = engine.execute_round

    def divergence(cfg, *args):
        if cfg.local_rate == 0.1:
            raise FloatingPointError("controlled failure")
        return original(cfg, *args)

    monkeypatch.setattr(engine, "execute_round", divergence)
    template = {
        "schema": 1,
        "stage": "development",
        "runs": [
            entry(
                f"rate-{index}", replace(config, algorithm="scaffold", local_rate=rate, dropout=1.0)
            )
            for index, rate in enumerate((0.03, 0.01, 0.1))
        ],
    }
    plan = resolve(template)
    execute(plan, tmp_path, data=synthetic, screen_scaffold=True)
    rows = rank_validation(tmp_path, plan, "scaffold", "local_rate", screen_scaffold=True)
    assert [(row["value"], row["eligible"]) for row in rows] == [
        (0.01, True),
        (0.03, True),
        (0.1, False),
    ]
    assert rows[-1]["accuracy"] is None and set(rows[-1]["failures"].values()) == {
        "FloatingPointError: controlled failure"
    }


def test_fixture_evaluation_and_figures_keep_test_sealed(tmp_path, config, synthetic, monkeypatch):
    from fedlab import final_evaluation
    from fedlab.figures import plot_report

    root = tmp_path / "training"
    plan = resolve({"schema": 1, "stage": "rehearsal", "runs": [entry("iid-full", config)]})
    execute(plan, root, data=synthetic)
    with pytest.raises(ValueError, match="primary plan"):
        freeze(root, tmp_path / "blocked.json")
    lock = tmp_path / "seal.json"
    freeze(root, lock, fixture=True)

    def blocked(_path):
        pytest.fail("Fixture evaluation attempted to open official test")

    monkeypatch.setattr(final_evaluation, "load_fashion_test", blocked)
    report = replay(
        root, lock, tmp_path / "evaluation.json", data_root=tmp_path, fixture_data=synthetic
    )
    assert report["runs"][0]["points"][-1]["count"] == 60
    assert sum(row["count"] for row in report["runs"][0]["clients"]["clients"]) == 60
    analyze(root, tmp_path / "analysis.json", tmp_path / "evaluation.json")
    files = plot_report(tmp_path / "analysis.json", tmp_path / "figures")
    assert len(files) == 16 and all(path.stat().st_size > 1_000 for path in files)
