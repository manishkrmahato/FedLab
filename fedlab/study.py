"""The fixed primary design and its serial, restartable batch execution."""

from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from .artifacts import digest, read_events, read_json, verify_complete, write_json
from .config import RunConfig
from .data import Examples, load_fashion_training, sha256_file
from .experiment import _claim, execution_info, run_experiment
from .partition import partition_clients, stratified_pools
from .runtime import configure_cpu

PRIMARY_SEEDS = (201, 202, 203, 204, 205)
DEVELOPMENT_SEEDS = (101, 102)
RATES = (0.01, 0.03, 0.1)
PROXIMAL = (0.01, 0.1, 1.0)
SERVER_RATES = (0.5, 1.0, 1.5)
METHODS = ("fedavg", "fedprox", "scaffold")
STUDY_CONFIG = RunConfig(rounds=50, threads=8)


def entry(condition: str, config: RunConfig, selection=()) -> dict:
    return {
        "condition": condition,
        "seed": config.seed,
        "config": asdict(config),
        "selection_fields": list(selection),
    }


def primary_plan() -> dict:
    conditions = (
        ("iid-full", "iid", 0.5, 10, 0.0, METHODS),
        ("dir01-full", "dirichlet", 0.1, 10, 0.0, (*METHODS, "uniform_fedavg")),
        ("dir05-full", "dirichlet", 0.5, 10, 0.0, METHODS),
        ("dir05-partial", "dirichlet", 0.5, 5, 0.0, METHODS),
        ("dir05-dropout", "dirichlet", 0.5, 5, 0.25, METHODS),
        ("fixed01-full", "fixed_volume", 0.1, 10, 0.0, METHODS),
        ("pooled", "iid", 0.5, 10, 0.0, ("central",)),
    )
    runs = []
    for condition, recipe, alpha, invited, dropout, methods in conditions:
        for method in methods:
            selection = ["central_rate" if method == "central" else "shared_rate"]
            if method == "fedprox":
                selection.append("mu")
            for seed in PRIMARY_SEEDS:
                config = replace(
                    STUDY_CONFIG,
                    algorithm=method,
                    seed=seed,
                    partition=recipe,
                    alpha=alpha,
                    invited=invited,
                    dropout=dropout,
                )
                runs.append(entry(condition, config, selection))
    return {"schema": 1, "stage": "primary", "runs": runs}


def resolve(plan: dict, selections: dict | None = None) -> dict:
    if plan["schema"] != 1 or plan["stage"] not in {"primary", "development", "rehearsal"}:
        raise ValueError("Unsupported experiment manifest")
    if plan["stage"] == "primary" and plan != primary_plan():
        raise ValueError("Primary manifest differs from the reviewed 100-run matrix")
    resolved = []
    for row in plan["runs"]:
        config = dict(row["config"])
        for key in row["selection_fields"]:
            if selections is None or key not in selections:
                raise ValueError(f"Missing validation selection {key}")
            config["local_rate" if key.endswith("rate") else key] = selections[key]
        cfg = RunConfig(**config)
        if cfg.seed != row["seed"]:
            raise ValueError("Run seed and config seed disagree")
        condition = row["condition"]
        if not condition or not all(c.isascii() and (c.isalnum() or c in "-_") for c in condition):
            raise ValueError(f"Invalid condition identifier {condition!r}")
        config_hash = digest(config)
        run_id = f"{condition}-{cfg.algorithm}-s{cfg.seed}-{config_hash[:12]}"
        resolved.append(
            {"id": run_id, "condition": condition, "config": config, "config_hash": config_hash}
        )
    if not resolved or len({row["id"] for row in resolved}) != len(resolved):
        raise ValueError("Manifest must contain nonempty, distinct run identities")
    if len({row["config"]["threads"] for row in resolved}) != 1:
        raise ValueError("A batch uses a single frozen CPU thread count")
    selection_hash = digest(selections) if selections is not None else None
    return {
        "schema": 1,
        "stage": plan["stage"],
        "template_hash": digest(plan),
        "selection_hash": selection_hash,
        "selection": selections if plan["stage"] == "primary" else None,
        "runs": resolved,
    }


def run_status(output: Path, row: dict) -> str:
    directory = output / row["id"]
    if not directory.exists():
        return "pending"
    path = directory / "manifest.json"
    return read_json(path)["status"] if path.is_file() else "uncommitted"


def _verify_size_match(data: Examples, rows: list[dict]) -> None:
    labels = data.labels.numpy()
    for row in rows:
        cfg = row["config"]
        if cfg["algorithm"] != "fedavg" or row["condition"] not in {"iid-full", "fixed01-full"}:
            continue
        pools = stratified_pools(labels, (4800, 600, 600), cfg["split_seed"])
        partition = partition_clients(
            labels, pools, clients=10, recipe=cfg["partition"], seed=cfg["seed"], alpha=cfg["alpha"]
        )
        if [len(indices) for indices in partition.fit] != [4800] * 10 or (
            [len(indices) for indices in partition.holdout] != [600] * 10
        ):
            raise ValueError(f"Fixed-volume and IID budgets disagree at {row['id']}")


def execute(
    plan: dict,
    output: Path,
    *,
    resume: bool = False,
    data_root: Path = Path("data/fashion-mnist"),
    data: Examples | None = None,
    stop_after: int | None = None,
    authorize_primary: bool = False,
    screen_scaffold: bool = False,
) -> None:
    with _claim(output / ".locks" / "batch.lock"):
        _execute(
            plan, output, resume, data_root, data, stop_after, authorize_primary, screen_scaffold
        )


def verify_primary_plan(plan: dict) -> None:
    selected = plan.get("selection") or {}
    if (
        selected.get("shared_rate") not in RATES
        or selected.get("central_rate") not in RATES
        or selected.get("mu") not in PROXIMAL
        or plan != resolve(primary_plan(), selected)
    ):
        raise ValueError("Resolved primary plan differs from its validated template or grid")


def _numerical_failure(root: Path, row: dict) -> str | None:
    path = root / row["id"] / "manifest.json"
    if row["config"]["algorithm"] != "scaffold" or not path.is_file():
        return None
    manifest = read_json(path)
    if (
        manifest["status"] == "failed"
        and manifest["config_hash"] == row["config_hash"]
        and manifest.get("error", "").startswith("FloatingPointError:")
    ):
        return manifest["error"]
    return None


def _execute(plan, output, resume, data_root, data, stop_after, authorize_primary, screen_scaffold):
    if plan["stage"] == "primary" and (
        not authorize_primary or stop_after is not None or data is not None
    ):
        raise ValueError(
            "Primary execution requires explicit authorization and the verified dataset"
        )
    if plan["stage"] == "primary":
        verify_primary_plan(plan)
    if screen_scaffold and plan["stage"] != "development":
        raise ValueError("Only development plans can screen SCAFFOLD nonfinite failures")
    output.mkdir(parents=True, exist_ok=True)
    saved = output / "plan.json"
    if saved.exists() and read_json(saved) != plan:
        raise ValueError("Output directory contains a different frozen run plan")
    if not saved.exists():
        write_json(saved, plan)
    cfg = plan["runs"][0]["config"]
    configure_cpu(cfg["threads"])
    data = data if data is not None else load_fashion_training(data_root)
    environment = {"execution_hash": digest(execution_info()), "dataset": data.identity}
    marker = output / "execution.json"
    if marker.exists() and read_json(marker) != environment:
        raise ValueError("Batch continuation requires identical execution settings and dataset")
    if not marker.exists():
        write_json(marker, environment)
    if plan["stage"] == "primary":
        _verify_size_match(data, plan["runs"])
    unavailable = []
    for index, row in enumerate(plan["runs"], start=1):
        target = output / row["id"]
        status = run_status(output, row)
        print(f"[{index}/{len(plan['runs'])}] {row['id']} {status}", flush=True)
        if status == "complete":
            previous = verify_complete(target, row["config_hash"])
            if {key: previous[key] for key in environment} != environment:
                raise ValueError(f"Completed run execution fingerprint differs at {row['id']}")
            continue
        if status != "pending" and (not resume or status not in {"interrupted", "running"}):
            if screen_scaffold and status == "failed" and _numerical_failure(output, row):
                continue
            unavailable.append((row["id"], status))
            continue
        try:
            run_experiment(
                RunConfig(**row["config"]),
                target,
                data=data,
                resume=status != "pending",
                stop_after=stop_after,
            )
            verify_complete(target, row["config_hash"])
        except Exception as error:
            print(f"Failed {row['id']}: {error}", flush=True)
            if not screen_scaffold or not _numerical_failure(output, row):
                unavailable.append((row["id"], str(error)))
    if unavailable:
        raise ValueError(f"Plan contains unfinished or failed runs: {unavailable}")


def development_plans(shared_rate: float | None = None) -> dict:
    initial = []
    for rate in RATES:
        for seed in DEVELOPMENT_SEEDS:
            for recipe in ("iid", "dirichlet"):
                initial.append(
                    entry(
                        f"shared-{recipe}-{rate:g}".replace(".", "p"),
                        replace(STUDY_CONFIG, seed=seed, partition=recipe, local_rate=rate),
                    )
                )
            initial.append(
                entry(
                    f"central-{rate:g}".replace(".", "p"),
                    replace(
                        STUDY_CONFIG,
                        algorithm="central",
                        seed=seed,
                        partition="iid",
                        local_rate=rate,
                    ),
                )
            )
            initial.append(
                entry(
                    f"screen-{rate:g}".replace(".", "p"),
                    replace(STUDY_CONFIG, algorithm="scaffold", seed=seed, local_rate=rate),
                )
            )
    plans = {"rates": {"schema": 1, "stage": "development", "runs": initial}}
    if shared_rate is not None:
        effects = []
        for field, method, values in (
            ("mu", "fedprox", PROXIMAL),
            ("server_rate", "scaffold", tuple(value for value in SERVER_RATES if value != 1.0)),
        ):
            for value in values:
                for seed in DEVELOPMENT_SEEDS:
                    effects.append(
                        entry(
                            f"{field}-{value:g}".replace(".", "p"),
                            replace(
                                STUDY_CONFIG,
                                algorithm=method,
                                seed=seed,
                                local_rate=shared_rate,
                                **{field: value},
                            ),
                        )
                    )
        plans["effects"] = {"schema": 1, "stage": "development", "runs": effects}
    return plans


def _ranking(row: dict) -> tuple:
    return (not row["eligible"], -(row["accuracy"] or 0), row["loss"] or 0, row["value"])


def rank_validation(
    root: Path, plan: dict, algorithm: str, field: str, *, screen_scaffold: bool = False
) -> list[dict]:
    groups = {}
    for row in plan["runs"]:
        cfg = row["config"]
        if cfg["algorithm"] != algorithm:
            continue
        directory = root / row["id"]
        failure = _numerical_failure(root, row) if screen_scaffold else None
        if failure:
            groups.setdefault(cfg[field], []).append(
                (row["id"], None, sha256_file(directory / "manifest.json"), failure)
            )
            continue
        manifest = verify_complete(directory, row["config_hash"])
        validation = [
            point
            for point in read_events(directory / "events.jsonl")
            if point["kind"] == "validation"
        ]
        final = validation[-1]
        groups.setdefault(cfg[field], []).append(
            (row["id"], final, manifest["artifact_hashes"]["events.jsonl"], None)
        )
    scores = [
        {
            "value": value,
            "eligible": all(item[1] is not None for item in points),
            "accuracy": mean(item[1]["accuracy"] for item in points)
            if all(item[1] is not None for item in points)
            else None,
            "loss": mean(item[1]["loss"] for item in points)
            if all(item[1] is not None for item in points)
            else None,
            "evidence": {p[0]: p[2] for p in points},
            "failures": {p[0]: p[3] for p in points if p[3] is not None},
        }
        for value, points in groups.items()
    ]
    return sorted(scores, key=_ranking)


def validation_selection(root: Path, *, train: bool = False, resume: bool = False) -> dict:
    first = resolve(development_plans()["rates"])
    if train:
        execute(first, root / "rates", resume=resume, screen_scaffold=True)
    shared = rank_validation(root / "rates", first, "fedavg", "local_rate")
    central = rank_validation(root / "rates", first, "central", "local_rate")
    screen = rank_validation(root / "rates", first, "scaffold", "local_rate", screen_scaffold=True)
    screened = {row["value"]: row for row in screen if row["eligible"]}
    eligible = [row["value"] for row in shared if row["value"] in screened]
    if not eligible:
        raise ValueError("Every shared-rate candidate failed the SCAFFOLD stability screen")
    shared_rate = eligible[0]
    second = resolve(development_plans(shared_rate)["effects"])
    if train:
        execute(second, root / "effects", resume=resume, screen_scaffold=True)
    prox = rank_validation(root / "effects", second, "fedprox", "mu")
    scaffold = rank_validation(
        root / "effects", second, "scaffold", "server_rate", screen_scaffold=True
    )
    scaffold = sorted([*scaffold, screened[shared_rate] | {"value": 1.0}], key=_ranking)
    configure_cpu(STUDY_CONFIG.threads)
    first_execution = read_json(root / "rates" / "execution.json")
    second_execution = read_json(root / "effects" / "execution.json")
    if first_execution != second_execution or first_execution["execution_hash"] != digest(
        execution_info()
    ):
        raise ValueError("Validation trials must match the frozen execution environment")
    selection = {
        "schema": 1,
        "shared_rate": shared_rate,
        "central_rate": central[0]["value"],
        "mu": prox[0]["value"],
        "exploratory_scaffold_rate": scaffold[0]["value"],
        "rankings": {
            "shared": shared,
            "central": central,
            "proximal": prox,
            "scaffold": scaffold,
            "scaffold_stability_screen": screen,
        },
    }
    path = root / "selection.json"
    if train:
        write_json(path, selection)
    elif read_json(path) != selection:
        raise ValueError("Validation selection does not match the stored development evidence")
    return selection
