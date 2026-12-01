"""Academic figures generated from analyzed run artifacts."""

from pathlib import Path

import matplotlib
import numpy as np

from .artifacts import read_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

COLORS = {
    "fedavg": "#0072B2",
    "uniform_fedavg": "#56B4E9",
    "fedprox": "#D55E00",
    "scaffold": "#009E73",
    "central": "#353535",
}
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "uniform_fedavg": "FedAvg (uniform)",
    "fedprox": "FedProx",
    "scaffold": "SCAFFOLD",
    "central": "Centralized SGD",
}
LABELS = {
    "iid-full": "IID",
    "dir01-full": "Dirichlet α=0.1",
    "dir05-full": "Dirichlet α=0.5",
    "dir05-partial": "5 invited",
    "dir05-dropout": "5 invited, q=0.25",
    "fixed01-full": "Fixed volume α=0.1",
    "pooled": "Pooled",
}
LINES = {
    "iid-full": "-",
    "dir01-full": "--",
    "dir05-full": "-",
    "dir05-partial": "--",
    "dir05-dropout": ":",
    "fixed01-full": "-.",
    "pooled": "-.",
}


def _curve(ax, rows, conditions, domain, *, divisor=1, step=False):
    for row in rows:
        key, algorithm = row["condition"], row["algorithm"]
        points = row["curves"].get(domain, [])
        if key not in conditions or not points:
            continue
        x = np.array([p["budget"] / divisor for p in points])
        y = np.array([p["mean"] * 100 for p in points])
        sd = np.array([p["sd"] * 100 if p["sd"] is not None else 0 for p in points])
        label = f"{METHOD_LABELS[algorithm]}, {LABELS.get(key, key)}"
        color = COLORS[algorithm]
        ax.plot(
            x,
            y,
            label=label,
            color=color,
            linestyle=LINES.get(key, "-"),
            drawstyle="steps-post" if step else "default",
        )
        if points[0]["n"] > 1:
            ax.fill_between(
                x, y - sd, y + sd, color=color, alpha=0.10, step="post" if step else None
            )
    ax.set_ylabel("Accuracy (%)")


def _endpoints(ax, rows, conditions, metric, multiplier=100):
    for index, algorithm in enumerate(METHOD_LABELS):
        values = {
            row["condition"]: row["endpoints"][metric]
            for row in rows
            if row["algorithm"] == algorithm
        }
        eligible = [
            (i, values[key])
            for i, key in enumerate(conditions)
            if key in values and values[key]["mean"] is not None
        ]
        if not eligible:
            continue
        ax.errorbar(
            [i + (index - 2) * 0.10 for i, _ in eligible],
            [multiplier * p["mean"] for _, p in eligible],
            yerr=[multiplier * (p["sd"] or 0) for _, p in eligible],
            marker="o",
            linestyle="none",
            capsize=3,
            label=METHOD_LABELS[algorithm],
            color=COLORS[algorithm],
        )
    ax.set_xticks(range(len(conditions)), [LABELS.get(item, item) for item in conditions])


def plot_report(report_path: Path, output: Path) -> list[Path]:
    report = read_json(report_path)
    output.mkdir(parents=True, exist_ok=True)
    prefix = {
        "fixture": "Rehearsal fixture",
        "provisional-validation": "Provisional validation",
        "official-test": "Frozen test evaluation",
    }[report["mode"]]
    rows = report["conditions"]
    available = {r["condition"] for r in rows}
    figures = []
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "pdf.fonttype": 42,
            "figure.dpi": 150,
        }
    )

    def save(fig, axes, name, title):
        fig.suptitle(f"{prefix} | {title}")
        for ax in axes:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(frameon=False, fontsize=8)
            elif not ax.has_data():
                ax.text(
                    0.5,
                    0.5,
                    "No eligible observations",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
        for extension in ("pdf", "png"):
            path = output / f"{name}.{extension}"
            fig.savefig(path, dpi=300)
            figures.append(path)
        plt.close(fig)

    skew = ("iid-full", "dir01-full", "dir05-full")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, condition in zip(axes, skew, strict=True):
        for run in report["runs"]:
            if run["condition"] == condition:
                ax.plot(
                    [p["unit"] for p in run["points"]],
                    [100 * p["accuracy"] for p in run["points"]],
                    color=COLORS[run["algorithm"]],
                    alpha=0.12,
                    linewidth=0.8,
                )
        _curve(ax, rows, (condition,), "unit")
        ax.set_title(LABELS[condition])
        ax.set_xlabel("Attempted communication rounds")
    save(fig, axes, "01-convergence", "Convergence by data distribution")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    _endpoints(ax, rows, skew, "accuracy")
    ax.set_ylabel("Final accuracy (%)")
    save(fig, [ax], "02-heterogeneity", "Final accuracy by data distribution")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    _curve(ax, rows, ("dir01-full",), "cumulative_payload_bytes", divisor=2**20, step=True)
    ax.set_xlabel("Cumulative simulated tensor payload (MiB)")
    save(fig, [ax], "03-payload", "Accuracy versus simulated communication")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    eligible_conditions = ("dir01-full", "fixed01-full")
    positions, names = [], []
    for condition in eligible_conditions:
        for algorithm, label in METHOD_LABELS.items():
            selected = [
                r
                for r in report["runs"]
                if r["condition"] == condition and r["algorithm"] == algorithm and r["clients"]
            ]
            if not selected:
                continue
            position = len(positions)
            positions.append(position)
            names.append(f"{label}\n{LABELS[condition]}")
            for run in selected:
                values = [100 * client["accuracy"] for client in run["clients"]["clients"]]
                ax.scatter(
                    position + np.linspace(-0.14, 0.14, len(values)),
                    values,
                    color=COLORS[algorithm],
                    alpha=0.28,
                    s=12,
                )
                ax.scatter(
                    position,
                    run["clients"]["p10_accuracy"] * 100,
                    marker="_",
                    color=COLORS[algorithm],
                    s=60,
                )
    ax.set_xticks(positions, names, rotation=20, ha="right")
    ax.set_ylabel("Held-out client accuracy (%)")
    save(fig, [ax], "04-client-distributions", "Client accuracy and seed-level 10th percentiles")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, algorithm in zip(axes, ("fedavg", "fedprox", "scaffold"), strict=True):
        _curve(
            ax,
            [row for row in rows if row["algorithm"] == algorithm],
            ("dir05-full", "dir05-partial", "dir05-dropout"),
            "unit",
        )
        ax.set_title(METHOD_LABELS[algorithm])
        ax.set_xlabel("Attempted communication rounds")
    save(fig, axes, "05-availability", "Partial participation and simulated dropout")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric, label in zip(
        axes,
        ("accuracy", "p10_accuracy"),
        ("Final accuracy (%)", "Client 10th-percentile accuracy (%)"),
        strict=True,
    ):
        _endpoints(ax, rows, ("iid-full", "fixed01-full"), metric)
        ax.set_ylabel(label)
    save(fig, axes, "06-fixed-volume", "Label skew at fixed client volumes")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    _endpoints(ax, rows, ("iid-full", "dir01-full", "fixed01-full"), "update_dispersion", 1)
    ax.set_ylabel("RMS update dispersion (parameter L2 units)")
    save(fig, [ax], "07-dispersion", "Update dispersion")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    comparison = ("dir01-full", "pooled") if "dir01-full" in available else tuple(available)
    for ax, domain, label in zip(
        axes,
        ("cumulative_steps", "cumulative_examples"),
        ("Optimizer steps", "Processed training examples"),
        strict=True,
    ):
        _curve(ax, rows, comparison, domain, step=True)
        ax.set_xlabel(label)
    save(fig, axes, "08-computation", "Accuracy versus computation")
    return figures
