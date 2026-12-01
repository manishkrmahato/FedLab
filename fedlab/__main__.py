"""Command-line entry point for validation-only development runs."""

import argparse
from pathlib import Path

from .artifacts import read_json
from .config import load_config
from .data import load_fashion_training
from .experiment import run_experiment
from .runtime import configure_cpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser(
        "prepare-data", help="verify and cache official training archives"
    )
    prepare.add_argument("--data-root", type=Path, default=Path("data/fashion-mnist"))
    run = subcommands.add_parser("run", help="run a single validation-only seed and condition")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--data-root", type=Path, default=Path("data/fashion-mnist"))
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    run.add_argument("--resume", action="store_true")
    batch = subcommands.add_parser("batch", help="execute or continue a reviewed run manifest")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--development", type=Path)
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--authorize-primary", action="store_true")
    tune = subcommands.add_parser("tune", help="run the predefined validation-only selection")
    tune.add_argument("--output", type=Path, required=True)
    tune.add_argument("--resume", action="store_true")
    status = subcommands.add_parser("status", help="inspect the run states of a resolved plan")
    status.add_argument("--root", type=Path, required=True)
    freeze = subcommands.add_parser("freeze", help="seal a complete run plan for replay")
    freeze.add_argument("--root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--fixture", action="store_true")
    replay = subcommands.add_parser("evaluate", help="replay a separate sealed checkpoint plan")
    replay.add_argument("--root", type=Path, required=True)
    replay.add_argument("--frozen", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--data-root", type=Path, default=Path("data/fashion-mnist"))
    replay.add_argument("--approve-official", action="store_true")
    analysis = subcommands.add_parser("analyze", help="summarize seed-level paired results")
    analysis.add_argument("--root", type=Path, required=True)
    analysis.add_argument("--evaluation", type=Path)
    analysis.add_argument("--output", type=Path, required=True)
    figures = subcommands.add_parser("plot", help="render figures from a structured analysis")
    figures.add_argument("--analysis", type=Path, required=True)
    figures.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-data":
        data = load_fashion_training(args.data_root, download=True)
        print(f"Verified {len(data.labels):,} official training examples")
        return
    if args.command == "run":
        cfg = load_config(args.config, args.set)
        configure_cpu(cfg.threads)
        result = run_experiment(cfg, args.output, data_root=args.data_root, resume=args.resume)
        print(
            f"{cfg.algorithm}: {result['totals']['steps']} optimizer steps, "
            f"{result['wall_seconds']:.2f} s, artifacts in {args.output}"
        )
    elif args.command == "tune":
        from .study import validation_selection

        validation_selection(args.output, train=True, resume=args.resume)
    elif args.command == "batch":
        from .study import execute, resolve, validation_selection

        spec = read_json(args.manifest)
        selection = None
        if spec["stage"] == "primary":
            if not args.authorize_primary or args.development is None:
                parser.error("Primary execution requires --authorize-primary and --development")
            selection = validation_selection(args.development)
        execute(
            resolve(spec, selection),
            args.output,
            resume=args.resume,
            authorize_primary=args.authorize_primary,
        )
    elif args.command == "status":
        from collections import Counter

        from .study import run_status

        plan = read_json(args.root / "plan.json")
        print(dict(Counter(run_status(args.root, row) for row in plan["runs"])))
    elif args.command == "freeze":
        from .final_evaluation import freeze

        freeze(args.root, args.output, fixture=args.fixture)
    elif args.command == "evaluate":
        from .final_evaluation import replay

        replay(
            args.root,
            args.frozen,
            args.output,
            data_root=args.data_root,
            approve_official=args.approve_official,
        )
    elif args.command == "analyze":
        from .analysis import analyze

        result = analyze(args.root, args.output, args.evaluation)
        print(f"Analyzed {len(result['runs'])}/{len(result['statuses'])} complete runs")
    else:
        from .figures import plot_report

        files = plot_report(args.analysis, args.output)
        print(f"Rendered {len(files)} figure files")


if __name__ == "__main__":
    main()
