"""Run small, serial Fashion-MNIST validation pilots in fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

METHODS = {"fedavg": {}, "fedprox": {"mu": 0.1}, "scaffold": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot", "threads"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    base = Path("configs/pilot.toml")
    if args.stage == "smoke":
        base = Path("configs/smoke.toml")
        for method, values in (METHODS | {"uniform_fedavg": {}, "central": {}}).items():
            cases[method] = {"algorithm": method, **values}
        cases["scaffold-all-drop"] = {"algorithm": "scaffold", "dropout": 1}
    elif args.stage == "pilot":
        for method, values in METHODS.items():
            for condition, overrides in {
                "full": {},
                "partial": {"invited": 5},
                "dropout": {"invited": 5, "dropout": 0.25},
            }.items():
                cases[f"{method}-{condition}"] = {"algorithm": method, **values, **overrides}
        cases["central"] = {"algorithm": "central"}
    else:
        cases = {f"fedavg-{threads}t": {"threads": threads, "rounds": 6} for threads in (2, 4, 8)}

    results = []
    results_path = args.output / "attempts.jsonl"
    for name, values in cases.items():
        output = args.output / name
        command = [
            sys.executable,
            "-m",
            "fedlab",
            "run",
            "--config",
            str(base),
            "--output",
            str(output),
        ]
        for key, value in {"threads": args.threads, **values}.items():
            command.extend(["--set", f"{key}={json.dumps(value)}"])
        started = perf_counter()
        result = subprocess.run(command, check=False)
        status = {
            "case": name,
            "returncode": result.returncode,
            "command": command,
            "subprocess_seconds": perf_counter() - started,
        }
        results.append(status)
        with results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(status) + "\n")
    if any(status["returncode"] for status in results):
        raise SystemExit("One or more calibration runs failed. See attempts.jsonl and manifests.")


if __name__ == "__main__":
    main()
