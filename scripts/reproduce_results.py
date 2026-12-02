"""Regenerate the public analysis and figures from released seed observations."""

import argparse
from pathlib import Path

from fedlab.analysis import summarize_observations
from fedlab.artifacts import read_json, write_json
from fedlab.data import sha256_file
from fedlab.figures import plot_report
from scripts.export_results import export_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = read_json(args.input / "provenance.json")
    for name, checksum in selection["inputs"].items():
        if sha256_file(args.input / name) != checksum:
            raise ValueError(f"Checksum mismatch for public input {name}")
    observations = read_json(args.input / "observations.json")
    report = summarize_observations(
        observations["runs"], observations["statuses"], observations["mode"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    analysis = args.output / "analysis.json"
    write_json(analysis, report)
    tables = args.output / "tables"
    tables.mkdir(exist_ok=True)
    export_tables(read_json(analysis), tables)
    plot_report(analysis, args.output / "figures")
    print(f"Regenerated {len(report['runs'])} seed records, nine tables, and eight figure pairs")


if __name__ == "__main__":
    main()
