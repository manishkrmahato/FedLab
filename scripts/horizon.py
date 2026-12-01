"""Check the 50-round budget on development data only."""

import argparse
from dataclasses import replace
from pathlib import Path

from fedlab.study import STUDY_CONFIG, entry, execute, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = [
        entry(
            "dir05-full",
            replace(
                STUDY_CONFIG,
                algorithm=method,
                local_rate=0.03,
                mu=0.1 if method == "fedprox" else 0.0,
            ),
        )
        for method in ("fedavg", "fedprox", "scaffold")
    ]
    runs.extend(
        [
            entry(
                "pooled",
                replace(STUDY_CONFIG, algorithm="central", partition="iid", local_rate=0.03),
            ),
            entry("dir05-full-high-rate", replace(STUDY_CONFIG, algorithm="scaffold")),
            entry(
                "dir05-partial",
                replace(STUDY_CONFIG, algorithm="scaffold", mu=0.0, local_rate=0.03, invited=5),
            ),
            entry(
                "dir05-dropout",
                replace(
                    STUDY_CONFIG,
                    algorithm="scaffold",
                    mu=0.0,
                    local_rate=0.03,
                    invited=5,
                    dropout=0.25,
                ),
            ),
        ]
    )
    execute(resolve({"schema": 1, "stage": "development", "runs": runs}), args.output, resume=True)


if __name__ == "__main__":
    main()
