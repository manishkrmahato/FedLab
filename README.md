# FedLab

**Benchmarking Federated Learning under Statistical and System Heterogeneity**

FedLab is a single-host simulation study of FedAvg, a matched-weight FedProx variant, and paper-form SCAFFOLD, with centralized SGD as a pooled-data reference. Fashion-MNIST is the primary dataset. The study measures predictive performance, client outcomes, convergence, and cost under label skew, partial participation and controlled dropout.

**Status.** Milestone 4 completed the 100-run study and the audited official test evaluation. The findings and local evidence are available for review. [Primary study findings](docs/STUDY_EXECUTION.md)

| Document | Contents |
|---|---|
| [Research specification](docs/RESEARCH_SPECIFICATION.md) | Questions, hypotheses and claim boundaries |
| [Literature review](docs/LITERATURE_REVIEW.md) | Original algorithms and benchmark adaptations |
| [Mathematical specification](docs/MATHEMATICAL_SPECIFICATION.md) | Exact updates, partitions and numerical checks |
| [Experimental design](docs/EXPERIMENTAL_DESIGN.md) | Splits, tuning, run matrix and pilot |
| [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) | Metrics, budgets and seed-level inference |
| [Technical architecture](docs/TECHNICAL_ARCHITECTURE.md) | Interfaces, artifacts and recovery |
| [CPU reproducibility](docs/REPRODUCIBILITY.md) | Controlled thread-count diagnostics |
| [Primary study findings](docs/STUDY_EXECUTION.md) | Numerical results, scientific audit, and limitations |

## Run locally

From the repository root in PowerShell, with CPython 3.13.1 x64 and uv on PATH:

~~~powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --no-build --python (Get-Command python).Source
uv run --locked python -m fedlab prepare-data
uv run --locked python -m fedlab run --config configs/smoke.toml --output runs/fedavg-smoke
uv run --locked python -m pytest -q
uv run --locked ruff check fedlab tests scripts
~~~

The data command downloads and verifies the two official training archives. Calibration uses stratified fitting and global validation data derived from those archives. The training CLI evaluates global validation only. The official test set stays sealed during development.

Use a fresh output directory per run. Supply another algorithm, partition, or hyperparameter through the TOML file or a repeated PowerShell argument such as `--set 'algorithm="scaffold"' --set 'server_rate=0.5'`. Available algorithms are `fedavg`, `uniform_fedavg`, `fedprox`, `scaffold`, and `central`. Partition recipes are `iid`, `dirichlet`, and `fixed_volume`. For validation sensitivity, predeclare settings and seeds and compare validation events by resolved configuration and partition hashes.

Run the calibration cases serially with `uv run --locked python scripts/calibrate.py smoke runs/calibration-smoke` or replace `smoke` with `pilot` or `threads`. Each attempt stores its manifest, partition summaries, exact indices, JSON Lines metrics, and optional model/control checkpoints under the output directory.

## Rehearsal and study

~~~powershell
$env:MPLCONFIGDIR = Join-Path $PWD '.venv/mplconfig'
uv run --locked --offline python -m scripts.rehearse runs/workflow-rehearsal
~~~

The rehearsal uses synthetic data to exercise interruption, recovery, fixture evaluation, seed-level analysis, and PNG/PDF figures. The [primary manifest](configs/primary.json) commits the roster. The run identifiers and rate selections are resolved deterministically from verified validation evidence.

After review authorizes the primary study, execute the prescribed validation selection and training from the repository root:

~~~powershell
uv run --locked --offline python -m fedlab tune --output runs/m4-development --resume
uv run --locked --offline python -m fedlab batch --manifest configs/primary.json --development runs/m4-development --output runs/m4-primary --resume --authorize-primary
uv run --locked --offline python -m fedlab status --root runs/m4-primary
~~~

The primary run evaluates validation during training. `freeze` audits the completed roster and writes a separate fixed replay plan. After separate approval, `evaluate --approve-official` replays that plan. It expects the official test images and labels archives alongside the cached training archives and verifies their published checksums. The [evaluation protocol](docs/EVALUATION_PROTOCOL.md) defines checkpoint selection and review conditions.
