# Benchmarking Federated Learning under Statistical and System Heterogeneity

FedLab compares FedAvg, FedProx, and SCAFFOLD in a controlled, single-host Fashion-MNIST simulation. Across 100 primary runs, fixed-volume label skew reduced FedAvg’s mean global accuracy by 5.47 percentage points and its mean worst-client accuracy by 48.00 points. SCAFFOLD improved over uniform FedAvg at 50 rounds under severe skew, but its mean accuracy was lower at the shared tensor-payload budget.

## Research objectives and findings

| Question | Main finding |
|---|---|
| How does statistical heterogeneity affect clients? | With identical client volumes, weighted FedAvg declined from **74.82% to 69.35%** global accuracy and **73.57% to 25.57%** mean worst-client accuracy. |
| What changes under aggregation-matched comparisons? | At unbalanced Dirichlet α = 0.1, SCAFFOLD improved over uniform FedAvg by **7.28 points** (descriptive paired 95% interval **3.50 to 11.06**). Its mean was 71.00% versus 70.55% for weighted FedAvg. FedProx differences were negligible at the selected coefficient. |
| What changes with client availability? | FedAvg dropout versus partial participation was **−4.55 points** at 50 attempted rounds and **+0.17 points** at the last shared 885-step budget, with a wide interval at the matched budget. |
| How do costs change the ranking? | At **81.96 decimal MB** of simulated tensor payload, SCAFFOLD averaged **61.04%** versus **63.72%** for uniform FedAvg. Pooled SGD reached 87.82% at 2,500 steps. Only the five pooled runs reached the 80% target at an observed checkpoint. |

![Test accuracy and client 10th-percentile accuracy under IID and equal-volume label skew](results/figures/06-fixed-volume.png)

![Global accuracy versus simulated tensor payload under unbalanced alpha 0.1](results/figures/03-payload.png)

Figure bars and bands represent one sample standard deviation across five seeds. In the communication figure, MiB is a binary unit. The 81.96 MB budget in the text is expressed in decimal bytes.

## Experimental setup and algorithms

The study uses 20 conditions with five paired seeds each, a 20,490-parameter CNN, ten clients, 50 attempted rounds, five local steps per responder and batch size 64. Official test evaluation occurred after the primary run audit and a separate seal. The results include 1,100 global checkpoint observations and final metrics for held-out clients. The [methodology](docs/METHODOLOGY.md) summarizes the frozen design.

- **FedAvg** uses sample-weighted responder averaging, with a uniform variant as a control.
- **FedProx** adds a proximal client objective and retains the FedAvg weighting and invitation rules.
- **SCAFFOLD** uses paper-form Option II, with responder-based model averaging and population-normalized control updates.
- **Centralized SGD** is a pooled-data reference at an equal full-participation optimizer-step budget.

## Installation and smoke experiment

The verified lock is **Windows x86-64 CPU** with CPython **3.13.1** and uv. Linux and macOS environments were outside the validation scope. From the repository root in PowerShell:

~~~powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --no-build --python (Get-Command python).Source
uv run --locked python -m fedlab prepare-data
uv run --locked --offline python -m fedlab run --config configs/smoke.toml --output runs/fedavg-smoke
uv run --locked --offline python -m pytest -q
uv run --locked --offline ruff check fedlab tests scripts
uv run --locked --offline ruff format --check fedlab tests scripts
~~~

The data command fetches and verifies only the official training archives. The smoke experiment uses a small validation-only fixture derived from these archives. Choose a fresh output directory for another smoke run.

## Reproduce the analysis or the full study

Regenerate nine primary tables and all eight figure pairs from the compact released observations:

~~~powershell
uv run --locked --offline python -m scripts.reproduce_results --input results --output runs/regenerated
~~~

The [results index](results/README.md) links the released seed data, development outcomes, resolved manifest, seal and original evidence hashes. The [full rerun guide](docs/REPRODUCE_STUDY.md) documents how to train the validation grid and primary models, audit the roster and replay the official evaluation. The analysis bundle omits the bulk checkpoint tensors and therefore cannot resume the original runs or reproduce predictions directly from saved weights.

## Repository structure

- **fedlab/** implements training, recovery, sealed evaluation and analysis.
- **configs/** contains the smoke and primary study settings.
- **scripts/** contains study diagnostics, audits and result regeneration.
- **tests/** contains analytical, reproducibility, resume and workflow tests.
- **results/** contains the compact release evidence, tables and figures.
- **paper/** and **docs/** contain the report, source and methodology.

## Limitations and report

This is a single-host simulation with five paired seeds and one dataset. Descriptive intervals are unadjusted, FedProx used a selected small coefficient, and shared-rate tuning can affect algorithm comparisons. Simulated tensor bytes are not measured network traffic. CPU thread settings affected a SCAFFOLD diagnostic trajectory, so the main experiment held them fixed.

[Research report PDF](paper/fedlab-report.pdf) · [Editable LaTeX](paper/report.tex) · [Numerical findings](docs/STUDY_EXECUTION.md) · [Mathematical specification](docs/MATHEMATICAL_SPECIFICATION.md) · [Thread-sensitivity investigation](docs/REPRODUCIBILITY.md)

Algorithm and dataset references are [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html), [FedProx](https://arxiv.org/abs/1812.06127), [SCAFFOLD](https://proceedings.mlr.press/v119/karimireddy20a.html), and [Fashion-MNIST](https://arxiv.org/abs/1708.07747). The report is an independent undergraduate project. AI-assisted tools supported implementation, drafting, and verification.
