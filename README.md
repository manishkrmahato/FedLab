# FedLab

FedLab simulates federated learning on Fashion-MNIST. It studies how differences in clients’ data and availability affect model accuracy, performance on individual clients, and the amount of data exchanged during training.

## Study design

The study ran 20 conditions with five paired seeds each. Federated runs used a 20,490-parameter CNN, ten clients, and 50 attempted rounds, with five local updates per responder. The official test set was opened after the training audit and evaluation seal.

- **FedAvg** averages returned updates by client sample count. A uniform variant gives each responder equal weight.
- **FedProx** adds a proximal term to local training and uses the same invitation and weighting rules as sample-weighted FedAvg.
- **SCAFFOLD Option II** uses control variates, uniform model averaging over responders, and a server control update normalized by the client population.
- **Pooled SGD** provides a centralized reference with the same optimizer-step budget as full participation.

## Main findings

- With equal client sizes, label skew reduced sample-weighted FedAvg’s global accuracy from **74.82% to 69.35%** and its mean worst-client accuracy from **73.57% to 25.57%**.
- Under severe unbalanced skew (α = 0.1), SCAFFOLD exceeded **uniform FedAvg** by **7.28 percentage points** at 50 rounds (descriptive paired 95% interval **3.50 to 11.06**). Mean accuracy was 71.00% for SCAFFOLD and 70.55% for **sample-weighted FedAvg**.
- At the shared **81.96 MB** simulated payload budget, SCAFFOLD averaged **61.04%** and uniform FedAvg averaged **63.72%**. For FedAvg, dropout reduced accuracy by 4.55 percentage points at 50 attempted rounds. At the last shared budget of 885 optimizer steps, the observed difference was +0.17 points (−5.59 to +5.92).

![Global and lower-tail client accuracy for IID and fixed-volume label skew](results/figures/06-fixed-volume.png)

![Global accuracy by simulated tensor payload under severe unbalanced label skew](results/figures/03-payload.png)

Bars and bands show one sample standard deviation across five seeds. The payload plot uses binary MiB. The shared budget above uses decimal MB.

## Install and run

The lock was verified on Windows x86-64 CPU with CPython 3.13.1 and uv. From the repository root in PowerShell:

~~~powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --no-build --python (Get-Command python).Source
uv run --locked python -m fedlab prepare-data
uv run --locked --offline python -m fedlab run --config configs/smoke.toml --output runs/fedavg-smoke
uv run --locked --offline python -m pytest -q
~~~

The data command fetches and verifies the official training archives. The smoke run uses a small validation-only fixture. Use a fresh output directory for each run.

## Reproduce the results

~~~powershell
uv run --locked --offline python -m scripts.reproduce_results --input results --output runs/regenerated
~~~

This rebuilds nine tables and eight figure pairs from the released observations. The [results index](results/README.md) lists the data and audit records. The [full rerun guide](docs/REPRODUCE_STUDY.md) covers training, auditing and sealed evaluation. The release omits the original checkpoint tensors.

## Limitations

The study uses one dataset, one host, and five paired seeds. Intervals are descriptive and unadjusted. FedProx’s near-zero endpoint difference applies to the chosen coefficient and shared federated learning rate. Communication costs count simulated tensor bytes. A SCAFFOLD diagnostic was sensitive to CPU thread count, which was held fixed in the primary study.

## Report

[Research report (PDF)](paper/fedlab-report.pdf) · [LaTeX and build instructions](paper/README.md) · [Methodology](docs/METHODOLOGY.md) · [Detailed findings](docs/STUDY_EXECUTION.md) · [Literature and primary sources](docs/LITERATURE_REVIEW.md)

FedLab is an independent undergraduate research project. AI-assisted tools supported implementation, writing, and verification.

## License

The source code is distributed under the [MIT License](LICENSE). Manish Mahato retains copyright in the research report, its LaTeX source, and the research figures. Those materials are excluded from the MIT license.
