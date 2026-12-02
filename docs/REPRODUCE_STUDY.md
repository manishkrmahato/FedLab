# Reproducing training and sealed evaluation

Use a clean checkout and the verified Windows x86-64 CPU lock. Install and fetch the official **training** archives using the [README](../README.md). The commands below create new training artifacts and take substantially longer than [regenerating the published analysis](../results/README.md). Use fresh output paths. Keep the checkout, lock and execution settings fixed between preflight, training and evaluation.

1. Record preflight and train the validation grid and primary roster:

   ~~~powershell
   uv run --locked --offline python -m scripts.preflight_study --output runs/reproduction/preflight.json
   uv run --locked --offline python -m fedlab tune --output runs/reproduction/development --resume
   uv run --locked --offline python -m fedlab batch --manifest configs/primary.json --development runs/reproduction/development --output runs/reproduction/primary --resume --authorize-primary
   uv run --locked --offline python -m fedlab status --root runs/reproduction/primary
   ~~~

2. Audit the complete roster and write the sealed plan. Continue only if the independent audit reports **100 completed runs**, **no errors**, and **seal_ready: true**.

   ~~~powershell
   uv run --locked --offline python -m scripts.audit_study --root runs/reproduction/primary --preflight runs/reproduction/preflight.json --output runs/reproduction/audit.json
   uv run --locked --offline python -m fedlab freeze --root runs/reproduction/primary --output runs/reproduction/evaluation-plan.json
   ~~~

3. After successful sealing, stage the two official test archives, **t10k-images-idx3-ubyte.gz** and **t10k-labels-idx1-ubyte.gz**, under **data/fashion-mnist/**. The upstream data repository supplies both archives and their published checksums. FedLab verifies the checksums when loading them. [Official Fashion-MNIST data](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)

   ~~~powershell
   uv run --locked --offline python -m fedlab evaluate --root runs/reproduction/primary --frozen runs/reproduction/evaluation-plan.json --output runs/reproduction/evaluation.json --approve-official
   uv run --locked --offline python -m scripts.audit_study --root runs/reproduction/primary --frozen runs/reproduction/evaluation-plan.json --evaluation runs/reproduction/evaluation.json --output runs/reproduction/replay-audit.json
   uv run --locked --offline python -m fedlab analyze --root runs/reproduction/primary --evaluation runs/reproduction/evaluation.json --output runs/reproduction/analysis.json
   uv run --locked --offline python -m fedlab plot --analysis runs/reproduction/analysis.json --output runs/reproduction/figures
   ~~~

The audited historical run used code revision 1731984. Fresh runs create new execution fingerprints, and a different host or thread configuration can change numerical trajectories. Historical checkpoint replay requires the original full artifacts and matching historical execution fingerprint. This release keeps the statistical reduction in a callable helper so the published tables can also be reproduced without historical checkpoints. The deployment behavior of FedLab is outside the study.
