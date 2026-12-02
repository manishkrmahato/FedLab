# Audited research results

This directory contains results from the sealed official replay of the 100-run study. It has no fixture observations.

| File | Contents |
|---|---|
| [Resolved manifest](manifest.json) | Trial IDs, seeds, selected configurations and fingerprints |
| [Selection](selection.json) and [development trials](tables/development-trials.csv) | Validation-only decisions and all 34 outcomes, including two nonfinite failures |
| [Evaluation plan](evaluation-plan.json) | Seal, run identities, manifest hashes and frozen checkpoint units |
| [Observations](observations.json) | 100 run records with 1,100 global observations, endpoint client counts, partition summaries and realized work |
| [Provenance](provenance.json) | Input checksums, original audit and evidence hashes, recovery record and reconciled totals |
| [Numerical tables](tables/) and [figures](figures/) | Nine tables derived from the primary observations, the development table, and eight vector PDF and PNG figure pairs |

The official replay audited 1,000 run-specific client denominators and 200 additional pooled-reference denominators. The run-specific counts are in the public observations. The supplemental pooled-reference views, raw evaluation artifact, full logs and checkpoint tensors are retained locally. The public bundle reconstructs the published tables and figures. It cannot reconstruct predictions from model weights or resume the historical runs.

## Regenerate tables and figures

From the repository root after the locked installation:

~~~powershell
uv run --locked --offline python -m scripts.reproduce_results --input results --output runs/regenerated
~~~

The command rechecks input hashes, rebuilds analysis summaries, writes nine primary CSVs and renders all eight figure pairs. The development trial CSV records validation evidence directly. Figure bands and bars are one sample SD, while paired intervals live in the tables. PNG content is deterministic on the verified host. PDF metadata can vary between builds.
