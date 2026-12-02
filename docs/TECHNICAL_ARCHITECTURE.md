# Technical architecture

The CPU engine runs in one process with one reusable CNN. A standalone run reads a TOML configuration, uses the official training archives, and reports global validation metrics. Study commands also support batches, checkpoint recovery, and sealed official test evaluation.

| Module or directory | Responsibility |
|---|---|
| configs/ | Smoke and calibration settings and the primary study manifest. |
| fedlab/config.py, __main__.py | Resolve and validate a run, configure deterministic CPU execution, and select its output location. |
| fedlab/data.py, partition.py | Verify Fashion-MNIST archives, allocate stratified pools and client indices, and export distribution summaries and hashes. |
| fedlab/models.py, training.py | Seeded CNN, copying of parameters, keyed batch generation, and plain local or centralized SGD. |
| fedlab/algorithms.py, simulation.py | Snapshot and proposal tensors, proximal and control-variate flows, invitation and availability, server aggregation, and directional payload accounting. |
| fedlab/metrics.py | Global accuracy, loss and macro F1, client summaries, update dispersion and displacement. |
| fedlab/experiment.py, runtime.py | Serial validation-only runner, manifests, checkpoints, metrics, and Windows memory and wall-time observations. |
| fedlab/study.py, artifacts.py | Resolve manifests from validation evidence, enforce run identity and batch settings, continue interrupted runs, and audit artifacts. |
| fedlab/final_evaluation.py, analysis.py, figures.py | Seal and replay fixed checkpoints, report seed-level estimates, and export PDF and PNG figures. |
| scripts/ | Run CPU calibration, numerical diagnostics, validation horizon checks and the synthetic rehearsal. |
| tests/ | Analytical, conservation, schedule, payload, recovery, evaluation isolation, analysis and rendering tests. |

The local solver copies broadcast parameters into a scratch CNN and trains serially. The round collects detached update vectors. Aggregation validates the proposals and constructs the next snapshot without mutating the previous one. Centralized SGD uses the same model, batch and evaluation functions on the union of fitting indices.

The CNN takes a batch of 1×28×28 images and produces ten logits per example. The first padded 3×3 convolution uses 16 filters, ReLU and 2×2 max pooling. The second uses 32 filters with the same kernel, activation and pooling. Flatten the resulting 32×7×7 activations into a linear classifier. Both convolutions and the classifier use biases. The model has 20,490 trainable float32 parameters, 81,960 payload bytes, and about 1.03 million forward multiply-accumulates per example before activation and pooling operations. There are no mutable buffers or pretrained weights.

Each attempt writes a manifest containing the resolved configuration, code and lock hashes, Git status, dataset identity, partition hash, initialized parameter hash, RNG scheme, CPU settings, resource snapshots, and outcome. Partition files contain exact indices and label histograms. JSON Lines events record validation and directional payload, consumed work and time by unit. Train archives and run artifacts stay under ignored data/ and runs/ directories.

The research runner retains 11 atomic checkpoints per run, at units 0, 5, 10, ..., 50. Each saves model and controls, counters, the next deterministic stream position implied by the current unit, the committed event prefix, and config, execution, partition and dataset fingerprints. Resume checks the saved checkpoint and prefix, archives the previous manifest and full event log, and restores the last committed scientific state. Work after that boundary is replayed. Completed runs are audited and skipped. Training duration reflects the reconstructed logical trajectory. Attempt history separately retains recorded wall time and marks unavailable wall time after a hard interruption.

Plan and run locks prevent concurrent duplicate writes in a study directory. The batch pins its resolved manifest and execution fingerprint. The artifact audit checks the expected file inventory, file hashes, checkpoint roster, config identity and cumulative step/payload counts. Successful and attempted federated rounds are distinct from centralized step blocks. The final replay opens the official test archive only through explicit approval on a complete, frozen primary roster.

The uv configuration is environment-only with a Windows x86-64 lock. The module entry point runs directly from the repository root. A different platform or backend requires a separately verified environment.
