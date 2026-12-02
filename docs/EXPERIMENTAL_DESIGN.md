# Experimental design

## Data and controls

Use Fashion-MNIST's official training and test splits. From the 6,000 training examples per label, use a single fixed stratified split of 4,800 for fitting, 600 for global validation and 600 for client holdout, giving totals of 48,000, 6,000 and 6,000. Use split seed 20261201. Store index hashes and preserve membership across all configurations. The official 10,000-example test set stays sealed during calibration and tuning. Assign fitting and client holdout examples to clients as specified in the [mathematical specification](MATHEMATICAL_SPECIFICATION.md). All methods see the same fitting examples across the entire design, and paired algorithms share client-level assignments. [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)

Use a fixed CPU-friendly float32 CNN. Apply two blocks of padded 3×3 convolution with bias, ReLU and 2×2 max pooling. The output widths are 16 and 32. Flatten and apply a biased linear classifier to 10 logits. Convert uint8 pixels to float32 in [0,1] by dividing by 255. Use no augmentation, normalization using fitted statistics, dropout layers or batch normalization. Use the framework's seeded layer defaults and persist the initialized parameter hash. Reuse that state within a seed across methods. Keep independently keyed RNG streams for partition proposals, model initialization, invitations, availability and batches. Key local batches by seed, round and client so changes in earlier invitations do not shift later draws. Persist the generator identifiers and accepted partition hash.

## Smoke and calibration protocol

After review, run synthetic CPU unit fixtures and a tiny Fashion-MNIST subset smoke with 5 clients, 3 rounds and 2 steps, exercising all methods and an injected no-responder round. Verify data conservation, holdout isolation, aggregation, restart equivalence and logged counters. Use an isolated smoke split derived from the fitting pool only. Smoke runs are excluded from research results.

Time one full-participation pilot per federated method and one centralized reference on the real fitting/validation pools with pilot seed 101. Also time partial participation with dropout for SCAFFOLD to capture overhead at lower work. Start with 4 intra-op threads, one inter-op thread, zero DataLoader workers and serial clients. For a short repeatable training block, compare 2, 4 and 8 intra-op threads using the same work. Select the fastest stable setting and repeat the full pilot there. Use 2 warm-up and 10 measured rounds per federated cell, with equivalent full-FL step blocks for the centralized pilot. Collect per-round durations, validation and checkpoint time, peak process working set, disk usage and completed client steps. Freeze backend and thread settings before primary runs.

Start with $B=64$, $K=5$ steps per responder and $R=50$ attempted rounds. Using measured median and p90 times, project per-cell and total duration, including tuning, scheduled evaluation and checkpoint overhead. Scale partial-cell work using its measured pilot and responder counts. Include estimated replay and artifact storage, and record uncertainty in extrapolation. Proposed start gates are at most 12 host-hours for the primary matrix plus tuning and evaluation, at least 2 GiB free workspace disk after projected artifacts, and no sustained paging under the measured workload. If the gates fail, reduce $R$ uniformly in multiples of five or renegotiate the compute budget if a shorter trajectory cannot answer convergence questions. Freeze and document the final choice while test data are sealed. Evaluate round 0, every five rounds and the final round.

Use native float32 CPU with eight intra-op threads, one inter-op thread, deterministic PyTorch algorithms, oneDNN enabled, serial clients and zero worker processes. The selection is based on within-setting repeatability, numerical verification and runtime. Pilot accuracy played no part in that choice. [Reproducibility evidence](REPRODUCIBILITY.md)

The seed-101 horizon validation used all 50 units at local rate 0.03. Under full participation, validation accuracy at round 20 ranged from 69.87% to 71.20% across the three federated methods and ended between 72.93% and 73.93%. Checkpoints captured both improvement and later declines. Partial and dropout SCAFFOLD used 1,250 and 915 steps, respectively, compared with 2,500 under full participation. The higher-rate SCAFFOLD diagnostic at 0.10 deteriorated to 10.93% at round 15 and failed on nonfinite loss during round 19. Preserve the 50-round endpoint as an informative fixed budget. It does not establish convergence. If a qualifying method shows continued improvement near round 50 in validation, consider a labeled 100-round extension for that condition and its matched control, with the same seed roster.

The updated serial projection is 1.47 to 1.56 host-hours and about 530 MiB of run artifacts for 100 primary and 34 development runs. It uses 50-unit median and p90 timing scenarios at eight threads, measured checkpoint storage, a scaled allowance for final replay, and two minutes for setup, audits and reporting. Partial and dropout timing uses matched SCAFFOLD observations as proxies for the other methods. Reserve 2.5 host-hours and 0.6 GiB. The longest successful validation run took 38.24 seconds and peak process working set remained under 407 MiB. Available system memory and paging warrant a fresh launch check.

## Validation-only tuning

Use two development seeds (101, 102), distinct from analysis seeds, and the same frozen budget as primary. Rank shared local rates {0.01, 0.03, 0.1} using weighted FedAvg on IID and Dirichlet α=0.5 with full participation (12 trials). Require the corresponding SCAFFOLD configuration to complete 50 rounds with no nonfinite losses or states at server rate 1 on both seeds under Dirichlet α=0.5 (6 stability trials). Use the best-ranked eligible rate. Independently rank centralized SGD over the same rate grid (6 trials). At the selected shared rate, rank FedProx μ over {0.01, 0.1, 1.0} on full-participation α=0.5 (6 trials). Compare SCAFFOLD server rates {0.5, 1.0, 1.5} in the same condition, reusing the selected rate's two stability-screen runs at server rate 1 (4 new exploratory trials). The horizon failure motivated the stability screen before selection. It covers these development settings and leaves risk under other seeds and skew conditions.

Rank eligible settings by mean final validation accuracy, then by lower mean validation cross-entropy, then by smaller parameter value. A confirmed nonfinite SCAFFOLD failure makes the corresponding candidate ineligible and remains part of the recorded evidence. A missing run, interruption or other failure blocks automatic selection for review. Verify all 34 trial outcomes and fingerprints before resolving the primary manifest.

The primary comparison shares the selected local rate across all federated methods, includes the selected proximal coefficient and uses paper-aligned SCAFFOLD server rate 1. The exploratory server-rate ranking is recorded separately and does not feed into the primary runs. A comparison with algorithm-specific local-rate tuning would be a separately labeled extension and would require an equal development budget per method. Centralized SGD has its own selected rate.

## Primary matrix

Use five independent seeds (201–205), paired across cells. Statistical and systems blocks share the α=0.5 full baseline. The count below excludes development and smoke runs.

| Block | Partition | Clients / invited | Dropout | Methods | Cells |
|---|---|---|---|---|---:|
| Statistical | IID, Dirichlet α=0.1 and 0.5 | 10 / 10 | 0 | Weighted FedAvg, matched FedProx, SCAFFOLD | 9 |
| Participation | Dirichlet α=0.5 | 10 / 5 | 0 | Same three methods | 3 |
| Dropout | Dirichlet α=0.5 | 10 / 5 | 0.25 | Same three methods | 3 |
| Aggregation control | Dirichlet α=0.1 | 10 / 10 | 0 | Uniform FedAvg | 1 |
| Constant client volumes | Fixed-volume Dirichlet-derived α=0.1 | 10 / 10 | 0 | Weighted FedAvg, matched FedProx, SCAFFOLD | 3 |
| Pooled reference | Same pooled fit throughout | Not applicable | Not applicable | Centralized SGD | 1 |

The reviewed manifest enumerates 20 cells and exactly 100 primary runs, with five paired seeds per cell. The centralized run performs 2,500 optimizer steps and processes 160,000 training examples per seed. Save it every 250 steps from step 0 through step 2,500. It supplies a pooled reference once per seed. Partial participation and dropout use realized step and example counters. At each matched budget use the latest recorded checkpoint on each trajectory, with common support across the paired seeds.

The primary matrix allocates the 15 runs previously considered for α=1.0 to fixed-volume skew. Preflight checks every paired seed for exactly 4,800 fitting and 600 holdout examples per client in both fixed-volume and IID. Weighted and uniform FedAvg are algebraically identical with these equal fitting counts. At unbalanced Dirichlet α=0.1, use the explicit uniform FedAvg control to isolate SCAFFOLD's correction. At unbalanced α=0.5, interpret between-method comparisons as complete algorithm comparisons and within-method availability contrasts as policy effects. The three fixed-volume comparisons use the same verified IID budgets and report realized label skew after projection. [Machine-readable primary manifest](../configs/primary.json)

## Proposed extensions

These proposals were outside the primary study. The proposed design uses the same five analysis seeds for each selected block, with new namespace keys for dataset and client-count changes. Each block would require a feasibility check and contrasts specified before evaluation.

| Extension | Selective cells | Purpose |
|---|---|---|
| Client count | 5 and 20 clients, α=0.5, full participation, all three federated methods. Add 50 only after feasibility review. | Assess client granularity. Per-round work changes with client count, so report matched-cost comparisons and any differences in partition acceptance. |
| Milder skew | 10 clients, full participation, Dirichlet α=1.0, all three methods. | Add a point to the unconstrained skew gradient if warranted. |
| Solver sensitivity | 10 clients, full participation, α=0.1, weighted FedAvg, matched FedProx and SCAFFOLD with equally sized validation tuning searches. | Check sensitivity to shared-rate tuning and document any departures from the primary estimand. |
| Availability stress | 10 clients, α=0.5, 5 invited, all three federated methods. Compare one preregistered failure or variable-work model to the existing primary baseline. | Explore late failures with wasted work or unequal compute. Re-specify work, accounting and state transitions first, including the validity of any SCAFFOLD changes. |
| Dataset transfer | CIFAR-10, 10 clients, IID and α=0.5, full participation, all three federated methods plus a pooled reference. | Test a second dataset only after a separate CPU or validated accelerator pilot. Use a common RGB CNN, a fixed stratified training split and a frozen held-out protocol. [CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar.html) |

Preserve failures, interrupted attempts and retried runs under stable seed/config IDs. A technical retry uses the same input artifacts and records lineage. Divergence is a reported outcome. Never replace an unfavorable seed with a new seed.
