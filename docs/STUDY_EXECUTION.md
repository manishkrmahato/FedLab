# FedLab primary study findings

## Provenance and scope

The primary study ran the versioned 100-run Fashion-MNIST roster from training checkpoint 1731984, using five paired seeds (201 to 205). Validation selection used separate seeds 101 and 102. The frozen environment was CPU-only float32 PyTorch with eight intra-op threads, one inter-op thread, deterministic algorithms, oneDNN, serial clients and zero data-loader workers. The added audit and export scripts did not change the training code or configuration.

All 100 primary runs completed. The α=0.1 SCAFFOLD run for seed 205 recovered from its committed round-35 checkpoint after the original process stopped. The archived attempt contained a round-36 event, which was outside the committed prefix. The runner recomputed that uncommitted work and finished with the same configuration and seed. No primary scientific failures occurred.

All 34 development trials were attempted, with 32 complete and two SCAFFOLD losses becoming nonfinite at local rate 0.10. The earlier failure at that setting remains part of the pilot record. The stability rule limited the eligible shared rates to 0.01 and 0.03. Selection used shared local rate 0.03, FedProx μ=0.01 and centralized SGD rate 0.10. The exploratory SCAFFOLD screen favored server rate 1.5 (75.14% mean final validation accuracy versus 73.48% at 1). The primary roster used its predefined server rate of 1.

The training audit verified the entire roster, the partition and paired initialization fingerprints, all 1,100 checkpoints, the expected evaluation units, and the work and payload counters. It independently reconstructed invitations and availability from the recorded seeds. The largest absolute server-control deviation from the mean of stored SCAFFOLD client controls was $7.75 \times 10^{-8}$. The official archive files were absent during training and its audit. The seal was established before both official archives were downloaded and checked using their published MD5 hashes and local SHA-256 fingerprints. Sealed replay evaluated 1,100 global checkpoints and verified 1,000 run-specific client denominators and 200 additional pooled-reference client denominators.

## RQ1. Statistical heterogeneity

All reported accuracy differences are percentage points. The intervals below are descriptive paired 95% Student *t* intervals using five seeds. The comparison uses the fixed round-50 checkpoint.

| Weighted FedAvg condition | Test accuracy, mean ± SD | Macro F1 | Global loss | Mean client 10th percentile | Mean worst-client accuracy |
|---|---:|---:|---:|---:|---:|
| IID | 74.82 ± 0.81% | 0.7382 | 0.7043 | 74.26% | 73.57% |
| Dirichlet α=0.5 | 73.24 ± 0.93% | 0.7247 | 0.7523 | 65.96% | 61.85% |
| Dirichlet α=0.1 | 70.55 ± 1.27% | 0.6864 | 0.8278 | 50.32% | 33.65% |
| Fixed-volume α=0.1 | 69.35 ± 1.36% | 0.6668 | 0.8662 | 43.75% | 25.57% |

Compared with IID, unbalanced α=0.1 reduced weighted FedAvg accuracy by 4.27 points (95% interval −5.14 to −3.40) and the mean client 10th percentile by 23.94 points (−35.84 to −12.04). Client fit sizes ranged from 858 to 13,740 across seeds. This partition changes both client label composition and client volume.

The fixed-volume α=0.1 comparison held every client's fitting and holdout counts at 4,800 and 600, respectively. Compared with IID, it reduced weighted FedAvg accuracy by 5.47 points (−7.67 to −3.27) and the client 10th percentile by 30.51 points (−44.43 to −16.59). Both comparisons show that global accuracy can conceal larger shifts in client outcomes. The two skew generators yielded mean client label total variation of 0.7012 and 0.7081, respectively. Their different assignments prevent estimating a pure size-imbalance effect by subtracting their outcomes.

## RQ2. Client drift mitigation

With μ=0.01, the four full-participation FedProx versus weighted FedAvg contrasts ranged from −0.002 to +0.004 points in mean test accuracy. For unbalanced α=0.1, the paired difference was −0.002 points (−0.020 to +0.016). Mean update dispersion decreased slightly from 0.3159 to 0.3157 parameter L2 units. This supports little endpoint difference for the selected coefficient and budget.

Against aggregation-matched uniform FedAvg under unbalanced α=0.1, SCAFFOLD raised final mean accuracy from 63.72% to 71.00%, a difference of 7.28 points (3.50 to 11.06). Mean macro F1 rose from 0.5977 to 0.6963 and the mean client 10th percentile rose by 15.19 points (5.05 to 25.34). Mean update dispersion was 0.2033 versus 0.3020, and mean model displacement was 0.1944 versus 0.3003. The gap against weighted FedAvg was much smaller in this condition (71.00% versus 70.55%). Aggregation changes in that comparison limit attribution to the correction.

With equal client sizes under fixed-volume α=0.1, SCAFFOLD gained 3.52 points over the matched FedAvg baseline (1.21 to 5.83) and lowered mean update dispersion by 0.0615 L2 units. On IID data, the accuracy difference was +0.13 points (−0.38 to +0.64), while dispersion was 0.0084 L2 units higher. Update dispersion and model displacement are empirical proxies. They do not directly measure the theoretical client drift.

## RQ3. Simulated client availability

At α=0.5, the full, partial and dropout conditions used 2,500, 1,250 and a mean of 936 optimizer steps, respectively. Mean processed examples were 160,000, 80,000 and 59,904.

| Method | Full accuracy | Partial accuracy | Dropout accuracy | Dropout minus partial, paired 95% interval |
|---|---:|---:|---:|---:|
| FedAvg | 73.24% | 70.36% | 65.80% | −4.55 pp (−8.60 to −0.50) |
| FedProx | 73.23% | 70.35% | 65.81% | −4.55 pp (−8.61 to −0.49) |
| SCAFFOLD | 73.31% | 73.32% | 71.74% | −1.58 pp (−4.35 to +1.19) |

At the last common observed budget of 885 steps, dropout minus partial was +0.17 points for FedAvg (−5.59 to +5.92), compared with −4.55 points at equal attempted rounds. SCAFFOLD was +2.12 points at that step budget (0.56 to 3.68), versus −1.58 points at round 50. These contrasts use the latest recorded checkpoints within each budget. They show why round-matched differences cannot be attributed to dropout apart from work reduction.

## RQ4. Communication and computation

At 50 full-participation rounds, FedAvg and FedProx used 81,960,000 simulated bytes per run and SCAFFOLD used 163,920,000. At the common 81,960,000-byte budget under α=0.1, SCAFFOLD at round 25 averaged 61.04%, compared with uniform FedAvg's 63.72% at round 50. The paired difference was −2.68 points (−6.36 to +0.99). SCAFFOLD's final-round advantage therefore depended on the budget used for comparison.

At 2,500 steps, pooled SGD reached 87.82% mean test accuracy (SD 0.23 points), macro F1 0.8770 and loss 0.3423. It led IID FedAvg by 13.00 points at the same number of steps (12.20 to 13.81). Its own selected learning rate and access to pooled data are part of this reference condition. The five pooled runs reached the 80% target at the first observed checkpoints between 250 and 750 steps. None of the 95 federated runs reached 80% at a recorded checkpoint. No artificial communication cost was assigned to those runs.

## Runtime, negative results and limitations

The primary audit totaled 207,790 logical optimizer steps, 13,298,560 processed examples counting repeats, and 8,502,858,240 simulated payload bytes over 4,750 successful federated rounds. The logical training times sum to 31.77 minutes and available per-run wall measurements sum to 39.23 minutes. The resumed batch's measured elapsed time was 21.92 minutes, including verification of completed runs. A complete wall-clock record for the killed first batch is unavailable. Validation tuning took 22.24 minutes and sealed replay took 11.22 minutes. Raw primary and development artifacts occupied 396.96 MiB and 119.77 MiB, respectively.

FedProx's near-zero endpoint changes, SCAFFOLD's higher IID dispersion and the failure to reach 80% in any federated cell are negative or limiting results. A small proximal coefficient and the shared local rate may have constrained differences. This is a hypothesis because the primary study did not independently tune all algorithms. The CPU thread diagnostic showed large trajectory sensitivity at local rate 0.10. The primary study used one thread configuration and does not establish cross-backend robustness. Host timing is observational and includes changes in machine conditions during serial execution. The study uses one dataset, five paired seeds, simulated availability and tensor-byte accounting. It supplies no evidence about real network traffic or production deployment. Paired intervals are descriptive and unadjusted across comparisons.

## Local evidence

Figure means use five seeds per condition. Shaded regions and endpoint error bars represent one sample standard deviation on either side of the mean. The plotted client points are descriptive, with one marker for each seed's client 10th percentile. The paired 95% intervals are in the numerical tables. Cost curves hold the latest observed checkpoint and end at observed support.

- [Frozen evaluation plan](../runs/m4-results/evaluation-plan.json)
- [Sealed test and holdout replay](../runs/m4-results/evaluation.json)
- [Independent primary audit](../runs/m4-audit/primary-audit.json)
- [Independent replay audit](../runs/m4-audit/evaluation-audit.json)
- [Seed-level and paired analysis](../runs/m4-results/analysis.json)
- [Regenerable result tables and benchmark inventory](../runs/m4-results/tables)
- [Eight research figures in PNG and PDF](../runs/m4-results/figures)

Use fedlab's analyze and plot commands with the preserved primary and sealed evaluation artifacts. The audit and table exports are reproducible through scripts/audit_study.py and scripts/export_results.py. The raw artifacts stay local for review.
