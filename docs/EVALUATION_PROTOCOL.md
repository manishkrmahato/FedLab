# Evaluation protocol

## Predictions and client outcomes

Evaluate the broadcast model in inference mode with deterministic order and no gradient recording. During development, tuning and frozen training, evaluate only global validation. The separate final replay uses the official test set at units 0, 5, 10, ..., 50, covering the originally scheduled checkpoints. The primary endpoint is the fixed last checkpoint, unit 50 or centralized step 2,500. Evaluate each real client holdout once at that endpoint using the same global model and disjoint local holdout. Replay runs outside the timed training trajectory.

The freeze command verifies the complete approved roster, a common execution fingerprint, all run manifests and retained artifact hashes. It records a fixed checkpoint selection and the exact manifest and plan fingerprints. Official replay requires an explicit approval flag and revalidates the frozen evidence before opening the official test archive. The rehearsal stage accepts only fixture replay. An incomplete primary roster blocks official evaluation pending review, and validation-only analysis can still report attrition.

- Global accuracy is the total correct count divided by the number of examples. Global loss is cross-entropy summed by example and divided by the example count. Use argmax with lowest class index on exact ties.
- Compute global macro F1 as the mean of the ten per-class values $2\mathrm{TP}/(2\mathrm{TP}+\mathrm{FP}+\mathrm{FN})$ using a global confusion matrix. Use zero when a denominator is zero. Persist counts and aggregate metrics.
- Compute each client's held-out accuracy from its own denominator. Report all client scores and sample counts, the equal-client mean, the minimum, and the 10th percentile using linear interpolation at index $0.1(N-1)$ in the sorted list. Also give the example-weighted client holdout accuracy as a secondary summary. At $N=10$, the lower tail depends heavily on two clients. A smaller holdout increases sampling noise and this should remain visible.
- The pooled baseline can be evaluated against each frozen client holdout partition. Its global test result is counted once per seed.

Export fitting and holdout label histograms and sample counts for each client. Quantify realized fitting label skew using total variation from the pooled fitting label distribution, half the sum of absolute class-proportion differences, and summarize the distribution over clients. Report the accepted partition attempt and client-size range alongside this measure.

## Drift and stability

For accepted updates $\Delta_i=y_i^K-w_t$, define $\bar\Delta=|A_t|^{-1}\sum_{i\in A_t}\Delta_i$. Primary drift is $\sqrt{|A_t|^{-1}\sum_{i\in A_t}\|\Delta_i-\bar\Delta\|_2^2}$, computed in float64 on flattened updates. This is a dispersion proxy in parameter units. Also log the equal-client mean of $\|\Delta_i\|_2$, which measures movement from the broadcast and helps interpret methods that shrink all updates. Dispersion is missing when fewer than two updates are accepted. Use the mean over eligible rounds per run, and report eligibility counts. The primary drift contrast uses full participation to keep responder composition fixed.

Use the names update dispersion and model displacement in results. Both are observable proxies and do not directly measure the theoretical client drift in the original analyses.

Define stability as the mean positive decline in global accuracy between consecutive scheduled checkpoints, including round 0. Report its raw percentage-point scale alongside the full trajectories. Use attempted rounds to reach a predeclared global 80% accuracy threshold as a descriptive convergence measure. After protocol freeze, find the first observed checkpoint at or above the target. Record nonattainment at the final attempted round and report the number of runs reaching the target. Do not impute a time or interpolate between checkpoints.

## Cost accounting

Count attempted rounds, successful aggregate updates, invitations, responders and drops. A failed run retains the counters and artifacts known at failure. Report realized local optimizer steps (including any wasted optimizer steps in an extension) and processed examples, counting repeats. With batch size 64, all primary optimizer steps process 64 examples. The count matches gradient workload across the same model and batch size but does not capture extra tensor operations, so report wall time independently.

Primary communication is simulated dense float32 tensor payload sent with per-client unicast accounting. Count the actual tensor element count times element size for each logical send. FedAvg and FedProx upload the model delta; SCAFFOLD uploads model and control deltas. Downlink sends the model and, for SCAFFOLD, the current server control. Controls are never transmitted to noninvitees. If the model has $P$ scalar parameters, let $L=4P$ bytes:

| Method | Round downlink | Round uplink |
|---|---:|---:|
| FedAvg or FedProx | $M L$ | $\lvert A_t\rvert L$ |
| SCAFFOLD | $2 M L$ | $2\lvert A_t\rvert L$ |
| Centralized SGD | 0 | 0 |

For the specified CNN, the analytical count is $P=20{,}490$ and $L=81{,}960$ bytes. As a future accounting fixture, a round with five invitees and three responders transmits 655,680 bytes for FedAvg and 1,311,360 bytes for SCAFFOLD. Check both directions, including zero uplink when all invited clients drop. Client sizes are registered simulator metadata. Exclude IDs, framing, serialization headers, metadata, retransmissions, multicast savings and checkpoint traffic. Sum uplink and downlink per round and cumulatively, with direction-specific totals retained. The byte count does not measure network traffic. The centralized reference belongs on the compute plot and has no federated byte trajectory.

Use a monotonic clock to record local training plus round orchestration time, and separate durations for dataset setup, validation, checkpoint writes and final evaluation. Also report observed end-to-end host wall time with phase boundaries and retry status. Time runs serially, record thread settings and peak working set, and interpret wall time as simulator runtime on the measured host.

## Summaries and comparisons

For each run, persist round-0, intermediate and final observations. Use final fixed-budget checkpoints for primary endpoint accuracy and lower-tail comparisons. Plot accuracy against attempted rounds, cumulative optimizer steps, and cumulative bytes. For cost-domain comparisons use the latest recorded checkpoint whose cost is at most the target budget, breaking duplicate costs by latest checkpoint. Mark the resulting step function explicitly and avoid extrapolation. For all-run overlays and paired estimates, define the common cost range from the observed support of the relevant complete seed pairs and disclose truncation and contributing counts. State the cost grid and endpoint choice in the report. Show individual trajectories along with seed summaries.

The independent unit is the seed block, with common split membership and independent partition, initialization and schedule streams. Summarize scalar outcomes across seeds using the mean, sample standard deviation and every seed's value. For primary paired contrasts calculate per-seed differences $d_s$ and report $\bar d \pm t_{m-1,0.975}\,s_d/\sqrt m$ for $m\ge2$ complete pairs. Mark the interval as approximate at five seeds and conditional on completion if attrition occurred. Report paired counts, missingness and failure types. With fewer than two pairs report observations without an interval. Intervals are descriptive and pointwise. Multiple endpoints and curve checkpoints do not establish simultaneous coverage. Within-seed rounds, clients and checkpoints are correlated and never enter the seed-level interval as independent replicates. Summarize failed and incomplete runs separately and qualify any conclusion that depends on selective survival.
