# Methodology

FedLab is a single-host, serial Fashion-MNIST simulation. The primary study compares weighted FedAvg, matched-aggregation FedProx, and SCAFFOLD. The severe-skew comparison includes uniform FedAvg as an aggregation control, and pooled SGD supplies the centralized reference.

## Frozen experiment

| Item | Setting |
|---|---|
| Fitting, validation, client holdout | 48,000, 6,000, 6,000 disjoint official training examples |
| Global evaluation | Separate 10,000-example Fashion-MNIST test split |
| Primary and development seeds | 201–205 and 101–102, respectively |
| Model | CPU float32 CNN with 20,490 trainable parameters |
| Federated work | 10 clients, 50 attempted rounds, five updates per responder, batch size 64 |
| Client availability | 10 or five invited clients. The dropout arm uses probability 0.25 before local computation. |
| Optimizer | Plain SGD. Local rate 0.03, FedProx μ = 0.01, SCAFFOLD server rate 1, pooled rate 0.10. |
| Numeric settings | Deterministic algorithms, oneDNN, eight intra-op threads, one inter-op thread, no loader workers |
| Evaluation schedule | Eleven global checkpoints, final-checkpoint client holdouts, no test-based selection |

The 20 conditions have five paired seeds each. Within each seed, compatible comparisons share initialization, partitions, invitation permutations, and availability draws. Fixed-volume skew and IID both assign 4,800 fitting and 600 holdout examples to every client. The unbalanced Dirichlet generator changes both class composition and client size.

FedAvg weights returned updates by client sample count. FedProx uses the same server weighting and invitation rule, while adding a proximal term to its fixed-step client solver. SCAFFOLD uses Option II with a responder mean for the model and the full-population denominator for the server control. [Algorithm equations and adaptations](MATHEMATICAL_SPECIFICATION.md)

## Metrics and boundaries

Primary accuracy uses the final sealed checkpoint. Condition summaries and paired 95% Student *t* intervals use five seeds. These intervals are descriptive and unadjusted for multiple comparisons. Client-tail measures average a within-seed client percentile or minimum over the five seeds. Update dispersion and displacement are empirical proxies in parameter L2 units.

Optimizer steps and examples are realized counters. Processed-example totals can count the same fitting sample more than once. Payload counts model and, where applicable, control tensors broadcast to invitees and uploaded by responders. One model vector occupies 81,960 bytes. Decimal MB equals 1,000,000 bytes, while MiB equals 1,048,576 bytes. This accounting excludes physical transmission overhead.

Cost-matched comparisons use the latest recorded checkpoint within each budget and stay inside common observed support. The 80% target uses the first observed crossing. Target cost is undefined for runs that did not reach 80% at a recorded checkpoint.

The selection record retains the two nonfinite development trials. The primary provenance records the checkpoint recovery. [Design and selection procedure](EXPERIMENTAL_DESIGN.md) · [Evaluation protocol](EVALUATION_PROTOCOL.md) · [Public evidence](../results/README.md)
