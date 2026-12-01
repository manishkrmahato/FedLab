# CPU numerical reproducibility

## Controlled diagnostic

The full-participation seed-101 Fashion-MNIST validation run was repeated in two fresh processes at each of four and eight intra-op threads. Both settings used float32, one inter-op thread, plain SGD, deterministic PyTorch algorithms, and oneDNN. The comparison verified identical initialized parameters, zero initial controls, official training archive fingerprints, partition and validation indices, minibatch stream hashes and order, invitations, responses, step counts and learning rates. FedAvg and FedProx provided controls. [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.10/notes/randomness.html)

| Measurement | SCAFFOLD, 4 versus 8 threads |
|---|---:|
| Initial parameter maximum absolute difference | 0 |
| First minibatch logit maximum absolute difference | $6.71 \times 10^{-8}$ |
| First minibatch scalar loss difference | 0 |
| First minibatch gradient maximum absolute difference | $3.54 \times 10^{-8}$ |
| First post-update parameter maximum absolute difference | $7.45 \times 10^{-9}$ |
| First client model delta maximum absolute difference | $2.76 \times 10^{-7}$ |
| Round 1 global model maximum absolute difference | $2.98 \times 10^{-8}$ |
| Round 1 server control maximum absolute difference | $5.40 \times 10^{-8}$ |
| Round 12 global model maximum absolute difference | 0.383 |
| Round 12 server control maximum absolute difference | 0.796 |

Fresh repeats matched all traced tensors and validation records within each thread setting. Final validation accuracy was 66.52% at four threads and 55.18% at eight threads. Crossed replay of the two round-12 models at both evaluation thread counts preserved each model's accuracy. The accuracy difference was already present in the trained states.

The first-minibatch float64 gradient differed by $2.78 \times 10^{-17}$ between thread settings. The float32 gradients were each within $5.55 \times 10^{-8}$ maximum absolute difference of the float64 reference on the same input values. Turning off oneDNN reduced the float32 gradient difference to $7.45 \times 10^{-9}$ and left a measurable logit difference. FedAvg and FedProx showed the same initial float32 gradient difference as SCAFFOLD. Their round-12 accuracy changed by 0.017 and 0.133 percentage points respectively in these runs.

Transplanting the four-thread round-1 SCAFFOLD model and controls into the eight-thread continuation changed the round-12 model by 0.0308 maximum absolute difference and changed accuracy from 55.18% to 56.08%. A continuation using the native eight-thread round-1 state reproduced the original eight-thread trajectory exactly at round 12. This directly shows amplification of a small input-state perturbation at fixed execution settings. The trace localizes the initial divergence to CPU forward computation before the first control update. It supports thread-sensitive floating-point execution followed by trajectory amplification. The first differing kernel and the contribution of each later update remain unresolved. One seed and learning-rate setting establish the mechanism in this diagnostic and leave its prevalence unmeasured. [PyTorch numerical accuracy guidance](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)

## Frozen execution settings

Use the locked Windows x64 CPU environment with PyTorch 2.10.0+cpu and Torchvision 0.25.0+cpu, deterministic algorithms enabled, oneDNN enabled, float32 model and optimizer state, eight intra-op and one inter-op threads, serial clients, and zero data-loader workers. Eight threads were chosen for verified repeatability and throughput. On the matched FedAvg calibration they took 0.586 seconds per round, compared with 0.820 at four threads. Validation accuracy served only as a diagnostic. The run manifest fingerprints the host, code and locked environment. Mixing execution fingerprints in a study is disallowed.

Reproduce the diagnostics from the repository root with the official training archives cached:

~~~powershell
uv run --locked --offline python -m scripts.diagnose runs/reproduce-diagnostic
uv run --locked --offline python -m scripts.diagnose runs/reproduce-diagnostic --followup
~~~
