# Mathematical specification

## Risk and solver

Let $N$ be the total client count, $D_i$ the training indices on client $i$, $n_i=|D_i|>0$, and $n=\sum_i n_i$. Define

$$
F_i(w)=\frac{1}{n_i}\sum_{j\in D_i}\ell(w;x_j,y_j),\qquad
F_{\mathrm{pool}}(w)=\frac{1}{n}\sum_i n_i F_i(w).
$$

The loss is cross-entropy on logits, averaged by example. Centralized empirical risk minimization targets $\min_w F_{\mathrm{pool}}(w)$ and uses finite-budget minibatch SGD, $w\gets w-\eta_{\mathrm{central}}g_{\mathrm{pool}}(w)$. $g_{\mathrm{pool}}$ is the mean gradient of $B$ independent uniform draws with replacement from the pooled training indices. No validation or test examples enter this pool.

Each method starts with the same float32 parameters $w_0$ in a seed block. Each responder starts from a private copy $y_i^0=w_t$ and uses exactly $K\geq1$ batches of $B$ examples sampled uniformly with replacement from $D_i$. Denote the batch gradient by $g_i(y; b_{t,i,k})$. The local step size $\eta_\ell>0$ is constant within a run. Use plain SGD and no weight decay, momentum, clipping, mixed precision, or learning-rate schedule. The model has trainable parameters and no mutable buffers. Server model step size is one for primary experiments. Compute reductions in ascending client-ID order. Reject nonfinite values or incompatible shapes without committing a partial round. The optional epoch budget uses whole, independently shuffled passes over the local data with a shorter final batch when necessary. Label this variable-step design separately, and use its actual executed $K_i$ for Option II.

## Invitations and dropout

With $1\le M\le N$, take the first $M$ clients from an independent per-round uniform permutation of all $N$ clients as invitation set $S_t$. Each has inclusion probability $M/N$. Broadcast to every invitee. Pre-generate independent availability uniforms $U_{t,i}\in[0,1)$ for every client and round and define the responders $A_t=\{i\in S_t:U_{t,i}\ge q\}$ for dropout probability $q\in[0,1]$. A non-responder receives the broadcast, performs zero local steps and sends no upload. Never replace a failed responder. At $q=0$, all invitees respond. If $A_t$ is empty, log the attempted round and downlink, leave model and controls unchanged, and advance the round index. No-op rounds consume the round budget. Algorithm comparisons share these streams. Lower-invitation settings use a prefix of the same permutations.

## FedAvg

For $k=0,\ldots,K-1$, take $y_i^{k+1}=y_i^k-\eta_\ell g_i(y_i^k;b_{t,i,k})$. For nonempty $A_t$,

$$
w_{t+1}=w_t+\sum_{i\in A_t} \frac{n_i}{\sum_{j\in A_t} n_j}(y_i^K-w_t).
$$

This normalizes by training samples on responders, even when batches contain repeated samples. The uniform FedAvg control substitutes $1/|A_t|$ for the displayed weights.

## FedProx with matched aggregation

Replace the local objective with $H_i(y;w_t)=F_i(y)+\frac{\mu}{2}\|y-w_t\|_2^2$, $\mu\ge0$. The local SGD update is

$$
y_i^{k+1}=y_i^k-\eta_\ell\big[g_i(y_i^k;b_{t,i,k})+\mu(y_i^k-w_t)\big].
$$

Use the FedAvg invitation and sample-weighted responder rules. Keep $w_t$ frozen as the proximal center for all $K$ steps. Li et al. sample clients according to weights and uniformly average the returned solutions in Algorithm 2. FedLab changes sampling and aggregation to match FedAvg and uses an explicit work budget in place of certifying a relative-gradient tolerance. [FedProx, Algorithm 2](https://arxiv.org/html/1812.06127)

## SCAFFOLD, Algorithm 1 Option II

Initialize server control $c_0$ and every persistent client control $c_{i,0}$ to zero. For each responder, use the old controls for every local step, then propose a control update:

$$
\begin{aligned}
y_i^{k+1}&=y_i^k-\eta_\ell[g_i(y_i^k;b_{t,i,k})+c_t-c_{i,t}],\\
c_i^+&=c_{i,t}-c_t+(w_t-y_i^K)/(K\eta_\ell),\\
\Delta w_i&=y_i^K-w_t,\qquad \Delta c_i=c_i^+-c_{i,t}.
\end{aligned}
$$

For nonempty $A_t$, use equal-client model aggregation with $\eta_g=1$ by default and a population-normalized server control update. Positive alternative $\eta_g$ values are available for validation-only sensitivity:

$$
w_{t+1}=w_t+\frac{\eta_g}{|A_t|}\sum_{i\in A_t}\Delta w_i,\qquad
c_{t+1}=c_t+\frac{1}{N}\sum_{i\in A_t}\Delta c_i.
$$

Commit $c_{i,t+1}=c_i^+$ only for accepted responders and retain all other client controls. This gives $c_t=N^{-1}\sum_i c_{i,t}$ up to rounding. Option II telescopes to the mean of the $K$ stochastic gradients along the local path and requires no additional gradient pass. The population update is distinct from the responder model mean. The base risk is the uniform client mean $N^{-1}\sum_i F_i(w)$ under the paper's formulation, which differs from the pooled risk with unequal $n_i$. Dropout adopts FedLab's responder semantics while retaining the paper's aggregation on that set. [SCAFFOLD, §4 and Algorithm 1](https://proceedings.mlr.press/v119/karimireddy20a/karimireddy20a.pdf)

## Partitions

Split the official training indices into global fitting, validation and client holdout pools by fixed per-class shuffles and quotas. Use these same global pools across all conditions and seeds. The official test split remains global and disjoint. Allocate fitting and client holdout indices using independent class-wise shuffles from their respective pools.

- **IID reference.** In each pool and class, split the shuffled indices as evenly as possible over all clients. If the class count is $Na+r$ with $0\le r<N$, give each client $a$ examples and assign one extra to each of the first $r$ clients in a seeded permutation specific to that pool and class. This is an approximately IID label-balanced reference with stratification.
- **Dirichlet label skew.** For each class $\ell$, draw $p_\ell\sim\mathrm{Dirichlet}(\alpha\mathbf{1}_N)$ independently. In each pool and class with $m_\ell$ examples, allocate $\lfloor m_\ell p_{\ell i}\rfloor$ to each client and distribute remaining counts by descending fractional remainder, breaking exact ties by ascending client ID. Use the same $p_\ell$ for fitting and client holdout, with disjoint indices. Re-draw all class proportions when any client has fewer than 64 fitting or 30 holdout examples. Use at most 1,000 deterministic attempts and record the accepted attempt, or fail the seed condition explicitly. Apply the same minima as a validity check to IID. Report realized label and size distributions because class-wise remainder rounding and rejection condition the generator.
- **Fixed-volume label skew.** Draw and share the same class-wise proportions as above. For each pool, require divisibility by $N$ and a per-client quota at least the minimum. Scale the positive class-by-client matrix alternately to the class totals and equal client quotas. Floor the scaled entries and solve a bounded bipartite transportation problem for the residual row and column sums, preferring larger fractional remainders. Integer margins and the transportation constraint matrix permit integral increments. Check integrality and both exact margins after solving. Fail explicitly if capacity, projection, or integer allocation checks fail. The resulting distribution is a Dirichlet-derived allocation conditioned by exact quotas. Report its realized skew.

## Numerical validation to implement

Use CPU float64 analytical fixtures with an initial absolute and relative tolerance of $10^{-12}$ for small scalar equations. Check float32 fixtures separately with declared tolerances (start at absolute $10^{-6}$ and relative $10^{-5}$ for small well-conditioned cases).

| Component | Independent check |
|---|---|
| Central SGD and cross-entropy | On $F(w)=\frac12(w-3)^2$, $w_0=0$ and $\eta=0.1$, the first two full-gradient iterates are 0.3 and 0.57. Equal logits on 10 classes give mean loss $\log 10$ and each gradient row before batch reduction equals uniform probabilities minus its one-hot target. |
| FedAvg | For two clients with risks $\frac12(w-1)^2$ and $\frac12(w-3)^2$, sample counts 1 and 3, $w_t=0$, $\eta_\ell=0.1$ and $K=2$, local outputs are 0.19 and 0.57 and the weighted result is 0.475. One full-gradient step with all clients equals the pooled gradient step. |
| FedProx | In the same two-step fixture at $\mu=1$, local outputs are 0.18 and 0.54 and the weighted result is 0.45. Verify the gradient of the proximal term by finite differences, the zero center gradient, the $\mu=0$ reduction to weighted FedAvg, and equality of first steps for any $\mu$. |
| SCAFFOLD | With both clients active from zero controls in that fixture, $w^+=0.38$, updated controls are −0.95 and −2.85, and $c^+=-1.9$. With only client 1 active from initialization, $w^+=0.19$, client 2's control remains zero, and $c^+=-0.475$. From that partial state, activate only client 2 and verify its first local iterate is 0.5185, its second is 0.81415, and $c^+=-1.797875$. Check the telescoping identity and population mean after every round. |
| Data and schedule | Prove index conservation, cross-pool disjointness, repeatability, exact class-count and IID balance rules, fit/holdout minima and deterministic exhausted-attempt failure. Use known permutations and uniforms to assert nesting, boundary behavior, all-drop identity and accounting. |
| State isolation | Rejected or dropped results cannot mutate server or client state. Verify no storage aliasing between broadcast state and local models, and replay across checkpoint and uninterrupted runs. |
