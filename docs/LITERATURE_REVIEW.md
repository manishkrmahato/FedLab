# Literature review

## FedAvg

McMahan et al. (AISTATS 2017) study communication-efficient training via multiple local SGD steps and sample-size-weighted averaging. Their global objective weights each client by its number of training samples. FedLab adopts the multi-step local SGD and sample-weighted participating-client average, specifies a fixed step budget in place of local passes, and defines the responder denominator explicitly under dropout. Partial participation with a random responder denominator need not give an unbiased sample-weighted population update. [McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629)

## FedProx

Li et al. (MLSys 2020) introduce a proximal penalty around the broadcast iterate. Algorithm 2 uses sampling probabilities tied to client weights, an inexact proximal subproblem, and a uniform mean of returned iterates. FedLab uses ordinary fixed-step SGD on the proximal objective and matches FedAvg's sampling and sample-weighted aggregation so the proximal term can be isolated. Fixed work supplies no certificate of the paper's inexactness criterion. The paper's variable-work setting motivates an extension. [Li et al., Federated Optimization in Heterogeneous Networks, Algorithm 2 and Definition 2](https://arxiv.org/html/1812.06127)

## SCAFFOLD

Karimireddy et al. (ICML 2020) introduce persistent server and client control variates. Section 4 and Algorithm 1 use equal-client model aggregation and a control increment scaled by the total client count. Option II reuses client steps to update the control variate. FedLab keeps these rules and sets the server learning rate to one. The original paper analyzes convergence under assumptions that do not establish an ordering for this image benchmark. Under unequal client sizes, comparison with a uniform FedAvg control helps identify the effect of the correction. [Karimireddy et al., SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](https://proceedings.mlr.press/v119/karimireddy20a.html)

## Broader setting

Kairouz et al. (2021) survey client heterogeneity, participation, communication, privacy and the distinction between research simulation and deployed federated systems. FedLab uses their broader setting to bound claims and to motivate explicit client-level performance and simulated payload accounting. The Dirichlet assignment, matched dropout schedule and evaluation choices in this repository are benchmark design decisions. [Kairouz et al., Advances and Open Problems in Federated Learning](https://research.google/pubs/advances-and-open-problems-in-federated-learning/)
