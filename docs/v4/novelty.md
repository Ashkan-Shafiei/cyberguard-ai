# What does a paid observation buy?

An audit of feedback in budgeted reference repair. CyberGuard AI V4 · December 2026.

**Candidate contribution.** A read can both repair a field and reveal information about another field. The study distinguishes those two functions by holding the first reads fixed, masking the change indicator only for the allocator, and separately exchanging the last allocation across matched simulations. The exchange preserves exact source usage and dispatch counts. Disjoint pairs of replicas allow a negative control that still works when the two field values are deliberately drawn from different replicas. A reverse exchange can manufacture a sizeable apparent interaction even with identical work. An action-level accounting identity predicts its direction.

This is a specific experimental design and analysis for shared reference repair. No priority claim, empirical claim about live agents, or new guarantee for arbitrary adaptive optimizers follows.

## Relationship to prior work

| Prior art | What is established | What this experiment isolates |
| --- | --- | --- |
| [Breese and Heckerman, Decision-Theoretic Troubleshooting](https://arxiv.org/abs/1302.3563) | Diagnosis, experiment and repair have a long decision-theoretic history. | Each paid operation changes several proposals and part of the future information set. |
| [Golovin and Krause, Adaptive Submodularity](https://arxiv.org/abs/1003.3967) | Adaptive decisions and guarantees for greedy selection under specified assumptions. | Signed interactions allow complementarity. We include adaptive greedy and assert no such guarantee here. |
| [Church, Systematic Effect of Random Error in the Yoked Control Design](https://pubmed.ncbi.nlm.nih.gov/14199645/) and [Molnar et al., Conditional Subgroup Approach](https://arxiv.org/abs/2006.04628) | Matched exposure controls and the risks of ignoring dependence in permutation comparisons have clear precedents. | Exchange only the final source set. Identify exactly which hidden innovation can be shared by a donor and the recipient's unread field. |
| [Zavattari, Tommasi and Prencipe, One Human, N Agents](https://arxiv.org/abs/2607.28317) | Fixed budgets, correlated confidence and misallocation of human audits. | Four shared reads per batch of forty. A read may return many fields. A changed value is an observation about a remaining error. |
| [Zhang et al., CASEL](https://arxiv.org/abs/2610.36570) | Consequence-aware selection of interventions under uncertainty and evidence freshness. | Fix exposure to the same set of interventions across paired replicas and change only who receives each final allocation. |
| [Santos-Grueiro, Temporary Authority, Permanent Effects](https://arxiv.org/abs/2607.10487) and [Park et al., HALO](https://arxiv.org/abs/2607.27636) | Commit-time binding, freshness and localized dependency checks. | Keep these engineering controls constant. An authorized write can still contain an incorrect pair. |
| [Zanolini, Correlated Failures of AI Approval Monitors](https://arxiv.org/abs/2610.29178) | Shared information can make monitor decisions dependent. | The relevant dependence is between proposed fields and their underlying updates. There is no monitor vote. |

These are targeted comparisons of primary records and abstracts. Some papers are recent preprints. The list is neither an exhaustive systematic review nor an independent novelty determination. The [V3 literature review](../v3/literature_review.md) gives broader context.

## Selection rule and its limits

Let l and r be mismatch probabilities, q the probability either is wrong, and a and b the success probabilities of the two sources. With unit cost for a bad pair and half a unit for a hold, the allocator uses

- L₀ = q
- Lₗ = a r + (1−a)/2
- Lᵣ = b l + (1−b)/2
- L₂ = (1−ab)/2.

This assumes independent service availability before a read, accurate trusted replies, fixed deadlines and a common authorization mechanism. Downstream grant changes can affect achieved loss. The score is a surrogate before those events. For binary source choices u and v, gain is

`(L₀−Lₗ)u + (L₀−Lᵣ)v + (Lₗ+Lᵣ−L₀−L₂)uv`.

Adding terms over rows gives 12 linear and 36 pair coefficients. Perfectly linked errors with reliable reads can make a first repair alone worthless while two repairs have value. The interaction can also be negative with imperfect availability. No diminishing-returns premise is required. Enumerate 495 sets, take the best immediate pair contained in the winning set and then reoptimize conditional on the paid answers. This solves each static selection exactly. The first pair is a heuristic for a two-stage decision problem. No claim is made that it optimizes future information value.

If the left field changed, the conditional risk on the right is p₁₁/(p₁₀+p₁₁). If it did not, use p₀₁/(p₀₀+p₀₁). The right-to-left update is symmetric. Status uses the same service outcomes and withholds this change information only from the selection step. Both actuators actually repair every successful read. Thus the main contrast measures the incremental value of conditioning under this particular decision rule. It includes possible changes in field counts. The donor contrast separately matches those counts exactly across simulations.

## Why the negative control needs four replicas

For each generating context U, including the hidden exposure, grant clocks and service delays, draw four independent pairs of updates A, B, C, D. Coupled worlds are AA, BB, CC, DD. The first letter supplies the left update and the second the right update. Crossed worlds are AB, BA, CD, DC. The permutation exchanges right columns within each dyad and preserves all realized field marginals. It need not preserve the number of bad pairs.

Suppose AB reads left A. Its own change flag is uninformative about unread right B conditional on U. A reserve choice imported from BA can use left B, which may be highly informative about right B. A reserve choice imported from CD shares no such update. The disjoint exchange maps replicas 1↔3 and 2↔4. The reverse exchange maps 1↔2 and 3↔4. Only decisions move. The actuator keeps local values, timers, grant state and receipts. These are control policies available in a simulator.

### A finite counterexample

Give each draw one independent fair bit, used as both of its field errors. Read the left field and buy the right field exactly when the left changed. Otherwise spend the reserve on an irrelevant source. Assume success and eligibility. Over all 16 equally probable four-bit assignments, the Feedback minus donor wrong-write differences are as follows.

| Pair formation | Disjoint donor | Reverse donor |
| --- | ---: | ---: |
| Coupled | −0.25 | −0.25 |
| Crossed | 0 | +0.25 |

For example, a reverse donor in the crossed world buys the right field exactly when that field is wrong. The recipient acting alone misses it with probability one quarter. This analytic example is checked by exhaustive enumeration in [audit.py](../../v4/audit.py). It is separate from the measured rates.

## Action-level decomposition

Condition on U. For a row with exactly one successful first request and no first failure, define E as its eligibility through the common gate including allowed recovery. Let H be the indicator that the reserve includes the other field's source, and Y the actual error of that unread field before repair. The wrong-write indicator is E(1−H)Y because a failed reserve read forces a hold. For a donor d, the exact difference in a replica i is

`E (H_d(i) − H_i) Y_i`.

Summing over a permutation cancels any constant subtracted from all four Y values for this row. This gives a centered, paired identity even when a source affects many rows. Rows with both fields requested or with a failed first request have zero paired difference. Initially untouched rows can contribute sampling noise. They have zero expected difference under the conditional independence assumptions below. All contributions use the full slot denominator.

Let I be the first observed change, p its generating probability given U, and c the conditional covariance of the two changes before crossing. For binary I the conditional mean of its paired update is exactly its marginal mean plus `(I−p)c/[p(1−p)]`. Assume 0 < p < 1. Conditional on U, other rows' innovations are independent of this row. The optimizer ignores changes on fully repaired rows. The distribution of the vector of relevant first flags is the same under either pairing. A disjoint donor sees independent innovations with this same distribution.

Write `S = E × Cov(H,I | U) × c/[p(1−p)]`, with E the eligibility indicator. Substituting the conditional mean in the paired identity yields the following expected contributions per one-read row.

| Formation | Own minus disjoint | Own minus reverse |
| --- | ---: | ---: |
| Coupled | −S | −S |
| Crossed | 0 | +S |

In the crossed reverse case, the association is between the donor's I and the recipient's Y. This exchanges the correlated term from the second summand of the identity to the first. Consequently the reverse interaction has twice the expected magnitude of the disjoint interaction for this simulator. The sign of S depends on how H responds to I. No monotonicity of the optimizer is assumed. The half-crossed check uses the assigned formation for each row.

Estimate Cov(H,I | U) using the mean of H(I−p) over replicas, with known p. For the mixture process c is the mixing probability times min(l,r)−lr. For a common Poisson clock of rate h and individual rates s,t, c = exp(−s−t−h)(1−exp(−h)) when any positive count changes a field. In the simulator values wrap modulo 97. Each marginal error of this approximation is bounded by the Poisson tail above 96 events at rate 1.5, below 10⁻¹³⁰ by the Chernoff bound. The audit checks the rate bound. The analytic calculation uses the generator only after decisions are sealed. It is an expectation estimate with its own sampling variability.

This identity can fail with additional shared latent variables omitted from U, cross-row shocks conditional on U, side channels through fully read values, a donor-dependent gate, or policies using unobserved values. Exact workload agreement alone is insufficient. Neither the negative control nor the analytic estimator establishes external validity.

## What remains open

The switch uses only selected, observed pairs and charges a separate warm-up cost. It can miss a change in association or become stale. Repeated warm-up under nonstationarity, variable query costs, sources with correlated failures, workloads beyond twelve sources and real adjudication are future studies. Existing external records must establish the two reference values, available paid responses, time order, authorizations and actual post-state to support this exact outcome. A binary attack label alone cannot do so.
