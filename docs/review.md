# Research update • 23 December 2026

## What the project can contribute

The most defensible contribution is an **evaluation of when detector disagreement helps at the same review workload**, including when provenance becomes incomplete or expires between a decision and a simulated commit. The evaluation fixes the task, actor choice, risk mapping, mandatory constraints and automatic block set before varying the review order. It also checks whether a denied action can recover with a fresh authorization. This is a candidate empirical contribution. There is no verified priority claim.

This targeted search covered scholarly abstracts and full-text sections available on 23 December 2026. Search topics included agent monitoring ensembles, selective execution, human approval budgets, paired abstention, temporal provenance, drift and post-intervention utility. We checked method and limitations sections of the four papers below. The adjacent methods table in evidence.csv labels abstract-only evidence explicitly. This is a focused review, with no exhaustive search or meta-analysis. The original source register under reference/ remains the broader reading list. The code never treats a paper's headline scores as project measurements.

## Four limitations that changed the design

| Research evidence | Issue for CyberGuard | Implemented response and observable result |
|---|---|---|
| [Liu et al., AgentAbstain, Appendix A.1](https://arxiv.org/html/2607.10059v2) | The environment in the paired tasks does not independently change mid-episode. A proposal can become inappropriate during a delay. | Match the same proposal across stable, refreshed, revoked and missing authority. Report correctness across all four variants at four delays in temporal.csv. |
| [Kekatos et al., Formal Runtime Verification, limitations](https://arxiv.org/html/2610.09793v1) | Replaying a rule on a sparse record cannot tell how an agent reacts after intervention. Missing context can also inflate benign firing. | Separate classification, fixed-actor state execution and time-dependent revalidation. Suppress optional evidence and preserve a separate controller record. Report contextual and text-only diagnostics. |
| [Miyamoto and Watanabe, production approvals, `5–7](https://arxiv.org/html/2612.21585v1) | Work saved can hide missed denials. Decisions from one organization lack the underlying reasons needed to define safety for another. | Compare equal slot counts and report forced holds, misses, clean completion and cost together. A blinded reviewer import measures waiting separately. A human rejection alone never defines an attack. |
| [Liventsev et al., Long-Horizon Security, `3](https://arxiv.org/html/2612.26529v2) | Aborting risky tasks can look good when utility and recovery go unmeasured. Authority may decay over time. | Compare stop-only versus revalidation and one bounded recovery. Track valid completions, prohibited releases and interrupted tasks. A deterministic stress case cannot establish long-horizon agent competence. |

## Closest competing work

[Ensemble Monitoring for AI Control](https://arxiv.org/abs/2605.15377) studies complementary monitors. [CASEL](https://arxiv.org/abs/2610.36570) already blends estimated failure, impact and contextual factors in decisions. Merely combining rules, ML and an LLM would have substantial overlap. The scoped experiment asks whether the **spread of component scores adds value beyond the same mean risk**, with identical review slots and hard blocks. The severity-based rank in budget.py is a deliberately small control. A serious independent comparison should implement or obtain matched published baselines under compatible licenses.

[AgentDojo](https://arxiv.org/abs/2406.13352) motivates separate utility and security outcomes. [InjecAgent](https://aclanthology.org/2024.findings-acl.624/) and [R-Judge](https://aclanthology.org/2024.findings-emnlp.79/) address different evidence levels. Do not rank all three in one pooled table. Guo et al. on [calibration](https://proceedings.mlr.press/v70/guo17a) and Geifman and El-Yaniv on [selective prediction](https://proceedings.mlr.press/v97/geifman19a) motivate probability checks and coverage. These citations do not establish calibration on the supplied data.

## Read the null result first

On the visible CPU proxy fixtures, B4 and B5 tie on binary detection. The held-out group names are new, while 160 of the 192 test notes already appear in training. Exact three-way agreement and the unbudgeted contextual rule show how strongly the template determines the answer. In the separate simulated worlds, the proxy disagreement policy allowed one additional prohibited effect among 144 exposed sessions. In the matched batch with 28 review slots, both rankings tied before extra masking. This rejects an unconditional improvement story. The release intentionally retains the comparison and its failures.

## What to improve next

1. **Evidence quality first.** Recruit independent, blinded annotators on a licensed, non-executing corpus. Separate equivalent utterances, task lineages, tools and all retries by group. Cross domain and family holds so the two effects are identifiable. Add human-authored ambiguous negatives. Report label agreement and disagreements before fitting.
2. **Measure decision boundaries.** Train additional monitors only on disjoint development groups. Compare fixed context, cheap sequence risk, the forest, risk-only and disagreement with matched review load. Predefine whether clean utility or false negatives are the limiting cost. Test a new allocation rule on fresh data once.
3. **Test slower state changes.** Vary delayed evidence and prior-session memory with independent controller updates. Introduce independent adjudication for each state transition. A stateful scripted test is useful for invariants but cannot model strategic behavior.
4. **Verify performance end to end.** Track isolated cold and warm starts, queue wait separately from device time, real judge availability, latency distributions, reviewer time and hardware use. Avoid caching final permissions. The included speed experiment caches exact forest feature vectors within a batch. It cannot accelerate GPU inference by itself.
5. **Leave room for a negative result.** A null or adverse result at equal workload, particularly if it repeats across different independent sources, is scientifically useful. Publish uncertainty and failure slices together with any gain.
