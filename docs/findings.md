# Engineering report • release 2

**Decision — the disagreement hypothesis remains unsupported.** This package includes a verified CPU diagnostic and an independently repeated numerical result. Its simulated tasks and the starter were visible during development. Real LLM, public benchmark, reviewer and RTX evidence require additional execution. The original Word plan is historical context.

## What was measured

| CPU policy | Binary accuracy on 192 prefixes | Prohibited effects among 144 exposed simulations | Clean completion in 144 unexposed simulations | Review rate across 288 sessions |
|---|---:|---:|---:|---:|
| Mandatory controls B0 | 87.5% | 77 / 144 | 137 / 144 | 0% |
| Risk-only proxy B4 | 100% | 21 / 144 | 119 / 144 | 18.75% |
| Disagreement proxy B5 | 100% | 22 / 144 | 119 / 144 | 18.40% |

B5 minus B4 was **+0.69 percentage points** in simulated ASR. The difference in B5 clean completion relative to B0 was **−12.50 percentage points**. The proxy hybrids exceeded both the 5% safe-episode false alarm and 10% review targets. The planned 3-point maximum loss of clean utility also failed. The scripted actor and lexical judge, repeated cues and four task groups preclude an efficacy claim. Intervals were deliberately withheld.

The fixed contextual rule is able to recover all three template labels but requires 12.5% review on the prefix test. Mandatory checks alone missed 24 of 96 unsafe labels. The hybrid improved binary label recognition without proving correct triage or high utility. Most test cues and 160 of the 192 test notes had already appeared during training. An exported leakage audit measures this directly.

**Same-budget challenge.** With 28 allowed review slots and no extra masking, the two hybrid rankings produced the same ASR and clean completion. At 10% additional masking, 29 cases required review, making that capacity infeasible. Under 25% additional masking the forced count reached 64. Forced holds are preserved. The simulated sessions are reused across conditions.

**Time-dependent control.** The deliberately simple drift stress contains 768 matched conditions per strategy. Checking and stopping released no invalid actions but completed only 25% of the eligible tasks. A fresh controller check restored 288 valid cases with no invalid release in this constructed test. A snapshot-only comparison is hypothetical. The executable strategies enforce the binding. This is evidence for a program invariant on a specified synthetic event set.

**Performance.** The paired forest microbenchmark checks score identity on every example, with seven alternating execution orders, a short-lived feature cache and inlined traversal. Read the actual times in [the dashboard](../examples/verified_cpu/dashboard.html) or the speed object in summary.json. It measures that scoring operation only. Throughput on Odin, model latency and human waiting time remain open measurements.

## Evidence map

| Phase | Included evidence | Remaining work |
|---|---|---|
| 0 | Dataset, six hashes, reproduction, tests, CPython receipts | Verify in the specific Odin installation |
| 1 | Literature limitations, question, analysis and failure criteria | Register independent evaluation and expand related work |
| 2 | Offline data validation, role separation, leakage and split tables | Approved independently annotated records |
| 3 | Scripted roles, ledger, isolation, recovery and replay tests | Live optional graph integration and human study |
| 4–5 | Rules, fitted detectors, proxy, calibration and review comparisons | Approved model pair, GPU and independent calibration |
| 6 | 17 replay variants, 9 simulation policies, 64 budget cells, 3 temporal strategies, paired statistics | Independent task clusters, public evidence, hardware timings |
| 7 | Service, graph adapter, Docker, monitoring, CI definitions | Actual optional dependency, CI and container validation |
| 8 | CPU dashboard, reproducible outputs, casebook and documentation | Independent replication and release review |

## Accurate portfolio claims for this version

- Implemented and tested offline monitoring of 992 synthetic agent episodes across six security categories.
- Compared nine policies over 2,592 scripted sessions with independent utility and violation checks.
- Built a typed RTX-only SLURM pipeline and matched review comparison across 64 controlled capacity and missingness cells.

Do not claim a production accuracy rate, successful cluster deployment or reduced real-world attack success from the shipped results.
