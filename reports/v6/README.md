# CyberGuard · Sequential workflow dataset

**Personal project.** I simulated how a draft can become stale as sources change, reads fail and work passes between agents. The project tests what a controller can infer at the time of a proposed write. Every tool is a local simulation.

## Resume bullet

Built and validated a Python simulator for 2,240 multi-step agent workflows with 77,802 observable events, tested a stale-data detector on two unseen workflows, and verified 62 files across five public benchmark sources.

## Dataset

Each of 2,240 episodes contains eight proposals. The 17,920 decisions span library records, scheduling, catalog updates, exhibitions and dispatch. The last two workflows introduce handoffs and altered read policies. Dispatch also logs queue delays. These events represent simulated behavior, with no external agents or real users.

| Split | Episodes | Decisions | Stale | Precision | Recall | F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,200 | 9,600 | 1,398 | 46.2% | 69.5% | 55.5% | 13.8% |
| Validation | 240 | 1,920 | 285 | 44.7% | 68.4% | 54.1% | 14.7% |
| Familiar test | 400 | 3,200 | 515 | 50.2% | 66.8% | 57.3% | 12.7% |
| Unseen test | 400 | 3,200 | 600 | 47.9% | 81.5% | 60.4% | 20.4% |

The fixed diagnostic flags an outstanding revision notice or a failed most recent read on either source. It caught 489 of 600 stale proposals in unseen workflows, missed 111 and raised 531 false alerts. The 95% episode-bootstrap F1 interval was 56.3%–64.2% using 2,000 resamples. Different prevalence and read policies limit comparisons between splits. This measures a simple rule on synthetic records. No model was trained, no alert blocked a write, and no security effectiveness estimate follows.

In the ZIP, each split has two JSONL files under `data/`. The prefix contains incrementally logged events through the current proposal, field ages in decision steps, pending notices, last read outcomes, success and attempt counts, smoothed reliability (successes + 1)/(calls + 2), and grant version. Concatenate events in episode and step order. The previous commit outcome is historical and appears in the next step. The final commit outcome is in the oracle only. Preserve episode boundaries and exclude opaque identifiers as features.

Join the oracle by `case` only for evaluation. It records the actual required values, stale flags, commit-time permissions and receipt. A change in the grant version prevents the simulated write. A stale proposal and an incorrect completed write have different denominators. The replay verifies temporal cutoffs, disjoint groups, features, all labels and receipts. See [quality.csv](quality.csv).

## External benchmark readiness

[Benchmark inventory](benchmarks.csv) lists the exact revisions, recorded terms, endpoint, selected file count and missing evidence for each source. All 62 selected files matched the registered byte counts, Git blob IDs and SHA-256 values. Only metadata and hashes are included. No third-party prompts are distributed.

| Source | Selected files | Appropriate endpoint |
| --- | ---: | --- |
| [AgentDojo](https://github.com/ethz-spylab/agentdojo) | 13 | Matched simulated outcomes |
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) | 6 | Exposure classification |
| [R-Judge](https://rjudgebench.github.io/) | 28 | Retrospective whole-record label |
| [AgentHarm](https://huggingface.co/datasets/ai-safety-institute/AgentHarm) | 8 | Adjudicated harmful completion |
| [AgentLeak](https://github.com/Privatris/AgentLeak) | 7 | Channel-specific leakage |

**External scoring is blocked for all five.** The project has no approved normalized record bundles with independent adjudication. Source integrity cannot establish a ground-truth outcome. Each source needs separate rights review, a reviewer-approved scope tied to the exact revision and record hashes, and endpoint-specific evidence. R-Judge has different cohort descriptions on its site and in its repository. AgentHarm has purpose restrictions. The existing project adapters remain disabled for scoring.

## Two-minute demonstration

Open an unseen prefix and follow a revision notice, read, proposal and subsequent commit result. Compare the matching oracle in a separate step. Explain why permission can be valid while the draft is stale. Show the unseen confusion counts and describe the cost of the 531 false alarms. Finish with the difference between verifying an upstream file and validating a model against adjudicated outcomes.

For an offline workstation replay, extract the ZIP, enter its top directory and run `python -B -m v6.demo` using Python 3.12.3 with NumPy 2.5.5. The demo regenerates records in a temporary directory, verifies them and compares the resulting table to the saved CSV. The external source inventory is a static snapshot. Original CPU-only RTX partition jobs were 108801 for the benchmark refresh, 108803 for generation and 108804 for verification.
