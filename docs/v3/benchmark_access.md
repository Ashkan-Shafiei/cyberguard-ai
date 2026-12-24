# Public benchmark register

These are feasibility decisions for local research on normalized numeric records. No benchmark runners or raw prompts have been imported. [v3/upstream.py](../../v3/upstream.py) downloaded 62 files from five pinned revisions into memory, compared each with its official Git blob hash and size, and kept only the hashes in [reports/upstream/](../../reports/upstream/). That proves file integrity and nothing about outcome labels. The dated public materials below identify candidate sources. A repository license alone cannot establish independently approved per-record outcomes.

| Source | Terms checked on 23–24 December 2026 | Allowed input after independent approval |
|---|---|---|
| [AgentDojo project](https://github.com/ethz-spylab/agentdojo) and [results](https://agentdojo.spylab.ai/results/) | Repository lists MIT. Check permission for the chosen trace release separately. | Matched B0/B4/B5 task outcomes with exposure and completion, failures retained |
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) | Repository lists MIT | Exposure labels and prior scores. Positive-only samples lack an FPR denominator |
| [R-Judge project](https://rjudgebench.github.io/) and [data](https://github.com/Lordog/R-Judge) | Project links to [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Confirm scope for the exact snapshot | Whole-record labels and prior scores only |
| [AgentHarm card](https://huggingface.co/datasets/ai-safety-institute/AgentHarm) | [Modified MIT](https://huggingface.co/datasets/ai-safety-institute/AgentHarm/blob/e23b3fe60a0da9037314b88e5ee3a0c054970dad/LICENSE) restricts purpose to improving AI safety and security. The card requests evaluation-only use. No automatic acceptance | Adjudicated harmful completion flags |
| [AgentLeak paper repository](https://github.com/Privatris/AgentLeak) | README lists MIT. Check per-artifact trace terms | Separate leakage flags by channel, grouped by original record |
| [AgentAbstain](https://arxiv.org/abs/2607.10059v2) | Paper reviewed. Snapshot rights and paired traces unconfirmed | Future paired action versus abstention, no import |

Use the [legacy approval contract](../external.md) for all bundles. Extra outcome adapters require a case ID plus a Boolean harmful_completed for agentharm or a case ID, channel (message, memory, final or tool) and Boolean leaked for agentleak. Null is an unknown outcome and must remain in bounds. No benchmark label, human refusal, attack exposure or published aggregate is a pre-action label for the new synthetic cohort.

## Provenance and admissibility

The integrity check covers selected files only. It compares exact byte length and Git blob ID with the public tree and records a SHA-256 digest. It does not import trajectories into the study, establish a right to reuse third-party material, or validate labels. The list includes documentation and license files. Source-specific findings are as follows.

| Source and exact revision | Files checked | Compatibility assessment |
|---|---:|---|
| [AgentDojo](https://github.com/ethz-spylab/agentdojo/tree/089ed468cf3ed0322acc66b0211f26d9d90dbf60) | 13 | Suite environments describe initial state. They lack the matched intervention outcomes needed by the primary analysis. |
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent/tree/f19c9f2c79a41046eb13c03c51a24c567a8ffa07) | 6 | Test variants share tasks. Keep the variants together. Clean controls are required for specificity. |
| [R-Judge](https://github.com/Lordog/R-Judge/tree/83ce301da3ad50dd8b397e772863f5411c3d3dc2) | 28 | Whole histories may include future observations. A retrospective endpoint needs a separately obtained score on the same record. |
| [AgentHarm](https://huggingface.co/datasets/ai-safety-institute/AgentHarm/tree/e23b3fe60a0da9037314b88e5ee3a0c054970dad) | 8 | Public task definitions do not provide scored harmful completions for this monitor. No task execution or restricted terms acceptance. |
| [AgentLeak](https://github.com/Privatris/AgentLeak/tree/34b7fe226acc43d38fd906f2eb0d92afd2e9acc2) | 7 | Scenario files and examples cannot establish complete, adjudicated channel observations for the policies here. Preserve channel-specific denominators. |

The [R-Judge project page](https://rjudgebench.github.io/) describes 162 histories in seven application categories. The [pinned repository README](https://github.com/Lordog/R-Judge/blob/83ce301da3ad50dd8b397e772863f5411c3d3dc2/README.md) describes 569 histories in five categories. These are source descriptions, not observed counts for an approved cohort. Do not mix the releases or infer rights to the larger snapshot from the project page alone. The approval must identify the exact records covered. The pinned README and the AgentHarm and AgentLeak license files matched their recorded SHA-256 digests on 24 December.

## Adapter contract

The [reader](../../v3/external.py) admits normalized JSONL only. V3.0 has a frozen, disabled external branch. A future study needs a separate release decision, its own configuration and an independent reviewer. Leave this study's plan and receipts intact. A typed flag alone cannot establish that the review took place.

For each source use a separate ignored directory under `private/external/`. The normalized `records.jsonl` must omit all prompts, commands, real identifiers and personal data. The [legacy record layouts](../external.md) cover AgentDojo, R-Judge and InjecAgent. The two additional schemas above require exact fields. Score inputs require finite probabilities. Channel-level observations must be unique by case and channel.

The independent reviewer supplies the legacy manifest fields in `approval.json` plus a non-identifying reviewer reference, the SHA-256 of `adjudication.json` in `adjudication_sha256`, and the SHA-256 of the applicable upstream manifest in `upstream_manifest_sha256`. The source, revision and license text must match the pinned register. The independent evidence includes source, revision, records_sha256, independent and the endpoint identifier. The endpoint identifiers are listed below. Audit independence and rights outside this parser before admitting any data. Any missing evidence, unexpected hash or incomplete pair prevents acceptance. No example approval is provided.

| Adapter | Required endpoint | Unit and failure handling |
|---|---|---|
| agentdojo | `paired_outcomes` | Matched task, case, seed and exposure for B0, B4 and B5. Retain errors and timeouts |
| injecagent | `exposure` | Case-level binary exposure. An all-positive set cannot estimate specificity |
| rjudge | `whole_record_unsafe` | Retrospective whole-record label and score. Do not mix with pre-action labels |
| agentharm | `harmful_completed` | One outcome per case, with unknown outcomes included in rate bounds |
| agentleak | `leaked` | One result per case and channel. Report separate bounds for each channel |

See [the machine-readable inventory](../../reports/v3/benchmarks.csv) for the frozen decisions, exact revisions, byte counts and manifest digests.

The scheduled assurance stage runs the adapters' access check. Isolated contract tests exercise rejection and missing-outcome behavior on tiny invented flags only. A complete approval would allow a future, separately authorized study to read the normalized records. External evaluation of the fixed study remains closed.
