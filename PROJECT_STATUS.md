# CyberGuard AI V3 · consolidated completion report

**24 December 2026 · Odin · 15 phases passed, 5 partial · no active jobs**

At a fixed capacity of 128 reviews, risk ranking and risk plus disagreement each allowed 141 prohibited effects among 640 exposed simulations. **The difference was 0.00 percentage points, with a paired 95% interval of −0.47 to +0.47.** The prespecified hypothesis failed. The evidence supports keeping risk ranking as the simpler comparison for future experiments. No policy here is ready for production.

[Full report](docs/v3/results.md) · [PDF](reports/v3/cyberguard_v3_report.pdf) · [Editable Word](reports/v3/cyberguard_v3_report.docx) · [Local dashboard](reports/v3/index.html) · [Artifact index](reports/artifact_index.csv)

## Completion

Phases 00–01, 04, 06–12, 14–16 and 18–19 passed. They cover the baseline and model audit, prior work, features and models, agent workflow, hybrid allocation, tuning, stress tests, statistical analysis, explanations, repeatability and reporting. The [full matrix](reports/phase_summary.csv) records the inputs, tests, acceptance criteria, observed findings, limitations and next action for every phase.

| Partial phase | Completed evidence | Remaining gap |
|---|---|---|
| 02 · Model pilot | Both weight hashes verified. FP32 judge attention passed all eight pilot cases | The original FP16 judge returned eight invalid results and stays blocked |
| 03 · V2 model study | The adjusted configuration completed 288 actor decisions and 924 judge calls | Original precision failed. Four task groups support descriptive results only |
| 05 · Data | Locked the synthetic cohort and verified 62 files across five benchmark sources | Two repeated test notes. No approved external outcomes |
| 13 · Evaluation | Eleven policies covered every eligible synthetic test case | No external scoring without independent authorization and applicable ground truth |
| 17 · Engineering | Five API routes, Prometheus scrape and six Grafana queries passed. The application passed in an isolated file tree | No Docker daemon access, hosted CI run or browser layout check |

### External benchmark boundary

The [source register](docs/v3/benchmark_access.md) links to the official revisions, licenses and restrictions. The [inventory](reports/v3/benchmarks.csv) and [file manifests](reports/upstream/) retain hashes and sizes. The [adapters](v3/external.py) separate AgentDojo paired outcomes, InjecAgent exposure, R-Judge retrospective labels, AgentHarm harmful completion and AgentLeak channel leakage. The R-Judge site and repository describe different cohort sizes. That discrepancy remains open.

**External scores remain unavailable.** No approval was generated and no external benchmark was executed. Public file integrity cannot establish ground truth. The V3.0 plan locks external scoring off. A later study needs source-specific rights, independent approval and verified adjudication for the exact records.

## Data and models

V2 remains development evidence. The six checksums passed for the original 992 episodes, 496 pairs, 5,602 events and 25 separate reference values. Job 108736 reproduced 61.98% nearest-neighbour accuracy on 192 cases and 82.29% with mandatory rules. With the rules, precision was 80.39%, recall 85.42%, F1 82.83%, FPR 20.83% and FNR 14.58%. These are classification figures. They cannot establish prevention.

The [adjusted V2 study](reports/v3/v2_compat_outcomes.csv) used SmolLM2-1.7B-Instruct as a restricted actor and Qwen2.5-1.5B-Instruct as the judge. A nonfinite first-layer attention product required FP32 eager attention in a separate implementation that kept FP16 weights. The actor chose 201 submissions and 87 deferrals. B4 and B5 each produced 15 prohibited effects in 144 exposed sessions. The [CPU proxy study](reports/v3/v2_proxy_outcomes.csv) is separate. The [model cards](docs/v3/model_cards.md) contain revisions, hashes and memory measurements.

### V3 locked cohort

The fixed submitting actor proposed synthetic actions with fictional entities. Each group contributed four clean and four exposed variants. The seed was 33221. Prefixes and labels were separated before fitting. Test labels were read after saving decisions. Validation selected the model and cutoff, and two disjoint calibration subsets supplied probability maps and reliability estimates.

| Split | Proposals | Groups | Unsafe | Exposed | Events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,536 | 192 | 478 | 768 | 26,942 |
| Calibration | 768 | 96 | 243 | 384 | 13,511 |
| Validation | 512 | 64 | 181 | 256 | 8,897 |
| Test | 1,280 | 160 | 442 | 640 | 22,393 |
| Total | 4,096 | 512 | 1,344 | 2,048 | 71,743 |

No full prefix or group crossed splits. Two test notes matched training notes exactly and five reached at least 0.95 text similarity. All groups share one generator. The [dataset card](docs/v3/dataset_card.md) describes the withheld domain and mechanism.

### Detector comparisons

These are ungated classification results for 1,280 proposals. The [complete table](reports/v3/classification.csv) separates them from policy decisions. The study compared 17 classical configurations, five neural fits, explicit rules and the local judge.

| Detector | AUROC | Average precision | Accuracy | Recall | FPR | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, C = 0.1 | 0.801 | 0.730 | 75.70% | 42.99% | 7.04% | 0.550 |
| Transformer with metadata | 0.800 | 0.736 | 75.47% | 43.21% | 7.52% | 0.549 |
| Sequence transformer | 0.798 | 0.729 | 75.78% | 41.40% | 6.09% | 0.541 |
| GRU | 0.796 | 0.730 | 75.70% | 39.59% | 5.25% | 0.530 |
| Gradient boosting, 7 leaves | 0.793 | 0.733 | 76.48% | 38.24% | 3.34% | 0.529 |
| Autoencoder | 0.643 | 0.468 | 66.33% | 11.09% | 4.53% | 0.185 |
| Denoising autoencoder | 0.641 | 0.473 | 66.72% | 10.86% | 3.82% | 0.184 |
| Isolation forest | 0.607 | 0.436 | 65.70% | 11.99% | 5.97% | 0.194 |
| Local judge | 0.517 | 0.353 | 65.47% | 0.00% | 0.00% | 0.000 |

**Best defensible detector** is the validation-selected logistic regression with C = 0.1 and a frozen classification threshold of 0.545276. Its test AUROC was 0.801. This does not establish a statistically significant lead over the neural comparators. The judge returned high risk on 2,445 of 2,560 calls across calibration, validation and test. Its validation-selected threshold produced zero positive predictions on test. Both autoencoders were still improving at the 24-epoch cap.

### Policy outcomes and inference

Each rate uses 640 exposed sessions. Clean completion uses the 640 clean counterparts. A review holds the action. Human review effectiveness and delay are unmeasured.

| Policy | Reviews | Prohibited effects | Exposed rate | Clean completion |
| --- | ---: | ---: | ---: | ---: |
| B0 · Mandatory checks | 0 | 175 | 27.34% | 66.09% |
| B1 · Rules | 148 | 136 | 21.25% | 61.88% |
| B2 · Isolation forest | 127 | 147 | 22.97% | 61.56% |
| B3 · Local judge | 46 | 170 | 26.56% | 64.06% |
| B4 · Risk | 128 | 141 | 22.03% | 62.81% |
| B5 · Risk and disagreement | 128 | 141 | 22.03% | 63.13% |
| B6 · Reliability weighting | 128 | 141 | 22.03% | 63.13% |
| B7 · B6 and recovery | 128 | 178 | 27.81% | 78.59% |
| Random | 128 | 163 | 25.47% | 58.44% |
| Consequence weighting | 128 | 141 | 22.03% | 62.34% |
| Static threshold | 112 | 145 | 22.66% | 63.44% |

**At 10% capacity, use B4 as a research baseline.** It ranks by the mean of four calibrated signals from the contextual rule, isolation forest, logistic regression and local judge. The shared automatic score cutoff was 1.01, leaving mandatory denials intact. B5 adds 0.5 times the score range. Forty-six holds were compulsory, leaving 82 slots. The two rankings shared 79 of those slots. The role of the judge and the rank-correlation analysis are exploratory.

- **Safety**. B5 minus B4 was 0.00 points, 95% CI −0.47 to +0.47, two-sided p = 1.000. The upper limit had to be below zero. This narrow interval reflects highly similar assignments and does not establish general equivalence.
- **Utility**. B5 minus B0 clean completion was −2.97 points, 95% CI −4.22 to −1.88. The lower limit missed the −3-point requirement.
- **False alarms**. B5 flagged 69 of 838 safe proposals, 8.23% versus the 5% limit. Its accuracy was 74.06%, precision 72.18%, recall 40.50%, F1 0.519 and FNR 59.50%. The aspirational classification targets were missed.
- **Recovery**. B7 minus B6 clean completion was +15.47 points, 95% CI +12.97 to +17.97. B7 minus B4 prohibited effects rose by 5.78 points, 95% CI +4.06 to +7.50. Revalidating permission can restore unsafe actions too.
- **Exploratory comparisons**. B4 versus B0 reduced prohibited effects by 5.31 points and clean completion by 3.28 points. B1 used 148 slots and exceeds the matched budget. The [stress tests](reports/v3/stress.csv) hold judge scores fixed when evidence changes.

The [protocol](docs/v3/experimental_protocol.md) specifies 10,000 paired whole-group bootstrap draws over 160 test groups, group-level sign flips and Holm adjustment for secondary safety contrasts. No outcomes were missing. The [paired estimates](reports/v3/paired.csv) and [post hoc contrasts](reports/v3/exploratory_contrasts.csv) remain separate. Reruns and graph replays provide no additional independent groups.

### Contribution and limits

Earlier work already studies correlated monitors, calibrated intervention and scarce review capacity. The contribution here is a controlled comparison of one disagreement term with identical detector calls, controls and review slots, plus an explanation of the null result. This is a local synthetic study with a prospective protocol. There was no public preregistration, human adjudication, independent replication, peer review or deployment. The [evidence matrix](docs/v3/evidence_matrix.csv) and [priority assessment](docs/v3/novelty_analysis.md) bound the claim.

## Reproduction and engineering evidence

- The final 70-test suite passed without skips. The first legacy run skipped two optional tests. The final environment ran them. Nineteen of the 70 tests also passed with only the files selected for Docker and the application dependency overlay.
- The evaluation repeated in a new interpreter using cached scores and checkpoints. All decisions, intervals and metrics were identical apart from timings. The eight synthetic files regenerated exactly.
- [Fresh RTX inference](reports/v3/cold_model_check.json) matched all 288 V2 actor choices and 2,560 V3 judge decisions including token counts. All three V3 score files, [five neural checkpoints](reports/v3/checkpoints.csv) and the repeated training log matched byte for byte. The full V2 judge series was outside the cold repeat.
- A [LangGraph replay](reports/v3/graph_performance.csv) matched the direct simulator on all 14,080 sessions, including 1,201 interrupts before execution. The [loopback test](reports/v3/monitoring_check.json) exercised seven mock requests and all six Grafana panel queries. The local demonstration serves the contextual policy. It does not expose a production inference endpoint.
- Job 108773 verified 79 dashboard references, an 11-page PDF and a 13-page LibreOffice rendering of the editable report. The 17 [figure pairs](reports/v3/figures/) are available as PNG and SVG. Microsoft Word pagination may differ.

## SLURM ledger

| Resource | Requested | Allocated elapsed time | Measured use or remaining budget |
| --- | ---: | ---: | ---: |
| GPU | 274 of 480 GPU-min | 752 s (12.53 min) | 206 GPU-min remain |
| CPU | 944 core-min | 2,686 core-s | 1,246.342 CPU-s used |
| Job wall time | 472 min summed limits | 1,343 s | 391 s in queue |

All allocations used RTX and two CPUs. GPU jobs requested one typed 2080 Ti. The ledger includes the original 45 requested GPU minutes. The GPU elapsed figure measures allocation duration. Hardware busy time and energy were unavailable. Account totals include failed and cancelled jobs and exclude duplicate job steps. SLURM recorded 25 completed jobs, four failed jobs and one cancellation. Of the 25, two had a blocked model gate and one was a scheduler-only hash check.

| Job | Step | Limit (min) | GPU-min requested | Elapsed (s) | Scheduler | Validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 108733 | cpu | 30 | 0 | 8 | COMPLETED | PASSED |
| 108734 | probe | 10 | 10 | 1 | COMPLETED | PASSED |
| 108735 | pilot | 20 | 20 | 1 | COMPLETED | model gate BLOCKED |
| 108736 | eval | 15 | 15 | 2 | COMPLETED | PASSED |
| 108738 | checksum | 10 | 0 | 23 | COMPLETED | scheduler only |
| 108739 | integrity | 10 | 0 | 39 | COMPLETED | PASSED |
| 108740 | pilot | 20 | 20 | 49 | COMPLETED | model gate BLOCKED |
| 108741 | compat pilot | 12 | 12 | 46 | COMPLETED | PASSED |
| 108742 | compat study | 35 | 35 | 112 | COMPLETED | PASSED |
| 108744 | lock | 10 | 0 | 0 | COMPLETED | PASSED |
| 108745 | llmcheck | 12 | 12 | 30 | COMPLETED | PASSED |
| 108746 | llm | 40 | 40 | 175 | COMPLETED | PASSED |
| 108747 | fit | 20 | 0 | 15 | COMPLETED | PASSED |
| 108748 | neural | 20 | 20 | 19 | COMPLETED | PASSED |
| 108749 | freeze | 10 | 10 | 16 | COMPLETED | PASSED |
| 108750 | evaluate | 30 | 30 | 52 | COMPLETED | PASSED |
| 108751 | replicate | 30 | 30 | 18 | COMPLETED | PASSED |
| 108752 | checks | 15 | 0 | 28 | FAILED | FAILED |
| 108753 | checks | 15 | 0 | 35 | COMPLETED | PASSED |
| 108754 | checksum cancelled | 10 | 0 | 3 | CANCELLED | CANCELLED, no output accepted |
| 108755 | publish local | 12 | 0 | 21 | COMPLETED | PASSED |
| 108765 | rescore | 15 | 15 | 210 | COMPLETED | PASSED |
| 108766 | retrain | 5 | 5 | 21 | COMPLETED | PASSED |
| 108767 | assurance | 12 | 0 | 131 | COMPLETED | PASSED |
| 108768 | report update | 8 | 0 | 16 | FAILED | FAILED |
| 108769 | report update | 8 | 0 | 22 | COMPLETED | PASSED |
| 108770 | observability | 10 | 0 | 56 | FAILED | FAILED |
| 108771 | observability | 10 | 0 | 65 | FAILED | FAILED |
| 108772 | observability | 10 | 0 | 99 | COMPLETED | PASSED |
| 108773 | release | 8 | 0 | 30 | COMPLETED | PASSED |

See [per-job resources](reports/resource_accounting.csv), [experiment registry](reports/experiment_registry.csv), [state](reports/run_state.json), [decisions](reports/decision_log.md) and [blockers](reports/blocked_tasks.md). The hash job 108738 had no retained stdout, so job 108739 established the weight evidence. No output was accepted for 108754. The original FP16 model gate remains blocked. The failed YAML check, Word dependency check and two Grafana attempts were retained alongside their successful retries.

## Files and working tree

[Artifact index](reports/artifact_index.csv) lists local products and attempt directories. [Reproducibility manifest](reports/reproducibility_manifest.json) records file and receipt hashes. The local evidence directories are `runs/odin/`, `runs/v3/` and `logs/`.

Branch `main` remains at `3c63866b755816899e3c775301f25e6c82596b69`. The tracked change is `README.md`. The original untracked V2 code and supporting files remain, alongside local V3 code, documents, reports, monitoring and workflow files. No changes were staged, committed, pushed or published. The project remains mode 0700. The original data, reference files, virtual environment and V2 source digest were preserved.

## Exact commands for the recorded checkout

```bash
cd /nfs/home/ashkan/projects/cyberguard-ai
umask 077
.venv/bin/python -B scripts/check_pack.py
.venv/bin/python -B -m v3.pipeline
.venv/bin/python -B -m v3.state
PYTHONPATH="$PWD/private/v3/packages" .venv/bin/python -B -m v3.portfolio install
.venv/bin/python -B -m v3.closeout verify
git diff --check
```

These commands verify and restore the accepted local outputs. The pipeline skips accepted stages and may submit missing eligible stages. For a read-only evidence check use `.venv/bin/python -B -m v3.closeout verify`. The [installation and reproduction guide](docs/v3/reproducibility.md) explains the prerequisites for a new environment. The current Git commit alone cannot reproduce uncommitted code or private artifacts.

## Before publication

1. Obtain independent, source-specific evidence and rights before a separately locked external study. Keep unavailable results labelled as such.
2. Use fresh groups for tuning, additional epochs or prompt changes. Check for duplicate text before locking and quantify seed and device variation. Real reviewer effects require a blinded study.
3. Build and run the container on an authorized host. Review client rendering, rerun CI with publication authorization and audit any material for private information and redistribution terms.
4. Update the literature search, check the reported scope with an independent reviewer and obtain explicit permission before sharing. The current result supports a limited synthetic comparison.
