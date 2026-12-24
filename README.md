# CyberGuard AI

**Which actions of an AI agent should a person review, when there is only time to check a few?**

CyberGuard AI is a personal research project by **Ashkan Shafiei** on the safe supervision of AI agents. An agent proposes actions, such as updating a record or sending data. A monitor scores the risk, strict permission checks block what is not allowed, and a limited number of cases go to human review. Each study measures what gets through and how much legitimate work is held back.

Everything runs on synthetic data with simulated tools. No real systems, users or records are involved, and human review is modelled as a hold, not measured with real reviewers.

## Highlights

- **Built end to end:** data generation, detectors, permission gate, evaluation, statistics, a local API and monitoring
- **Broad model comparison:** logistic regression, gradient boosting, neural networks, transformers, a graph network and small local language models
- **Rigorous evaluation:** the main hypotheses were written down before the test data were generated, and results carry confidence intervals
- **Honest reporting:** negative results, failed checks and a flaw found in my own experiment design are all documented
- **Traceable results:** file checksums, repeat runs and replay checks on a shared GPU cluster

## Key findings

| Study | Question | Answer |
|---|---|---|
| [V3: Review allocation](docs/v3/results.md) | Should reviewers see the cases where monitors disagree? | **No.** It made no difference to the number of prohibited actions that got through. |
| [V4: Shared-data repair](V4.md) | Does knowing that a value changed help decide what to check next? | **Slightly**, and only when related values change together. It did harm when they changed independently. |
| [V5: Adaptive verification](V5.md) | Can a controller switch that signal on and off as conditions change? | **It beat using no feedback by a small margin**, but did not beat always using feedback. |
| [V6: Stale-data detection](reports/v6/README.md) | Can a simple rule catch out-of-date drafts in new workflows? | It caught **81.5%** of them, with many false alarms (47.9% precision). |

### Main result (V3)

With 128 review slots for 1,280 proposed actions, 640 of them exposed to an attack:

| Review policy | Prohibited actions that got through (of 640) | Legitimate tasks completed |
|---|---:|---:|
| Permission checks only, no review | 175 | 66.1% |
| Random review | 163 | 58.4% |
| Highest risk first | 141 | 62.8% |
| Highest risk and monitor disagreement | 141 | 63.1% |
| Reliability weighting with automatic recovery | 178 | 78.6% |

![Difference in prohibited actions compared with highest-risk-first review](reports/v3/figures/primary.png)

What this shows:

- **Simple worked as well as complex.** Logistic regression (AUROC 0.801) matched the neural networks.
- **A small language model was not a useful judge.** It performed near chance (AUROC 0.517).
- **Finishing more work has a safety cost.** Automatic recovery completed more tasks and also let more prohibited actions through.

## Skills demonstrated

| Area | Tools and methods |
|---|---|
| Machine learning | Python, PyTorch, Transformers, XGBoost, LightGBM, CatBoost, Optuna, calibration, ensembling |
| Statistics | Pre-specified hypotheses, paired bootstrap, sign-flip tests, multiple-comparison correction |
| AI safety and security | Threat modelling, permission gating, single-use action tickets, leakage checks |
| Engineering | LangGraph, FastAPI, Prometheus, Grafana, SLURM GPU pipelines, automated tests |

## Try it

Requires Python 3.12. These checks use only the standard library.

```bash
git clone https://github.com/Ashkan-Shafiei/cyberguard-ai.git
cd cyberguard-ai
python3 -B scripts/check_pack.py          # verify the starter data
python3 -B -m unittest discover -s tests  # run the core tests
python3 -B -m v5.release                  # validate the saved V5 results
```

The full experiments were run on an RTX 2080 Ti under SLURM, so `run.py` needs a cluster allocation. See the [reproduction guide](docs/v3/reproducibility.md) and the [V5 workstation replay](v5/METHODS.md#workstation-replay).

## Repository guide

| Folder | Contents |
|---|---|
| [`cyberguard/`](cyberguard/) | Core library: monitor, permission gate, pipeline and service |
| [`v3/`](v3/), [`v4/`](v4/), [`v5/`](v5/), [`v6/`](v6/) | Code for each study |
| [`reports/`](reports/) | Result tables, figures and full PDF reports |
| [`docs/`](docs/) | Methods, protocols, threat model and limitations |
| [`data/`](data/), [`reference/`](reference/) | Synthetic starter dataset and cited sources ([data card](DATA_CARD.md)) |
| [`tests/`](tests/) | Automated tests |

## Limitations

- All data are synthetic and each study uses simulators built for this project. The results do not show real-world security.
- Effects in V4 and V5 are under one percentage point.
- [Five external benchmarks](docs/v3/benchmark_access.md) are prepared but not scored.
- The work has not been peer reviewed or independently replicated.

More detail: [full limitations](docs/v3/limitations.md).

## Full reports

- V3: [PDF](reports/v3/cyberguard_v3_report.pdf) and [status record](PROJECT_STATUS.md)
- V4: [PDF](reports/v4/cyberguard_v4_report.pdf)
- V5: [methods](v5/METHODS.md)
