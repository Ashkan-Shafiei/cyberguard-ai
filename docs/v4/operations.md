# Running and auditing V4 on Odin

The recorded working copy contains local changes. Keep the approved weights, attempt directories, project-local environment and verified V3 release together. A checkout of the earlier Git commit alone is insufficient. The [V3 environment guide](../v3/reproducibility.md), [hashed application requirements](../../v3/requirements.lock) and [runtime lock](../../v3/runtime.lock) cover the shared Python 3.12.3 environment. The private overlay is loaded in the SLURM scripts. No inference provider is contacted.

## Read-only verification

From the recorded working tree, use the following commands. They need no GPU, perform no model training and submit no jobs.

```bash
cd /nfs/home/ashkan/projects/cyberguard-ai
umask 077
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B scripts/check_pack.py
.venv/bin/python -B -m v3.closeout verify
.venv/bin/python -B -m v4.verify
git diff --check
```

V4 verification checks the original release, new source hashes, frozen protocols, stage requests, output receipts, scheduler accounting, model decisions, release copies and local links. The integrity record is local and unsigned. It does not confer independent approval.

## Resume and reinstall the recorded outputs

```bash
cd /nfs/home/ashkan/projects/cyberguard-ai
umask 077
squeue --me
.venv/bin/python -B -m v4.finish
.venv/bin/python -B -m v4.verify install
.venv/bin/python -B -m v4.verify
```

The first Python command reconciles jobs and may submit missing eligible stages, using one project submission lock. It skips validated stages. The install step copies validated products into reports/v4 and records the V4 manifest without overwriting existing divergent copies. The controls on the original launcher still apply. The cold replay is registered only for this extended entry point. The earlier V3 and V4.0 sources and stage requests stay unchanged.

## Stage map

| Stage | Module | Input and output |
| --- | --- | --- |
| lock | [cohort](../../v4/cohort.py) | Generate five splits and hash four views per split. |
| pilot | [tests](../../v4/tests.py) | Exercise the twelve contracts, temporary neural fit and both approved local models on training fixtures. |
| fit | [models](../../v4/models.py) | Fit all six candidate configurations, choose on validation, save tensor checkpoints and freeze probabilities. |
| actors | [actors](../../v4/actors.py) | Run the two fixed-choice models sequentially with prefix information only. |
| decide | [experiment](../../v4/experiment.py), [policy](../../v4/policy.py), [gate](../../v4/gate.py) | Record both replicas for every policy, scenario, budget and generator. Save decisions before evaluation. |
| evaluate | [analysis](../../v4/analysis.py) | Compare receipts with target pairs, calculate diagnostics and paired intervals. The original interaction is superseded as mechanism evidence. |
| repeat | [replication](../../v4/replication.py), [confirmation](../../v4/confirmation.py) | Regenerate, refit classical models, replay neural checkpoints and decisions, check each receipt with a scalar interpreter, then perform the four-replica follow-up. |
| report | [audit](../../v4/audit.py), [presentation](../../v4/presentation.py), [report](../../v4/report.py) | Run the new transfer precision sample and attribution audit. Create and render-check Word, PDF, plots and dashboard. |
| cold | [cold](../../v4/cold.py), [finish](../../v4/finish.py) | Repeat inference from disk and neural training from the original seeds in a new GPU process. Compare answers, tensors, losses and forecasts. Results appear in the consolidated status and the replay tables. |

The CPU replay is distinct from the final GPU repeat. Python workers check the allocation and run only under SLURM. The original launcher is [pipeline.py](../../v4/pipeline.py). It uses the project and user queue, RTX partition, typed GPU request, cumulative project accounting and immutable receipt chain. The predecessor must finish successfully and validate before the next submission. The worker scripts live alongside the per-attempt request, source archive, outputs and receipt under `runs/v4/`. The [all-jobs register](../../reports/v4/all_jobs.csv) points to the exact attempts and logs. A shell retry reason is accepted only after diagnosing a failed allocation. Preserve prior attempts. Never reset a ledger to rerun an accepted stage.

## Evidence map and units

- [V4.0 outcomes](../../reports/v4/outcomes.csv), [comparisons](../../reports/v4/contrasts.csv), [classification](../../reports/v4/classification.csv), [stream results](../../reports/v4/streams.csv) and [replayed counts](../../reports/v4/receipt_replay.csv) use the original two-replica design. V4.0's numeric verdict is retained as a historical record.
- [Corrected outcomes](../../reports/v4/confirmation.csv), [effects](../../reports/v4/effects.csv), [batch data](../../reports/v4/confirmation_batches.csv), [balance checks](../../reports/v4/balance.csv) and [switch](../../reports/v4/switch.csv) use four replicas. A group is one batch of forty. Fields are requested keys, calls are paid shard reads, and holds include all uncompleted slots. Rows with a failed read cannot commit.
- [Extra transfer effects](../../reports/v4/precision_effects.csv) and [mechanism components](../../reports/v4/attribution.csv) are diagnostics specified after the smaller transfer result. All effects are percentage points. New outcomes do not replace older cohorts. The evaluation unit remains a whole batch.
- The [interactive report](../../reports/v4/dashboard.html) runs from local files. The [cold replay](../../reports/v4/cold_replay.json) is a later supplement. There are no human decisions or approved external scores. The [benchmark register](../v3/benchmark_access.md) and [adapter implementation](../../v3/external.py) document what the public files support.

## Interpretation and boundaries

The switch uses only the signed Brier improvement on eligible pairs observed in full. Selection is conditional on one warm-up, excluding its own time and 1,024 extra calls from subsequent per-batch comparisons. The same selection is reused in the larger transfer study. Visible inputs and evaluation views are separated by the code and hashes in one account. Independent reviewers, protected execution and new ground truth are needed for a stronger study. Same-machine repetition cannot guarantee bitwise identity across drivers, devices or package versions.
