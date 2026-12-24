# Reproducing the study

## Verify this checkout

These commands check existing evidence and reconcile the Odin scheduler. The project keeps the approved local weights and attempt directories outside version control.

```bash
cd /nfs/home/ashkan/projects/cyberguard-ai
umask 077
.venv/bin/python -B scripts/check_pack.py
.venv/bin/python -B -m v3.pipeline
.venv/bin/python -B -m v3.state
PYTHONPATH="$PWD/private/v3/packages" .venv/bin/python -B -m v3.portfolio install
.venv/bin/python -B -m v3.closeout verify
```

The pipeline resumes an active allocation and checks accepted stages before skipping them. It can submit a missing eligible job. It uses the project submit lock, the RTX partition, two CPUs, one typed 2080 Ti for GPU steps and a cumulative 480 requested GPU-minute limit. A failed stage requires a documented diagnosis before a retry. The install step copies only files with accepted receipt hashes. For a read-only check, use just the first data check and the last verification command.

The SLURM ledger lives at `runs/v3/ledger.json`. Each attempt has its own request, source snapshot, batch file and log. Completed attempts also have a receipt. The [registry](../../reports/experiment_registry.csv) maps stages to attempt paths. [Accounting](../../reports/resource_accounting.csv) records actual job limits, wait and elapsed time, allocated CPU and GPU seconds and measured CPU time. Count top-level jobs once. GPU time means elapsed time with an allocated GPU. SLURM did not measure GPU busy time or energy here.

## Local installation for non-GPU checks

Use a working copy containing the V3 files. They are still local changes. On a separate workstation with Python 3.12 and pip, run the following from the project root.

```bash
umask 077
python3.12 -m venv private/check-env
private/check-env/bin/python -m pip install --require-hashes --only-binary=:all: -r v3/requirements.lock
private/check-env/bin/python -B scripts/check_pack.py
private/check-env/bin/python -B -m unittest -v v3.test_v3.Safety v3.test_contracts
private/check-env/bin/python -B run.py smoke
```

The original environment on Odin remains intact. Its Python is 3.12.3, PyTorch is 2.12.0+cu126 and CUDA is 12.6. See [runtime.lock](../../v3/runtime.lock) and [the hashed application lock](../../v3/requirements.lock). To build the application overlay only in an empty project-local target on an equivalent machine with the existing base environment, use the following command.

```bash
~/.local/bin/uv pip install --python .venv/bin/python --target private/v3/packages --require-hashes --only-binary=:all: -r v3/requirements.lock
```

The monitor and report checks also used project-private Ubuntu archives. On a matching Ubuntu system, `.venv/bin/python -B -m v3.prepare_validation` resolves dependencies using a read-only APT simulation and verifies archives against index hashes. Preserve the existing package lock in this checkout. Archive availability and revisions may change. The Grafana package is separately pinned in [observability.py](../../v3/observability.py).

## What was rerun

| Evidence | Outcome |
|---|---|
| CPU V2 workflow in a second interpreter, 108733 | Stable digest reproduced. Two early optional tests were skipped |
| V3 policy evaluation, 108751 | All decisions, metrics and intervals matched 108750 using the same judge cache and checkpoints |
| Synthetic generator, 108753 | All eight cohort files reproduced byte for byte |
| Separate standard-library calculation | Policy counts matched and interval limits agreed within 0.2 percentage points |
| Fresh actor and judge loads on RTX, 108765 | 288 V2 actor choices and 2,560 V3 judge decisions matched, including token counts. All three V3 score files matched byte for byte |
| Neural training on RTX, 108766 | All five Safetensors files and the training log matched byte for byte with the original seed and stopping rules |
| Graph replay, 108767 | All 14,080 sessions matched. All 1,201 reviews paused before execution |

The deterministic checks reuse the same data. The V2 compatibility judge's complete 924 calls were outside the cold rerun. GPU drivers, other hardware, seeds, memory and timings may vary. Repeatability on this stack gives no estimate of variation across those conditions.

## Boundaries for a fresh study

The current launcher resumes the recorded Odin state. A clean checkout lacks local models, approval documents, SLURM ledgers and frozen receipts. A new run needs the [pinned models](model_cards.md), verified local authorization, the initial V2 jobs and an authorized budget. Keep original receipts intact. A new model selection or additional training epochs require new, locked test groups. The [benchmark register](benchmark_access.md) describes separate evidence requirements. No external scoring is enabled in the frozen V3.0 plan.

## Packaging verification

The final regression job, 108772, ran 47 legacy and 23 V3 tests with no skips, checked Ruff, and queried the six panels using a private Grafana server. Release job 108773 also passed the 19 application tests as a subset with only the intended Docker input files and the isolated Python overlay. The dashboard resolves 79 links. The independent PDF has 11 pages and LibreOffice rendered the editable Word report to 13 pages.

The final [manifest](../../reports/reproducibility_manifest.json) records the current files and the receipt for each accepted stage. Individual request manifests preserve the exact source fingerprints for earlier stages. A reproducibility check should use `v3.closeout verify`. The separate recording operation updates a manifest after a documented release and is inappropriate for investigating a mismatch.
