# Reproducing V5

## Decision sequence

1. Generate a batch of 40 synthetic pairs. Six sources serve each side. Each proposal includes two proposed values, source membership and a simulated grant. Random shared updates can make both fields stale together.
2. Estimate four probabilities for neither, left, right or both fields being stale. For binary detection use one minus the probability of neither. All thresholds are independent of the action controller.
3. Score each set of four sources, with loss 1 for a wrong receipt, 0.5 for a hold and 0 for a correct pair. Search all 495 sets. Pay for the best immediate two-source subset of the winning set. Choose the last two after observing the paid replies. This is a two-stage heuristic with exact static searches.
4. A successful read updates covered fields even in the Status control. Failed requests hold the affected writes. Unqueried fields keep their proposals. The gate checks mandatory permissions, session, exact pair, version, expiry and revocation. A still-authorized stale ticket can be renewed once.
5. Save decisions before reading evaluation targets. Compare each receipt with the required pair and with an alternate scalar implementation. Include held slots in both wrong-write and correct-completion denominators. Ordinary completion counts the 20 unexposed proposals per batch.

The baseline generator mixes independent uniforms with shared shocks. The transfer generator uses common and individual Poisson clocks. Both preserve unobserved variation. The six historical observations use separate draws at the same latent rates as the current batch, with no fabricated sequence of trends. They model hypothetical passive logs and cost no current reads. The 25 engineered features combine the base 12 with history summaries, degree and source means. The GRU and Transformer also see the ordered historical pairs. The graph network passes messages from proposals to shared sources and back. The two rate calculations use stored float32 inputs, subject to rounding. For transfer the probability reference neglects a negligible Poisson wrap at 97.

## Data separation

The first 128 training groups provide tree-search training and input scaling statistics. Tree configurations use an independent 160-group tuning set. Each of the remaining 512 training groups receives a prediction from one of four folds trained without that group. A multinomial regression stacks the log probabilities of these predictions. At evaluation each component averages four fits. A separate 160-group partition determines temperature. The 192 validation groups determine model choice and the three operating points. No test threshold is optimized. The [frozen settings](../reports/v5/frozen.json) preserve candidate scores and exact thresholds. Model choice uses joint log loss, so the selected model need not win on every binary metric.

The [protocol](protocol.md) was saved before generation. The implementation then fixed the seeds, attenuation scale and finite searches before scoring the held-out data. This is local evidence from one research team. There is no independent registration or external adjudication.

## Information and drift

Given a paid change indicator on the left, Feedback uses the predicted probability that the right is stale conditional on the left observation. The analogous rule applies in the other direction. Status knows whether a read succeeded and ignores the change signal for allocation.

Attenuation calculates the standard deviation s of the eleven component probabilities for any error. It mixes the fitted joint distribution with the product of its marginals, retaining a fraction `1 / (1 + (s / 0.05)²)` of the original dependence on observed rows. This dispersion is a heuristic. The adaptive controller uses this mixture only when the online switch is on.

The switch observes pairs covered on both sides by valid purchases, excluding mandatory denials. It averages the reduction in Brier loss from conditional predictions over both directions, assigns zero to unobserved rows and divides by 40. From the ninth batch onward it uses feedback if the previous 16 or fewer gains have mean greater than 1.96 standard errors. The current batch cannot influence its own switch. This rule is subject to delayed detection, selected coverage and repeated decisions. It does not provide sequential type-I error control.

Each drift trajectory passes through four 24-batch regimes without a reset. The right field comes from a second conditional draw on zero, all, zero and then a random half of the rows. The controller receives no regime labels. Conditional independence under crossing is defined given the generating context, including latent exposure. The controller sees only part of that context.

For stationary experiments resample batches. For drift, average within each trajectory before resampling. Use 10,000 paired bootstrap draws and two-sided sign flips with a plus-one correction. The latter assume sign exchangeability under the null. The 32 trajectories per generator limit precision. The intervals condition on the trained models, chosen rule and simulator. Only the joint primary criterion in the protocol is confirmatory. Other comparisons are descriptive.

The information-limit estimate uses the simulator's true pre-update mismatch probabilities p. Expected accuracy averages max(p, 1−p). To maximize expected recall at 5% expected FPR, sort in descending p and spend fractional negative mass up to 5% of the total expected negatives. These are ratios of expected counts for this information set. A policy purchasing observations can gain additional information.

## Workstation replay

Use Linux with Python 3.12 and a CUDA-enabled NVIDIA GPU supported by the installed PyTorch build. The recorded environment used Python 3.12.3, PyTorch 2.12.0+cu126, CUDA 12.6 and one RTX 2080 Ti. Direct package versions are pinned. Transitive packages and drivers can affect reproducibility.

```bash
umask 077
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install --only-binary=:all: -r v5/requirements.txt
set -e
for stage in data pilot trees neural freeze decide evaluate repeat verify
do
  .venv/bin/python -B -m v5.run "$stage" --root runs/reproduction
done
.venv/bin/python -B -m v5.release --root runs/reproduction --output runs/reproduction/summary
.venv/bin/python -B -m v5.release --output runs/reproduction/summary
```

This example is for a dedicated workstation. On a managed cluster run each stage inside its own permitted allocation. Pilot, neural and repeat use one GPU. Other stages are CPU-only. The runner checks hashes and skips verified stages. Use a new directory for changed code or independent repetitions. The verification stage regenerates all partitions, refits the classical controls, recomputes model selection, replays the controller from accepted forecasts and checks the resulting files. Compare [GPU](../reports/v5/gpu_replay.csv) and [CPU](../reports/v5/cpu_replay.csv) repeatability separately.

The original managed workflow had one failed module import before any decisions were made. Adding the missing stage entry point allowed a successful retry. The release includes the corrected entry point. The portable runner replaces private scheduler integration. Neither original weights nor cluster access is needed to inspect the saved results.
