# V4.1 confirmation and control correction

Locked on 24 December after seeing V4.0, before generating any V4.1 data. This is a new synthetic confirmation on fresh random streams. Keep the original result, protocol and decision rule in the record. Changing the data-generating dependence is a diagnostic experiment. Neither crossed condition represents a real-world benchmark.

## Why an independent donor is necessary

In V4.0 the two crossed worlds were AB and BA. When AB first reads the left field, its own A result is independent of its unread right B innovation conditional on all generating covariates. But a decision imported from BA can use the left B result. That result can be informative about the unread right B value. Thus the original crossed swap contrast does **not** have a general zero expectation. The feedback-versus-status primary and the AA versus BB donor remain valid comparisons. The original interaction can be inflated. It will not be used by itself as mechanism evidence.

## New design

The original training set, four-class forecasts, selected checkpoint ensemble, source capacity, first two reads, objective, two-step gate and endpoints are fixed. New prefix seed 615731, stream seeds 31271, 49057, 75133, 95213. Use 1,280 batches from the original mechanism and 640 from the event-clock transfer model. Reserve the first 64 batches in each stream for calibration, yielding 256 per generator. That leaves 1,024 and 384 evaluation batches. Keep each batch together. Obtain the exact four conditional draws at the stored float32 covariates, with independent RNG sequences [615731, generator index, 700] and a fixed rare/ordinary assignment per row. Use the same innovations, prefixes, availability, delays and permissions for the following three environments.

| Environment | Worlds | Donors | Role |
|---|---|---|---|
| Coupled | AA, BB, CC, DD | CC, DD, AA, BB | Feedback with real association |
| Half crossed | Exchange right fields within the first and last dyad on an independent half-probability row mask | Across dyads as above | Stress only |
| Crossed | AB, BA, CD, DC | CD, DC, AB, BA | Disjoint negative control |

Within each environment also run a reverse donor that swaps within dyads. It reproduces the problematic AB versus BA design in the crossed environment. Input outputs and final receipts always stay in their own world. Only second-round choices move. Check exact read, field, hold and dispatch balance for the paired swap. Use no new training. Save generation hashes before choices, save the calibration rule before the fresh evaluation, and seal decisions before reading evaluation targets.

## Decision criteria

Evaluate on the original generator first. Use the same 10,000 paired whole-batch draws and two-sided sign flips as V4.0, seeds 615731 and 615732. Average four replicas within a batch. For the confirmation require all of the following.

- Coupled feedback minus Status wrong-write upper 95% limit below 0, and lower clean-completion limit at least −1 point.
- Coupled feedback minus disjoint swap and its coupled minus crossed interaction both have upper limits below 0.
- The crossed disjoint contrast has its entire 95% interval inside ±0.25 percentage points, an equivalence margin of one wrong write per 400 proposals. The reverse donor is a bias diagnostic only.
- No missing, unmatched or unauthorized receipts. All main comparisons use four calls with the same first two. Report transfer even if it fails these checks.

## Exploratory switch

To guard against an association change, use only one world of 256 separate calibration batches per environment. Buy the same four fixed optimized sources per batch before viewing any answers. For eligible proposals observed on both sides, compute the reduction in squared prediction error from conditioning each side on the opposite change indicator, averaged over both directions. Sum the improvements within batch and divide by 40. An unobserved pair contributes zero. Use Feedback only if the mean is greater than 1.96 times the standard error across batches, otherwise use Status. Freeze one decision per environment. Never inspect a hidden target for this selection. Count the 1,024 calibration calls per environment separately.

This is a fixed heuristic on selected complete pairs, not a safety guarantee or an identification of population calibration. It requires a stable environment and fixed warm-up sampling. Report switch performance versus both policies in all six settings, including any failures. Report comparison with adaptive greedy as a reference. Do not select or refit based on the confirmation outcomes.
