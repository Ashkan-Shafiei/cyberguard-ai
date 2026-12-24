# Methodology

The plan was fixed in the [experimental protocol](experimental_protocol.md) before the cohort was generated. This page explains how it was carried out.

## Order of operations

1. Generate and lock the cohort. Prefixes and labels go to separate files.
2. Score calibration, validation and test prefixes with the local judge. The scoring code cannot see labels.
3. Fit 17 classical models with three-fold grouped cross-validation, then five neural models.
4. Choose the supervised model on validation data. Logistic regression with C = 0.1 won on F1 at the 5% false positive limit.
5. Fit probability maps on half the calibration groups and estimate detector reliability on the other half.
6. Choose the ranking weights on validation data and freeze everything with a hash.
7. Decide all 1,280 test cases, save the decisions, then load the labels.
8. Repeat step 7 in a new process and compare.

## Policies

All ranked policies share the same detector scores, mandatory blocks, forced holds, tie-breaking and 128 review slots. Only the ranking changes.

| Policy | Ranking score |
|---|---|
| B4 | Mean calibrated risk |
| B5 | Risk + 0.5 × (highest − lowest calibrated score) |
| B6 | B5, with a quarter of the risk weight moved to a reliability-weighted mean |
| B7 | B6, plus one re-authorization of a stale but valid grant |
| Consequence | Risk, doubled for restricted records |
| Random | A fixed random draw |

Validation tuning set the automatic block threshold above 1, so no ranked policy blocks on score alone.

## Search budget

Tuning used small fixed grids: three logistic settings, two forest depths, two boosting sizes, six block thresholds, three disagreement weights and three reliability weights. Optuna was not used, because an exhaustive search of these grids is cheaper and fully reproducible.

## Statistics

The unit of inference is the task group (160 in the test set). Intervals come from 10,000 paired bootstrap draws of whole groups and p-values from group-level sign flips. Holm correction covers the four secondary safety contrasts. Everything added after the labels were opened is marked exploratory.
