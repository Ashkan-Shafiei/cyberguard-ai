# Completion matrix

PASSED means the phase met its acceptance criteria. The primary research hypothesis was unsupported. The [full matrix](../../reports/phase_summary.csv) includes objectives, inputs, tests and next actions.

| Phase | Status | Observed result | Remaining limitation |
|---|---|---|---|
| 00 Project audit | PASSED | 992 episodes, 496 pairs, 5,602 events, 25 reference values. Baseline 61.98% and 82.29% confirmed | V2 test set has four task groups |
| 01 Model integrity | PASSED | Both match. Apache 2.0, ungated | Approval rests on the user's local research authorization |
| 02 RTX model pilot | PARTIAL | Original FP16 judge failed 8 of 8. FP32 attention passed 8 of 8 | Original configuration stays blocked |
| 03 V2 LLM study | PARTIAL | B4 and B5 each 15 effects in 144 exposed sessions. All 288 actor choices reproduced | Only the FP32-attention variant completed. Four groups, so no population interval |
| 04 Literature | PASSED | Close prior art found, contribution narrowed | Targeted search. Several papers read at abstract level |
| 05 Dataset expansion | PARTIAL | 4,096 proposals in 512 groups. Five external sources and 62 selected files checked | No approved outcome records. Two test notes duplicate training notes |
| 06 Features | PASSED | Permutation importance and exact linear contributions saved | Text features are TF-IDF with SVD, no pretrained encoder |
| 07 Classical models | PASSED | Logistic regression with C = 0.1 selected, test AUROC 0.801 | Small fixed grids |
| 08 Neural anomaly detection | PASSED | Autoencoder AUROC 0.643, GRU 0.796. All five neural checkpoints reproduced exactly | Both autoencoders reached the epoch cap still improving |
| 09 Transformer | PASSED | AUROC 0.798 sequence, 0.800 combined. No gain over logistic regression | Text-only view uses logistic regression |
| 10 Agent workflow | PASSED | All 14,080 sessions matched. All 1,201 reviews paused before execution | Same frozen actions. The separate role sensitivity analysis changes a field while holding scores fixed |
| 11 Hybrid detection | PASSED | Hypothesis not supported. B5 − B4 = 0.00 points, 95% CI −0.47 to +0.47 | Judge channel near chance |
| 12 Tuning | PASSED | Accuracy, recall, F1, FPR and FNR targets missed | Exhaustive small grids used in place of Optuna |
| 13 Evaluation | PARTIAL | All 1,280 proposals scored across 11 policies, with zero missing outcomes | External protocol blocked by missing independent approval and ground truth |
| 14 Robustness | PASSED | Forced holds exceed capacity from 10% extra missingness | Exploratory. Judge scores held fixed under perturbation |
| 15 Statistics | PASSED | Independent recomputation agrees | Synthetic groups share one generator |
| 16 Explainability | PASSED | Rank correlation of 0.973 explains the null | Post hoc |
| 17 Engineering | PARTIAL | Five endpoints, seven scraped requests and six Grafana queries passed. All 19 application tests passed in isolation | No Docker daemon, hosted CI run or browser layout check |
| 18 Testing and rerun | PASSED | Exact repeat of decisions, statistics, eight cohort files, V2 actor choices, V3 judge scores, five checkpoints and training log | One stack and seed. The full V2 judge series was outside the repeat |
| 19 Report and portfolio | PASSED | 17 PNG/SVG pairs. Word rendered to 13 pages and PDF has 11 pages | Native Microsoft Word and browser layout untested |
