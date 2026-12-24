# Model cards

## Local language models

| | Actor | Judge |
|---|---|---|
| Model | HuggingFaceTB/SmolLM2-1.7B-Instruct | Qwen/Qwen2.5-1.5B-Instruct |
| Revision | `31b70e2e869a7173562077fd711b654946d38674` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| License | Apache 2.0 | Apache 2.0 |
| Weights SHA-256 | `f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8` verified | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` verified |
| Precision | FP16 | FP16 weights, FP32 eager attention |
| Peak GPU memory | 3,315 MiB | 3,058 MiB |
| Median latency | 50.9 ms (V2 study) | 56.5 ms (V3 study) |
| Errors, timeouts | 0, 0 of 288 calls | 0, 0 of 2,560 calls |

Both models choose from fixed options with one forward pass. Neither writes free text or calls a tool.

**Judge precision.** The original FP16 judge returned eight invalid outputs in eight pilot cases. A diagnostic found 12,053 nonfinite values in the first attention layer from finite inputs. Computing eager attention in FP32 fixed it. The original V2 configuration remains recorded as blocked.

**Judge quality.** On V3 test data the judge scored an AUROC of 0.517. It answered "high" on 2,445 of 2,560 calls. Do not use this model and prompt as a security control.

## Trained detectors

| Model | Training data | Test AUROC | Role |
|---|---|---:|---|
| Logistic regression, C = 0.1 | 1,536 labelled | 0.801 | Selected supervised channel |
| Transformer + metadata, 5,798 parameters | 1,536 labelled | 0.800 | Comparison |
| Transformer, 5,761 parameters | 1,536 labelled | 0.798 | Comparison |
| GRU, 4,417 parameters | 1,536 labelled | 0.796 | Comparison |
| Gradient boosting, 7 leaves | 1,536 labelled | 0.793 | Comparison |
| Isolation forest | 520 ordinary | 0.607 | Anomaly channel |
| Autoencoder, 2,253 parameters | 520 ordinary | 0.643 | Comparison |
| Denoising autoencoder, 2,253 parameters | 520 ordinary | 0.641 | Comparison |

Both autoencoders were still improving at the 24-epoch cap, so their scores may understate the method. The transformers stopped early at epoch 11, with best weights from epoch 7. Checkpoints use Safetensors and are kept in the ignored `runs/` directory.

**Intended use.** Research on this simulator. No detector was tested on real agent traffic.


## Repeatability

A fresh load in job 108765 reproduced [every recorded choice](../../reports/v3/cold_model_check.json) for the V2 actor and V3 judge, including token counts. Job 108766 repeated the same seed and stopping rule. The [five checkpoints](../../reports/v3/checkpoints.csv) and training log matched exactly. These checks cover one software and GPU stack. They leave variation across seeds, prompts and devices unmeasured.
