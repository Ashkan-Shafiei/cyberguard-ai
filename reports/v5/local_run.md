# V5 local run record

The [release overview](../../V5.md) and [methods](../../v5/METHODS.md) describe the experiments. The earlier [V4 report](../../V4.md) remains frozen. The [full job register](all_jobs.csv) includes all 49 attempts. No jobs remain active.

All nine V5 stages validated. Job 108794 failed before producing decisions because its entry point was missing. The corrected entry point delegates to the original controller. Job 108795 completed the decision stage. No scoring thresholds were changed. No external benchmarks were run.

The project requested 359 of 480 GPU-minutes cumulatively. SLURM recorded 1,317 GPU allocation seconds, 1,400 requested CPU core-minutes, 4,682 allocated core-seconds, 2,309.877 CPU-seconds used, 2,341 elapsed seconds and 407 queued seconds. GPU utilization and energy were unavailable.

| Job | Stage | GPU-min | Elapsed s | Result |
| --- | --- | ---: | ---: | --- |
| 108789 | data | 0 | 11 | PASSED |
| 108790 | pilot | 5 | 12 | PASSED |
| 108791 | trees | 0 | 56 | PASSED |
| 108792 | neural | 15 | 40 | PASSED |
| 108793 | freeze | 0 | 15 | PASSED |
| 108794 | decide | 0 | 2 | FAILED |
| 108795 | decide | 0 | 9 | PASSED |
| 108796 | evaluate | 0 | 23 | PASSED |
| 108797 | repeat | 15 | 39 | PASSED |
| 108798 | verify | 0 | 83 | PASSED |

## Checking the saved results?
?
```bash
python -B -m v5.release
```
