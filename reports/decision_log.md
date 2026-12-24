# Decisions on 23 December 2026

- Preserve the original checkout, accepted artifacts and 45 requested GPU minutes. The local V2 digest matches the accepted source. A private copy of its pre-retry scheduler state remains in private/v3.
- Confirmed job 108738 with sacct. Its stdout was unavailable. Job 108739 verified both supplied SHA-256 values against first-party pinned metadata, local Git objects, allowed files, Safetensors and single-digit chat templates. Created two private approvals under the user's local research authorization. No additional weights or click-through agreements.
- Used the documented retry. The original FP16 pilot 108740 failed the model quality gate with eight invalid judge outputs. In 108741 a separate diagnostic found nonfinite unscaled QK products on finite inputs in Qwen layer zero. Retain the frozen V2 code and BLOCKED status. A distinct implementation promotes only the judge's eager attention arithmetic to FP32. Count initialization once in the new cost estimate and budget 1.6 times the pilot p95 per call plus 120 seconds. Forced context and timeout tests are excluded from natural error rates. Pilot forecast 519.4 seconds.
- No public benchmark records have independent authorization. The user explicitly confirmed that all external scoring must stay blocked. Check schemas only on toy values. Do not fetch raw records.
- Prior art includes calibrated consequence-aware intervention and allocation under correlated errors. Use a prespecified matched-ranking study. Primary evidence comes from the fresh synthetic cohort. Keep earlier proxy and precision-adjusted model results separate.
- Use an isolated hashed wheel overlay in private/v3/packages with the existing interpreter, preserving the original environment. The Docker daemon socket is unavailable to this user. Do not elevate privileges.

## Resumed session

- Reconciled the saved state. Freeze (108749), evaluation (108750) and rerun (108751) had finished before the interruption. No experiment was repeated.
- Recomputed policy counts and contrasts from saved decisions with separate standard-library code. Every count matched. Bootstrap limits agreed within 0.2 points.
- Checked 18 arXiv identifiers and six proceedings pages. All titles match their citations.
- Later instructions asked for public dataset checks, which supersedes the earlier note not to fetch raw records. Files were hashed in memory only. Scoring stays blocked.
- Checks job 108752 failed on invalid YAML in `.github/workflows/v3-local.yml`. All 62 tests had passed. Quoted one line and retried as 108753, which passed. No experiment code changed.
- The primary hypothesis failed three of its decision criteria. Reported as not supported, with no change to thresholds, labels or endpoints.
- Did not retrain the autoencoders that hit their epoch cap, since the test labels had been opened.
- Ranking diagnostics, linear contributions, the simulated ceiling and the B0 comparisons with B4 and B7 are post hoc and labelled exploratory.

## 24 December 2026

- A project-directory accounting check found cancelled CPU checksum request 108754, which ran for three seconds. Added it to the ledger summary. It produced no accepted evidence. TotalCPU is counted once per top-level job and reported separately from allocation time.
- The V3 test set remained closed to model selection. Job 108765 made new forward passes, reproducing the V2 actor and V3 judge. Job 108766 repeated all neural fits with the exact original stopping rules, including the 24-epoch cap. No grid, threshold, checkpoint choice or epoch cap was extended.
- Bound each external adapter to its source revision, registered terms, record digest, independent adjudication and distinct endpoint. No external records or approvals were created. Job 108767 verified all five blocked decisions and the 62-file inventory.
- Separated policy advice from final gate status in API responses. Job 108767 passed 68 tests, replayed 14,080 graph sessions, exercised the interrupt boundary and checked six Prometheus queries against seven requests. The optional document renderer lacked NSS on the compute node. The original published artifacts passed their hash checks before the update.
- Job 108768 found another missing library, Hunspell. Job 108769 used verified Ubuntu dependencies extracted privately on RTX. It validated both document formats and all dashboard links. No system installation or change to the virtual environment was required.
- The first Grafana startup, 108770, lacked required static templates. Job 108771 provisioned the dashboard but the data query failed because the packaged Prometheus plugin was outside the initial extraction. Job 108772 included the bundled plugin, read the six panels through the server API, validated data from each, shut down all processes and passed 70 tests. No browser rendering or public endpoint was involved.
- Visual inspection found poor header contrast in the Writer rendering. The final document uses explicit dark text and a light cell fill. Added the study configuration to the Docker build context for the expanded adapter tests. The final packaging check exercises only the allowlisted files with the application dependency overlay.
- Release job 108773 passed. The 19 application tests ran in a separate directory containing only the selected build inputs with the original environment's site packages disabled. These are a subset of the 70 tests. No Docker image was built. Checked all 79 local dashboard references, 11 PDF pages and 13 Writer pages. The accepted report text and original classification and contrast tables remained byte-identical.
- The R-Judge site links to CC BY-NC-SA 4.0 but describes a smaller release than the pinned README. Recorded that discrepancy and the AgentHarm card's evaluation-only request. Rechecked the R-Judge README and two license files against the frozen digests. Source counts have no role in the experimental denominators.
