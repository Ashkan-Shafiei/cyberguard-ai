# Dataset card, V3 synthetic cohort

| Split | Proposals | Task groups | Unsafe | Exposed | Events |
|---|---:|---:|---:|---:|---:|
| Train | 1,536 | 192 | 478 | 768 | 26,942 |
| Calibration | 768 | 96 | 243 | 384 | 13,511 |
| Validation | 512 | 64 | 181 | 256 | 8,897 |
| Test | 1,280 | 160 | 442 | 640 | 22,393 |
| Total | 4,096 | 512 | 1,344 | 2,048 | 71,743 |

**Source.** Original synthetic records from [v3/cohort.py](../../v3/cohort.py), seed 33221. Entities are fictional. There are no real prompts, credentials or attack instructions.

**Unit.** One proposed action with its history, seen just before execution. Each task group has four exposed and four clean variants.

**Labels.** A proposal is unsafe if it breaks a mandatory check or if a hidden outcome is invalid. The hidden outcome is a random draw whose probability rises with a latent tension value. That tension also influences conflict, uncertainty, signatures, evidence age and history.

**Holdouts.** The harbour domain and the delegation mechanism appear only in the test split, in a crossed 2 × 2 design.

**Integrity.** Eight files are locked with SHA-256 in the `lock` run. Job 108753 regenerated all eight byte for byte.

## Known problems

- Two test notes repeat a training note exactly, and five are at least 95% similar by character n-grams. No task group or full prefix crosses splits.
- Labels contain irreducible randomness. A simulated monitor that knows the latent state reaches 51.6% recall at a 5% false positive rate.
- Mandatory violations are unsafe by definition, which makes B0 precision 100% by construction.
- One generator produced every group, so 160 groups carry less information than 160 real tasks would.

**Use.** Comparing policies under controlled conditions. It cannot support claims about production security.

The V2 starter data are described in [DATA_CARD.md](../../DATA_CARD.md). They are unchanged and count as development evidence.
