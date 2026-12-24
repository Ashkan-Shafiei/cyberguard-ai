# Research contribution

**Claim.** In a locked synthetic cohort with identical detectors, mandatory blocks and review capacity, adding calibrated disagreement to a risk ranking did not reduce prohibited effects. The difference was 0.00 points, with a 95% interval from −0.47 to +0.47.

**Why it is useful.** Studies often change the detectors and the review policy together. This design changes one ranking term and counts executed effects rather than alarms. It also shows why the term was inert: the two rankings correlate at 0.973, and 3 of 82 open slots changed.

**Secondary finding.** Checking that a grant is still current is not the same as checking that an action is safe. Automatic recovery raised clean completion by 15.47 points and prohibited effects by 5.78 points.

## Assessment

| Question | Answer |
|---|---|
| Is the method new? | No. Budgeted auditing, consequence-aware intervention and monitor ensembles all have [close precedents](novelty_analysis.md) |
| Is the result new? | Possibly, as a narrow negative ablation. The literature search was targeted and cannot establish priority |
| Is the evidence strong? | Internally yes: prespecified, locked and reproduced exactly. Externally no: one simulator |
| Is it ready to publish? | Not as a security paper. It could suit a workshop on negative results after an independent benchmark or several new cohorts |

## Needed before submission

1. At least one independently labelled external dataset.
2. Repeated cohorts with different seeds and a second generator design.
3. A judge that carries signal, or its removal.
4. An outside review of the protocol and code.
