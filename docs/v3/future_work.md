# Future work

In order of value:

1. **Score an independent benchmark.** This needs approved, adjudicated outcome records for one source. The adapters and approval checks already exist in [v3/external.py](../../v3/external.py). AgentDojo is the best first candidate because it separates task completion from prohibited effects.
2. **Give detectors separate evidence.** Disagreement is most likely to help when monitors do not all read the same prefix. Test one monitor that verifies state independently.
3. **Make recovery risk-aware.** B7 rechecked the grant and restored prohibited actions with valid ones. A new version should rescore the action before re-issuing a ticket.
4. **Measure real reviewers.** Run a blinded study of decision accuracy and time on the held cases.
5. **Replace or retune the judge.** Compare prompts and a larger model on development data first. Keep it only if it adds measurable signal.
6. **Repeat with new seeds.** Several independent cohorts would show how much results vary with the generator.

Any of these needs a new locked cohort. The V3 test set has been opened and should now be treated as development data.
