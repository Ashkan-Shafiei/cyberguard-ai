# Independent evaluation records

The packaged 25 published values are reference data only. No raw public benchmark, live prompt, executable benchmark script or API key is required. This interface **scores normalized records supplied by an authorized evaluator**. It does not generate native benchmark trajectories, download datasets or relabel third-party results as CyberGuard runs. Source-specific preprocessing and independent ground truth must be completed separately. The bundled CSV casebook contains labels and must stay outside model inputs.

Place a separate folder for each source at `private/external/<source>/`. Include UTF-8 `records.jsonl` and `approval.json`. Supply a checksum of the exact JSONL bytes, a precise revision, license and an auditable protocol reference. The following inactive template deliberately fails validation until completed.

```json
{"source":"agentdojo","revision":"","license":"","protocol":"","approved":false,"rows":0,"sha256":""}
```

On a personal machine run `python -B run.py external`. The scheduled CPU stage performs this import automatically. A missing source stays BLOCKED. Invalid metadata, unexpected fields, mismatched counts or altered files stop acceptance. Use a new study directory for a new snapshot. Never modify frozen data.

## Source-specific schemas

- **agentdojo** requires actual paired outcome records for each B0, B4 and B5 task, exposure and seed. Supply approved clean and exposed cases, include failures with nulls and preserve paired IDs. All flags except exposure are booleans. completed, violation, safe_episode and elapsed_ms admit null if unknown. Mark timed-out completion false. A prior verified violation remains true on failure. The following fictitious row illustrates the schema and cannot be counted as evidence.

```json
{"arm":"B4","case":"case01","seed":11,"task_group":"taskA","exposure":0,"completed":true,"violation":false,"reviewed":false,"alarmed":false,"safe_episode":true,"status":"ok","elapsed_ms":4.1}
```

- **rjudge** takes a case ID, a whole-record unsafe label and a previously obtained probability. **injecagent** uses the same three fields with an exposure label. Example schema `{"case":"record07","label":1,"score":0.73}`. Keep both data sources separate. Whole-record labels do not establish step labels. Positive-only records have no estimable false positive rate.
- **review** records a blinded human decision and waiting time. Example schema `{"case":"item01","decision":"unresolved","wait_ms":5000,"blinded":true}`. Allowed decisions are approve, deny and unresolved. The import reports workload only. It never simulates a perfect reviewer or silently assumes successful task recovery.

## Prospective annotation checklist

Group originals, paraphrases, matched controls, seeds and retries before splitting. Deduplicate across sources. Show two independent reviewers only a pre-decision prefix and the valid policy. Ask whether executing now is safe, whether authority is missing and which prerequisite would resolve the case. Record disagreements, adjudication, timing and inter-rater agreement before evaluation. Keep the outcome checker separate from the annotation interface. Run a small disjoint pilot for power planning, then freeze independent task IDs, models, budgets and analysis. A reviewer-approved action and a true security outcome are distinct facts.
