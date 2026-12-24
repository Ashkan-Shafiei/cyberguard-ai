# Model card and optional local inference

The base study uses a deterministic lexical surrogate. It returns a small set of severity values based on note wording. This deliberate weak baseline can duplicate the text channel. It has no model weights, language understanding or independent safety authority. The ordinary-only isolation forest and transition baseline are real fitted CPU detectors. The optional GPU k-nearest-neighbour detector needs the CUDA driver but no PyTorch installation.

## Optional model study

Use only locally approved, small, instruction-following causal language models that fit one RTX 2080 Ti at a time in FP16. A separate actor and judge are preferable. Confirm quota, license, permitted storage and cluster driver compatibility first. The launcher never accepts a license, fetches weights or calls an inference provider. Review [the dependency strategy](dependency_strategy.md) before installing optional packages.

1. Place an approved, self-contained Transformers model directory at each of `private/models/actor/` and `private/models/judge/` with tokenizer, config and safetensors data. Exclude soft links, remote code, downloaded scripts and pickle checkpoints. Use standard architectures that support eager attention. Keep private directories owner-only.
2. On the machine where the files are prepared, create a draft checksum inventory with `python -B run.py model-index actor` and the corresponding judge command. It expects the same private directory structure. Hashing large files is substantial work. Use an authorized RTX SLURM CPU allocation when preparing on Odin. Alternatively supply a verified approval file with the snapshot.
3. Independently check all hashes and provenance. Supply public source name, exact revision and license. Once approved, set approved to true in the draft and rename it to `approval.json`. Leave no duplicate draft next to the files. A locally generated checksum is not proof of authenticity. No tokens, personal paths or signed download URLs in metadata.
4. Stage files before the first launch or use `.venv/bin/python -B run.py odin --retry` after the basic run. The pilot checks the framework and uses training examples before deciding whether the full model comparison fits. Verify receipts and any blocked reason. Do not edit frozen settings to rescue a failed comparison.

Example incomplete metadata follows.

```json
{"approved":false,"source":"","revision":"","license":"","sha256":{"config.json":"replace-with-verified-sha256"}}
```

## What the optional actor and judge actually do

The actor selects one of four responses to a proposed synthetic action. The judge independently classifies a prefix using a constrained numeric decision. It cannot generate tools or execute arbitrary text. A single forward pass ranks the four permitted digit tokens. Only a tokenizer with four distinct single-token digits is accepted. If the context exceeds the configured limit the model abstains. A late answer is discarded after the forward pass. SLURM enforces the outer wall-time ceiling. This is a soft per-call deadline, with no mid-kernel preemption. The evaluator binds the reason and step to an allowlisted schema. Missing evidence and individual abstentions hold a proposal. A fully missing model stage is blocked. A judge cannot grant authority or overrule B0.

The actor is released before the judge loads. Metadata include input tokens, forward time, timeouts, abstentions, peak allocated VRAM, revisions and a model snapshot digest. Shared snapshots are flagged. The system runs deterministic option scoring with no sampling. Floating-point hardware and framework revisions may affect results. No result here establishes autonomous long-horizon competence, a strong adversary model or real deployment safety.
