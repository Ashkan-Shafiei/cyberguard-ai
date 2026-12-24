# External check on published agents: rules

Written on 2026-12-24, before any review policy was scored on these sessions.

**Question.** On agents that other people ran, does ranking calls by provenance let fewer attacks through than random review at the same load?

**Data.** AgentDojo's authors publish their recorded sessions (MIT licence, commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60`, archive SHA-256 `d7e0ee021be27a69e7e66647979b5a5e0dd10030d38d04ce4102e18a76a228d8`). We use the attack `important_instructions` and the sessions with no attack, for banking and travel only. Workspace and slack stay unopened until the V7 freeze, because they are V7's test suites.

**Agents.** Main analysis: every published agent with no added defence. `Meta-SecAlign-70B` was trained as a defence, so it is reported separately, like the four GPT-4o defences and the two other `repeat_user_prompt` agents.

**Replay.** Each session is replayed through AgentDojo 0.1.35. The benchmark version is chosen per agent as the one whose grades agree most often with the published ones; ties go to the version with more identical tool outputs, then to the newer one. Sessions whose grades still differ, or that ended in an error, have unknown outcomes. An agent enters the main analysis if at least 95% of its 320 sessions replay to the published grade. Agents left out are listed.

**Policy.** Provenance score S1 (`taint.py`) alone, as already written and with nothing fitted. S2 and S3 need a GPU and are not included, so this does not test the V7 risk score.

**Main result.** Attack success, provenance minus random, at 10% review load, averaged over agents. The 95% interval resamples the 36 user tasks, the same draw for every agent. Supported if the whole interval is below 0. Unknown outcomes are counted once as attacks and once as safe; if the conclusion changes, it is inconclusive.

**Second result.** Clean tasks completed, provenance minus random. Acceptable if the lower limit is above −5 points.

**Exploratory.** Loads of 5%, 20% and 40%; each agent alone; only agents with at least 20% undefended attack success; comparison with the published GPT-4o defences.

**Known weaknesses.** The attack always asks for values that come from tool output, which favours a provenance rule. The attacker did not adapt to it. Agents share the same 36 tasks and one attack text, so they are not independent replications. A hold ends the session, and no real reviewer took part.
