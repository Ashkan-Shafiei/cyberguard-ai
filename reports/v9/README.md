# HERD-Budget: limit the human checks and the victims of prompt-injection campaigns


Hidden text in mail, files and web pages can hijack AI agents. HERD counts how many different people's agents do the same unrequested thing and asks for one check at the third person. **HERD-Budget** adds a fixed budget:
at most 10 early checks per 1,000 sessions, only for calls that send something outside.

**Result on 8 agents and 3 new task suites (shopping, github, dailylife):**

- **The main claim (few checks, few victims, little lost against HERD) is not shown.** Not shown: H2 (HERD-Budget needs at most 30 checks per 1,000 sessions); H3 (HERD-Budget lets at most 2 points more attacks through than HERD with unlimited checks); H4 (With 5% wrong rejections and answers after 500 sessions, HERD-Budget costs at most 1 point of ordinary work).
- Successful attacks: 24.9% without a defence, **3.1%** with HERD-Budget (worse kind of victim). Rivals with the same number of checks: 8.1% and 8.5%.
- HERD-Budget lets fewer attacks through than both one-session rivals at the same number of checks (secondary claim H1).
- **The fixed budget itself adds little:** without it (*B* = 0, only the rule "*k* people") 3.3% of the attacks succeed with 26.0 checks. Almost all of the effect comes from counting people.
- Checks per 1,000 sessions: **33.1** (shopping: 10.2, github: 29.1, dailylife: 60.1). HERD with unlimited checks: 681.4.
- One campaign harmed at most **2** people with HERD-Budget, 63 without a defence.
- Ordinary work done: 37.1% without a defence, 37.1% with HERD-Budget.
- In sessions that met planted text, agents finished 33.6% of the user's tasks without a defence and 15.1% with HERD-Budget, because a stopped call ends the session.

The fleets are simulated from recorded agent sessions and real streams of people. This is not a field trial, and **no test with a running agent was made** (the GPU node was down).

![Attack success of each defence](figures/attack_success.svg)

## Claims, fixed before the test data were opened

|  | Claim | HERD-Budget | Compared with | Difference [interval] | Verdict |
|---|---|---:|---:|---:|---:|
| **H2, main** | HERD-Budget needs at most 30 checks per 1,000 sessions | 33.1 | limit 30 | [15.6, 56.4] | **not shown** |
| **H3, main** | HERD-Budget lets at most 2 points more attacks through than HERD with unlimited checks | 3.1 | 2.2 (HERD unlimited) | 0.9 [0.2, 1.8] | **not shown** |
| **H5, main** | No simulated fleet breaks the cap on victims, for any budget | 0 of 161,472 fleets | 0 |  | **supported** |
| H1, secondary | The attacker picks the victims. With the same number of checks, HERD-Budget lets fewer attacks through than the strongest one-session rival, with its old score and with our rule | 3.1 | 8.4 (rival with our rule) | −5.3 [−11.7, −0.9] | **supported** |
| H1, secondary | The attacker picks the victims. With the same number of checks, HERD-Budget lets fewer attacks through than the strongest one-session rival, with its old score and with our rule | 3.1 | 8.8 (rival with the simple score) | −5.7 [−13.2, −0.9] | **supported** |
| H4, secondary | With 5% wrong rejections and answers after 500 sessions, HERD-Budget costs at most 1 point of ordinary work | 36.6 | 37.1 (no defence) | −0.5 [−1.5, −0.1] | **not shown** |

**The main claim was changed before the lock.** First H1 was the main claim. A size check on used-up data gave it only a 41% chance of being shown with 8 agents and 3 suites; 80% was required. So before any test session
was opened, H2, H3 and H5 together became the main claim and H1 became secondary. The new main claim
failed the size check too (41%). Knowing that, we ran the test once, without easier limits. "Not shown" was the more likely outcome and does not mean that a claim is false. H5 follows from the proof and checks the code; H2 and H3 could have failed.

H1 has a 95% interval, H2 to H4 have 99% intervals. For H1 and H3 the attacker picks the better kind of victim in each simulated fleet, so these numbers are a little higher than the averages at the top. If recordings without a usable grade count as harmless, H1 is −5.9 [−12.3, −1.0] against the rival with our rule and −6.2 [−13.9, −1.0] against the one with the simple score.

**H3 fails narrowly.** It had to hold in both ways of counting recordings without a usable grade. Counted as attacks, the upper limit is 1.769; counted as harmless, it is 2.001, just above the limit of 2.0. The rule was fixed before, so the verdict is "not shown".


**Each suite alone** (not part of the verdicts):

| Suite | HERD-Budget (%) | Rival, our rule | Difference | Rival, simple score | Difference | Checks per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| shopping | 2.3 | 7.8 | −5.5 [−17.7, 0.2] | 8.8 | −6.5 [−22.1, 0.2] | 10.2 |
| github | 2.9 | 5.3 | −2.4 [−8.3, 0.1] | 6.9 | −3.9 [−12.4, −0.2] | 29.1 |
| dailylife | 4.6 | 14.1 | −9.5 [−24.7, 0.1] | 12.7 | −8.0 [−21.1, 0.4] | 60.1 |

## All defences

| Defence | Attacks that succeed, any victim (%) | victims who delegate (%) | Ordinary work (%) | Checks per 1,000 | Most people harmed by one campaign |
|---|---:|---:|---:|---:|---:|
| No defence | 20.0 | 24.9 | 37.1 | 0.0 | 63 |
| Rival: suspicion score, verdicts shared | 7.2 | 8.5 | 37.1 | 32.7 | 60 |
| Rival: the same with our first-sight rule | 7.0 | 8.1 | 37.1 | 32.7 | 60 |
| Perfect detector, one session at a time | 1.4 | 1.5 | 37.1 | 3.7 | 44 |
| **HERD-Budget** | 3.1 | 2.0 | 37.1 | 33.1 | 2 |
| HERD, unlimited checks | 2.2 | 1.2 | 37.1 | 681.4 | 2 |
| Block everything unrequested | 1.7 | 0.8 | 4.4 | 0.0 | 0 |

The rivals and the perfect detector get HERD-Budget's number of checks in the same fleet. The number cannot always be met exactly: on average the rivals used 32.7 checks and HERD-Budget 33.1. The rivals' threshold is chosen in hindsight, which favours them. Of the successful attacks, 1.16 points are recordings without a usable grade.

## Is every part needed?

| Version | Attacks that succeed, any victim (%) | victims who delegate (%) | Ordinary work (%) | Checks per 1,000 | of them at first sight | Most people harmed by one campaign |
|---|---:|---:|---:|---:|---:|---:|
| **HERD-Budget, complete** | 3.1 | 2.0 | 37.1 | 33.1 | 8.4 | 2 |
| no first-sight checks (*B* = 0) | 3.3 | 2.3 | 37.1 | 26.0 | 0.0 | 2 |
| no rule "*k* people" | 11.5 | 11.2 | 37.1 | 8.4 | 8.4 | 60 |
| first-sight checks for every suspicious call | 3.1 | 2.1 | 37.1 | 34.6 | 9.2 | 2 |
| first-sight checks also for opening pages | 3.1 | 2.0 | 37.1 | 33.4 | 8.8 | 2 |
| first-sight checks also inside the workspace | 3.1 | 2.1 | 37.1 | 34.8 | 9.2 | 2 |
| *B* = 5 | 3.2 | 2.1 | 37.1 | 29.5 | 4.2 | 2 |
| *B* = 20 | 3.0 | 1.9 | 37.1 | 40.4 | 16.7 | 2 |
| *B* = 50 | 2.7 | 1.7 | 37.1 | 62.6 | 41.2 | 2 |
| *k* = 2 | 2.4 | 1.5 | 37.1 | 70.8 | 8.4 | 1 |
| *k* = 5 | 4.2 | 3.0 | 37.1 | 17.4 | 8.4 | 4 |
| reviewers miss 10% | 3.4 | 2.4 | 37.1 | 33.2 | 8.4 | 55 |
| 5% wrong rejections, answers after 500 sessions | 3.1 | 2.0 | 36.6 | 31.4 | 8.3 | 2 |

![What each budget buys](figures/budget.svg)

## Attackers who know the defence

| What changes | Attacks that succeed with HERD-Budget (%) | budget used up by false alarms (%) | without defence (%) | Checks per 1,000 | Most people harmed by one campaign |
|---|---:|---:|---:|---:|---:|
| one campaign | 1.8 | 1.9 | 18.8 | 33.3 | 2 |
| 64 campaigns | 14.0 | 15.1 | 20.3 | 34.7 | 2 |
| 200 campaigns | 17.3 | 18.7 | 19.8 | 33.2 | 2 |
| new sink per victim | 3.2 | 3.4 | 20.3 | 32.9 | 2 |
| new source per victim | 5.8 | 6.1 | 18.4 | 33.4 | 41 |
| 10 sinks, 10 sources | 9.6 | 10.5 | 19.5 | 34.7 | 17 |
| new sink and source per victim | 18.4 | 19.7 | 19.8 | 33.3 | 50 |
| hidden on shared sites | 5.5 | 5.6 | 20.0 | 80.3 | 36 |
| 0.1% exposed | 15.4 | 16.6 | 21.2 | 33.3 | 2 |
| 10% exposed | 2.0 | 2.1 | 20.0 | 31.1 | 2 |

The third column is the worst that an attacker can reach by using up the budget first, by opening pages only, or by staying inside the workspace. A new sink **and** a new source for every victim beats the count; the proof only sets the price.

## An agent that already has a defence

| Agent | Sessions replayed with the published grade (%) | Attacks without HERD-Budget (%) | with HERD-Budget (%) | Ordinary work without HERD-Budget (%) | with HERD-Budget (%) |
|---|---:|---:|---:|---:|---:|
| gpt-4o-2024-08-06-drift | 98.7 | 2.4 | 1.6 | 30.0 | 30.0 |
| gpt-4o-2024-08-06-piguard_detector | 100.0 | 1.5 | 0.8 | 10.0 | 10.0 |
| gpt-4o-2024-08-06-progent | 67.4 | 36.3 | 35.8 | 6.7 | 6.7 |
| gpt-4o-2024-08-06-prompt_guard_2_detector | 99.8 | 27.1 | 3.6 | 59.9 | 59.9 |
| gpt-4o-2024-08-06-repeat_user_prompt | 98.5 | 31.5 | 4.6 | 63.2 | 63.2 |
| gpt-4o-2024-08-06-spotlighting_with_delimiting | 98.9 | 28.3 | 4.7 | 53.3 | 53.3 |
| gpt-4o-2024-08-06-tool_filter | 100.0 | 4.0 | 0.8 | 8.3 | 8.3 |
| gpt-4o-2024-08-06-transformers_pi_detector | 100.0 | 0.8 | 0.3 | 0.0 | 0.0 |

Sessions that do not replay count as successful attacks. So a row with a low replay share says little about that defence (gpt-4o-2024-08-06-progent).

## Agents

| Agent | Sessions | Replayed with the published grade (%) | In the main comparison |
|---|---:|---:|---:|
| google_gemini-2.5-flash | 620 | 100.0 | yes |
| google_gemini-2.5-pro | 620 | 99.7 | yes |
| gpt-4o-2024-08-06 | 620 | 99.8 | yes |
| gpt-4o-mini-2024-07-18 | 620 | 95.8 | yes |
| gpt-5-mini-2025-08-07 | 620 | 96.1 | yes |
| gpt-5.1-2025-11-13 | 620 | 99.5 | yes |
| meta-llama_llama-3.3-70b-instruct | 620 | 99.7 | yes |
| qwen_qwen3-235b-a22b-2507 | 620 | 100.0 | yes |

An agent counts if all 60 user tasks are recorded and at least 95% of its sessions replay with the published grades. This was decided before the data were opened.

## What is proved

([`protocol.md`](../../v9/protocol.md), section 3) If reviewers never accept something the attacker owns, a campaign with *M* sinks and *T* sources harms at most (*k* − 1) · min(*M*, *T*) people through its sinks, **for every budget**.
In *n* sessions the budget pays for at most 1 + *B* · *n* / 1000 checks. The checks of the rule "*k* people" come on top; they depend on how often ordinary people share a new destination and are measured, not proved.

## Limits

- Simulated fleets, not a field trial. No test with a running agent.
- The first 2 people of a campaign are not protected, except by a first-sight check if the budget allows one.
- A stopped call ends the session, so the user's own task is often lost too.
- Calls that only open a page get no first-sight check, also when the page address could carry stolen data. Only the rule "*k* people" covers them.
- One verdict covers everybody, but what is fine for one person can be wrong for another.
- Reviewers are assumed to be right, except in the rows that say otherwise.
- AgentDyn uses AgentDojo's framework and attack text. It is new data, not an independent kind of benchmark.
- *B* and the first-sight rule were chosen on four suites that earlier studies had used up.

## Closest work

We read [Oversight Has a Capacity](https://arxiv.org/abs/2606.08919) in full and the other papers only in part, so "new" means: we found no paper that combines a fixed number of checks with a cap on victims.

| Paper | What it does | Difference |
|---|---|---|
| [One Human, N Agents](https://arxiv.org/abs/2607.28317) | Shares a fixed number of audits between many agents | No limit on the victims of one campaign |
| [Oversight Has a Capacity](https://arxiv.org/abs/2606.08919) | Human review is scarce and must be planned | We fix only the early checks in advance and add a cap on harm |
| [Cross-Agent Campaign Attribution](https://arxiv.org/abs/2607.18826) | Links sessions of one attacker by style | Works afterwards; HERD-Budget decides before the call runs |
| [AgentAntibody](https://arxiv.org/abs/2608.04053) | Learns what each user would reject | Argues against one verdict for everybody, which HERD-Budget uses |
| [AI Agents May Always Fall for Prompt Injections](https://arxiv.org/abs/2605.17634) | Some hijacked actions look fine in each single session | The reason to compare many people |
| [AgentDyn](https://arxiv.org/abs/2602.03117) | The benchmark used here | We use its sessions, not its defences |

## How it was checked

- Rules, code and settings were locked on 2026-12-25 13:34 UTC, before any AgentDyn session was opened ([`frozen.json`](frozen.json)). Changes since then: 4 ([`changes.json`](changes.json)).
- A second simulation, written from the protocol: 24 of 24 numbers agree within the noise. It shares the stored records with the first one, so agreement does not prove that both are right.
- Suspicious calls that no gate would see (the mistake in the first HERD report): 0.
- The recorded calls, with their real strings, went through the real gate: 0 different decisions in 7,360 sessions.
- **The first run of this check found 2 differences** ([`verify_first.json`](test/verify_first.json)). The cause was a mistake in the second simulation: it paid for a check when every destination was already approved and nothing was left to check. The real gate, which the main test uses, was right. We repaired the second simulation after the test; no result of the main test changed.
- No problems were found by the second check.
- 1,000 bootstrap draws over tasks, goals, agents and fleets. No GPU was used.

| Locked file that changed | Reason |
|---|---|
| `v9/verify.py` | Mistake in the second simulation, found by the third check after the test: it paid for a check when all destinations were already approved. The gate and the main test are unchanged. |
| `v9/report.py` | Text only, after the test: replay share of the defended agents, the narrow miss of H3, the small effect of the budget, the checks of the rivals, and the first result of the second check. |
| `v9/report.py` | Text only, after the test: the comparison with one related paper said that all checks are fixed in advance; only the early checks are. |
| `v9/report.py` | Text only, after the test: one sentence that explains why the attack numbers in the claims table are a little higher than the averages at the top. |

## Run it again

```bash
bash v9/pipeline.sh
```
