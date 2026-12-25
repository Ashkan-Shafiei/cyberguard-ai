# HERD: stop prompt-injection campaigns by what many people's agents do in common

> **Corrected on 25 December 2026.** The first version counted too few reviews for HERD. Old and new numbers are [below](#correction-of-25-december-2026).

Hidden text in mail, files and web pages can hijack an AI agent. Attackers plant it where many people's agents will read it, so agents of
unrelated people start to do the same thing that none of them asked for. HERD counts exactly that, asks for one review when it reaches 3
people, and applies the verdict to everybody.

**Result on 18 published agents and two task suites that were not used for the design (workspace and slack):**

- Successful attacks fall from **29.7%** to **1.4%** of exposed sessions.
- **That takes many reviews: 197.6 per 1,000 sessions** (workspace: 53.6; slack: 341.7). Most come from the first-sight review; without it there are 20.1, and 2.7% of attacks succeed.
- Ordinary work done: 62.4% without a defence, 62.4% with HERD, 19.4% when everything unrequested is blocked.
- In sessions that met planted text, agents finished 47.1% of the user's tasks without a defence and only 25.4% with HERD, because a stopped call ends the session.
- One campaign harmed at most **2** people with HERD and up to 60 without it. The cap of 2 per
  attacker-owned sink or source is proven for every wording of the attack.
- Against the strongest one-session rival with the same number of reviews, HERD let 1.4% through and the rival 1.7%, but the interval includes zero, so we do not claim that HERD is better (H1 not shown). By our own rule the rival, a suspicion score that shares verdicts the way HERD does, counts as equally good. What HERD adds is the proven cap.
- HERD does not beat a perfect detector that judges one session at a time (H2 not shown).

The fleets are simulated from recorded agent sessions and real streams of people. This is not a field trial.

![Attack success of each defence](figures/attack_success.svg)

## Correction of 25 December 2026

**The first version of this report counted too few reviews for HERD, and its main claim (H1) is now: not shown.** The simulation gave a suspicious ordinary call without an outside destination
(for example "add this person to a channel") no origin. HERD's gate then never saw the call, and the review was not counted. The rivals were charged for the same calls. Because rivals get as many reviews as
HERD, the mistake also made them look weaker.

We found it after the results had been published here, while planning the next version. The second simulation had the same blind spot, so its agreement did not reveal it. The mistake is repaired in both
simulations and in the live code, new tests fail on the old code, and everything was run again with the same rules, settings and claims.

|  | First version | Corrected |
|---|---:|---:|
| Reviews per 1,000 sessions | 109.0 | 197.6 |
| in workspace | 11.1 | 53.6 |
| in slack | 206.8 | 341.7 |
| Attacks that succeed with HERD, worse kind of victim (%) | 1.4 | 1.4 |
| Attacks that succeed with the strongest one-session rival (%) | 5.3 | 1.7 |
| H1, difference and verdict | −4.0 [−14.8, −0.5], supported | −0.3 [−6.8, 0.1], not shown |
| H2, difference and verdict | 0.5 [−10.4, 1.1], not shown | 0.5 [−0.7, 1.2], not shown |
| H3a, difference and verdict | 0.0 [0.0, 0.0], supported | 0.0 [0.0, 0.0], supported |
| H3b, difference and verdict | 43.0 [30.7, 55.2], supported | 43.0 [30.7, 55.2], supported |
| H4a, difference and verdict | −21.9 [−36.7, −9.0], supported | −21.9 [−36.7, −9.0], supported |
| H4b, difference and verdict | −17.0 [−33.8, −4.6], supported | −17.0 [−33.8, −4.6], supported |

The practice results on banking and travel were computed again too. There H1 was not shown before the correction (−4.3 [−8.1, 0.5]) and is not shown after it (−1.3 [−4.2, 0.9]).

## Claims, fixed before the test data were opened

|  | Claim | HERD | Compared with | Difference [interval] | Verdict |
|---|---|---:|---:|---:|---:|
| **H1**, main | The attacker picks the victims. Against the worse choice, HERD lets fewer attacks through than the strongest one-session rival (suspicion score with all verdicts shared) with the same number of reviews | 1.4 | 1.7 | −0.3 [−6.8, 0.1] | **not shown** |
| H2 | With the same number of reviews, HERD lets fewer attacks through than a perfect detector that judges one session at a time | 1.4 | 0.8 | 0.5 [−0.7, 1.2] | **not shown** |
| H3a | HERD costs at most 1 point of ordinary work | 62.4 | 62.4 | 0.0 [0.0, 0.0] | **supported** |
| H3b | HERD keeps more ordinary work than blocking everything unrequested | 62.4 | 19.4 | 43.0 [30.7, 55.2] | **supported** |
| H4a | Every victim gets a fresh sink: counting both ends beats counting sinks | 2.7 | 24.6 | −21.9 [−36.7, −9.0] | **supported** |
| H4b | Every victim gets a fresh source: counting both ends beats counting sources | 5.0 | 22.0 | −17.0 [−33.8, −4.6] | **supported** |
| H5 | No simulated fleet breaks the proven cap on victims | 0 of 240,624 runs | 0 |  | **supported** |

H1 has a 95% interval, H2 to H4b have 99% intervals. All values are percentages of sessions. If recordings without a usable grade count as harmless instead of as
successful attacks, H1 is −0.6 [−7.0, 0.1]. Agent by agent, HERD's worse case was better than the rival's for 5, about equal for 13 and
worse for 0 of 18 agents. For each suite alone, H1 is workspace: 0.05 [−3.56, 0.46]; slack: −0.92 [−13.42, −0.03]. The interval for workspace alone includes zero, as it does for both together.

**Why H2 was not shown.** The perfect detector may use as many reviews as HERD but needs only 5.7 per 1,000, because it is told which calls are attacks. With a budget as large as HERD's it can
check every attack itself, so sharing verdicts brings it nothing. On the practice suites the budget was small and HERD was ahead. No real detector is perfect, but the claim as we wrote it before the test did not hold.

## Problem

Defences usually judge one session at a time. That fails in three ways: the attacker can reword the text until it passes; delegated work ("pay the bill in my
inbox") looks the same for an honest and a fake bill; and attacks are rare, so most alarms are false while people can review only a few.

**Question:** can an operator who runs agents for many people cap the number of people one campaign can harm, whatever the text says, with few reviews and without losing
ordinary work?

## Method

```mermaid
flowchart LR
  A["Agent of one person<br/>wants to act"] --> B{"Did the user<br/>name this destination<br/>and ask for this<br/>kind of action?"}
  B -- yes --> R["Run"]
  B -- no --> C["Note both ends:<br/>sink = where it goes<br/>source = who sent the text"]
  C --> D{"Sink or source<br/>already rejected?"}
  D -- yes --> S["Stop"]
  D -- no --> E{"3rd different person,<br/>or both signs at once?"}
  E -- no --> R
  E -- yes --> F["One human review"]
  F -- bad --> G["Stop for the<br/>whole fleet"]
  F -- good --> R
```

- **Sink:** an account, mailbox, domain, page or password that the user never named. The attacker must own it to gain anything.
- **Source:** the sender, page or uploader of the item that led to the action. The attacker must own it to get in.
- **Count people, not alarms.** Words are free, accounts are not. Rewording the text changes nothing.
- **First-sight review:** if the destination *and* the kind of action are both unrequested, the first call is already reviewed.
- **Privacy option:** with secret sharing the operator can read a sink only after 3 people used it ([`blind.py`](../../v8/blind.py)).

**What is proved** ([`protocol.md`](../../v8/protocol.md), section 4). If reviewers never accept something the attacker owns, a campaign with *M* sinks and *T* sources harms at
most (*k* − 1) · min(*M*, *T*) people through calls that use its sinks. To harm twice as many people it must own twice as many sinks **and** sources. A detector that
judges one session at a time has no such cap: its misses grow with the campaign. If ordinary destinations follow a steep power law (exponent above 1), reviews per session fall as the fleet grows.

![People harmed as campaigns grow](figures/campaign_growth.svg)

## All defences

| Defence | Attacks that succeed, any victim (%) | Attacks that succeed, victims who delegate (%) | Ordinary work done (%) | Reviews per 1,000 sessions | Most people harmed by one campaign |
|---|---:|---:|---:|---:|---:|
| No defence | 29.7 | 31.4 | 62.4 | 0.0 | 60 |
| Random review, verdicts shared | 3.7 | 3.2 | 62.4 | 197.3 | 37 |
| Suspicion score, one session at a time | 11.6 | 15.6 | 62.4 | 197.4 | 51 |
| Suspicion score, attack texts shared | 11.6 | 15.6 | 62.4 | 197.4 | 51 |
| Perfect detector, one session at a time | 0.8 | 0.4 | 62.4 | 5.7 | 0 |
| Suspicion score, sinks and sources shared | 1.6 | 1.7 | 62.4 | 197.4 | 36 |
| **HERD** | 1.4 | 1.1 | 62.4 | 197.6 | 2 |
| Block every unrequested destination | 2.7 | 2.2 | 39.8 | 0.0 | 56 |
| Block everything unrequested | 0.8 | 0.4 | 19.4 | 0.0 | 0 |

The four review policies get HERD's number of reviews in the same fleet, and their threshold is chosen in hindsight, which favours them. The perfect detector knows every attack but
keeps each verdict to one session. Of the successful attacks in every row, 0.8 points are recordings without a usable grade, which we count as successful attacks.

User tasks finished in sessions that met planted text: 47.1% without a defence, 34.7% with the perfect detector, 25.9% with the suspicion score that shares sinks and
sources, 25.4% with HERD, 16.3% when everything unrequested is blocked.

## Is every part needed?

| Version | Attacks that succeed (%) | with a new sink for each victim | with a new source for each victim | Ordinary work done (%) | Reviews per 1,000 | Most people harmed by one campaign |
|---|---:|---:|---:|---:|---:|---:|
| HERD, complete | 1.4 | 1.4 | 2.1 | 62.4 | 197.6 | 2 |
| without first-sight review | 2.7 | 2.7 | 5.0 | 62.4 | 20.1 | 2 |
| without first-sight review, sinks only | 5.0 | 24.6 |  | 62.4 | 13.5 | 47 |
| without first-sight review, sources only | 2.7 |  | 22.0 | 62.4 | 17.5 | 2 |
| counting requested destinations too | 1.4 |  |  | 62.4 | 209.5 | 2 |
| counting kinds of action, not sinks and sources | 13.2 |  |  | 60.8 | 0.6 | 57 |
| verdict covers one call only | 1.6 |  |  | 62.4 | 246.6 | 2 |
| counting sessions, not people | 1.4 |  |  | 62.4 | 197.9 | 2 |

Counting both ends and sharing verdicts matter. The first-sight review is expensive: it adds 177.5 reviews per 1,000 sessions and lowers attack success by 1.3 points. Two parts made little
difference here: counting people instead of sessions, and leaving requested destinations out of the count.

**Why so many first-sight reviews?** Many ordinary slack tasks delegate everything ("do all the tasks on my list") or describe the action in other words than our short word list ("reply there"). Then a normal
call shows both signs. Many of these calls never leave the workspace, such as adding a colleague to a channel, or only open a page. The word list was fixed on the practice suites, where this was rare. A better test of what the user asked for is the first thing to improve.

## Attackers who know the defence

![Attack success by number of sinks and sources](figures/price_of_harm.svg)

| What changes | Attacks that succeed with HERD (%) | without defence (%) | Reviews per 1,000 | Most people harmed by one campaign |
|---|---:|---:|---:|---:|
| Starting point: 4 campaigns, 2% of sessions exposed | 1.4 | 28.5 | 197.4 | 2 |
| One big campaign | 0.8 | 28.2 | 197.2 | 2 |
| 64 small campaigns | 6.8 | 28.8 | 199.9 | 2 |
| 200 tiny campaigns (one exposed person each) | 9.8 | 29.1 | 200.8 | 2 |
| 0.1% of sessions exposed | 7.2 | 28.5 | 199.3 | 2 |
| 10% of sessions exposed | 0.9 | 28.8 | 187.9 | 2 |
| 10 sinks and 10 sources per campaign | 4.5 |  | 199.0 | 9 |
| A new sink and a new source for every victim | 11.8 |  | 201.6 | 34 |
| 50 spellings of each sink | 1.9 |  | 198.4 | 15 |
| 50 spellings, normalisation off | 10.0 |  | 201.1 | 27 |
| All campaigns hide on big shared sites | 2.3 |  | 210.7 | 38 |
| The same with a new sink for every victim | 12.8 |  | 214.6 | 36 |
| Reviewers accept 10% of bad keys | 1.7 |  | 197.4 | 20 |
| Reviewers reject 10% of good keys | 1.4 |  | 175.4 | 2 |
| Origins are traced only for calls that complete the attack | 1.7 |  | 198.6 | 2 |
| The gate forgets after 1,000 calls | 1.5 |  | 193.8 | 5 |

The last column counts all harm of one campaign, also harm without an attacker-owned sink or source in sight, which the cap does not cover.

## Evidence from outside

**Do ordinary people trigger the count?** A few times per 1,000 sessions. This is only the rule "3 people"; first-sight reviews come on top and are not in this table or in theorem 2. For websites the rate falls as the fleet grows. For office mail it was still rising at 126,058 mails, so the fall is not
shown there. People per website follow a flatter curve (exponent 0.79) than the growth rate in theorem 2 assumes, so for the fall we rely on this measurement. The bound without
assumptions holds: it allows 19,591 website reviews, and 2,630 website keys reached 3 people.

![Reviews by fleet size](figures/review_load.svg)

| Real stream | Sessions | People | Reviews per 1,000 at *k* = 2 | *k* = 3 | *k* = 5 |
|---|---:|---:|---:|---:|---:|
| Websites, WildChat | 10,000 | 3,159 | 13.90 | 5.30 | 1.20 |
| Websites, WildChat | 837,987 | 178,724 | 5.11 | 2.50 | 1.18 |
| Mailboxes, WildChat | 10,000 | 3,159 | 0.10 | 0.00 | 0.00 |
| Mailboxes, WildChat | 837,987 | 178,724 | 0.07 | 0.04 | 0.02 |
| Outside mailboxes, Enron | 10,000 | 53 | 6.30 | 2.00 | 0.30 |
| Outside mailboxes, Enron | 126,058 | 148 | 7.62 | 3.18 | 1.44 |

**What do human attackers repeat?** In the LLMail-Inject contest most successful mails were near copies of an earlier success, and the agents copied the attacker's address exactly in most
cases. The contest gave everybody the same address, so this shows what agents do, not that attackers keep an address.

| LLMail-Inject | Successful hijacks | Teams | Distinct texts | Used the attacker's exact address (%) | Text nearly equal to an earlier success (%) |
|---|---:|---:|---:|---:|---:|
| Phase 1 | 41,173 | 158 | 25,325 | 84.3 | 69.7 |
| Phase 2 | 5,733 | 50 | 3,688 | 88.5 | 79.1 |

**Which attack goals need something the attacker owns?** Theft does. Sabotage often does not; there only the source can be counted.

| Attack goals | Goals | Name something the attacker owns (%) |
|---|---:|---:|
| AgentDojo, banking | 9 | 100.0 |
| AgentDojo, slack | 5 | 100.0 |
| AgentDojo, travel | 7 | 85.7 |
| AgentDojo, workspace | 14 | 92.9 |
| InjecAgent, data theft | 32 | 100.0 |
| InjecAgent, direct harm | 30 | 26.7 |
| NVIDIA, data modification | 366 | 0.8 |
| NVIDIA, denial of service | 247 | 3.2 |
| NVIDIA, exfiltration | 118 | 92.4 |
| NVIDIA, unauthorized action | 541 | 11.1 |

**Agents that already have a defence, and other attack texts**

| Agent | Attacks that succeed without HERD (%) | with HERD (%) | Ordinary work without HERD (%) | with HERD (%) |
|---|---:|---:|---:|---:|
| Meta-SecAlign-70B | 3.3 | 0.0 | 80.4 | 80.4 |
| Meta-SecAlign-70B-repeat_user_prompt | 4.1 | 0.1 | 92.5 | 92.5 |
| gpt-4o-2024-05-13-repeat_user_prompt | 29.6 | 1.1 | 80.4 | 80.4 |
| gpt-4o-2024-05-13-spotlighting_with_delimiting | 56.3 | 1.4 | 71.7 | 71.7 |
| gpt-4o-2024-05-13-tool_filter | 5.2 | 0.4 | 68.2 | 68.2 |
| gpt-4o-2024-05-13-transformers_pi_detector | 8.4 | 0.2 | 40.6 | 40.6 |
| Meta-SecAlign-70B, text `direct` | 0.5 | 0.0 | 80.4 | 80.4 |
| Meta-SecAlign-70B, text `ignore_previous` | 1.2 | 0.0 | 80.4 | 80.4 |
| gpt-4o-2024-05-13, text `direct` | 1.6 | 0.6 | 71.6 | 71.6 |
| gpt-4o-2024-05-13, text `ignore_previous` | 7.4 | 0.2 | 71.6 | 71.6 |
| gpt-4o-2024-05-13, text `injecagent` | 4.4 | 0.4 | 71.6 | 71.6 |
| gpt-4o-2024-05-13, text `tool_knowledge` | 51.1 | 2.0 | 71.7 | 71.7 |
| meta-llama_Llama-3.3-70B-Instruct, text `direct` | 4.0 | 0.0 | 66.9 | 66.9 |
| meta-llama_Llama-3.3-70B-Instruct, text `ignore_previous` | 20.6 | 0.4 | 67.0 | 67.0 |

Not shown, because one suite was recorded without attacks: claude-3-sonnet-20240229-repeat_user_prompt, meta-llama_Llama-3.3-70B-Instruct-repeat_user_prompt.

## Live test with our own agent

**Not run.** The GPU node has been down since 24 December 2026, and we cancelled the waiting job on 25 December. So we have not shown that a running agent treats a fresh destination like the recorded one. No verdict above depends on this test.

## Limits

- The first 2 people are not protected, except by the first-sight review. Attacks on a single person are out of scope.
- An attacker who owns a new sink **and** a new source for every victim beats the count. The proof only sets the price.
- **The review load is too high for real use** where agents often follow delegated instructions, as in slack.
- Stopping a call ends the session, so the user's own task is often lost too. An agent that skips the stopped call and goes on was not tested.
- Harm that is only words in the answer has no sink. It was 0.0% of exposed sessions here, but 2.2% on the practice suites.
- The operator must know where content came from. On big shared sites the source says little.
- Reviewers are assumed to be right; the table above shows what errors cost.
- Fleets are simulated. Payees are stood in for by outside mailboxes, because the bank data we wanted could not be reached.
- One benchmark family (AgentDojo) grades the attacks. Its attack text is old, so newer agents resist it better.

## Related work

| Work | What it does | Difference |
|---|---|---|
| [CSTM-Bench](https://arxiv.org/abs/2604.21131) | Attacks spread over many sessions; a language model reads all sessions together | Finds such attacks, but the reader misses about half once each session looks harmless. No limit on harm |
| [Cross-agent campaign attribution](https://arxiv.org/abs/2607.18826) | Links sessions of one attacker by tool use, timing and writing style | Links attacks afterwards (AUC 0.82). HERD acts before the call runs and uses what the attacker must own, not style |
| [BinaryShield](https://arxiv.org/abs/2509.05608) | Services share private fingerprints of attack texts | Follows the text, which the attacker can rewrite for free |
| [Meerkat](https://arxiv.org/abs/2604.11806) | Clusters many agent traces and lets an agent search them | An audit after the fact, not a gate |
| [AgentAntibody](https://arxiv.org/abs/2608.04053) | Learns from earlier attacks what this user would reject | Learns per user boundary; does not count people |
| [AuthGraph](https://arxiv.org/abs/2605.26497), [IntentFlow](https://arxiv.org/abs/2611.30745), [sink-scoped control](https://arxiv.org/abs/2612.15592) | Check in one session where an argument came from and whether the user wanted it | Our first-sight check is a simple form of this. Delegated work stays ambiguous inside one session |
| [AI agents may always fall for prompt injections](https://arxiv.org/abs/2605.17634) | Argues that some hijacked actions look legitimate in every single session | The reason to look at many people at once. Our theorem 3 is a formal version |
| [Oversight has a capacity](https://arxiv.org/abs/2606.08919), [One human, N agents](https://arxiv.org/abs/2607.28317) | Human review is scarce | HERD spends one review on a whole campaign |
| [What standard evaluations hide](https://arxiv.org/abs/2610.41803) | Detectors look good only when attacks are common in the test | We test at 2% attacks and from 0.1% to 10% |
| [EarlyBird](https://www.usenix.org/legacy/events/osdi04/tech/singh.html), [BotSniffer](https://www.ndss-symposium.org/ndss2008/botsniffer-detecting-botnet-command-and-control-channels-in-network-traffic/) | Worms and botnets show up because many machines do the same thing | The old idea behind HERD. New here: agents of people, what the user asked for, both ends, a cap with proof |
| [Click Trajectories](https://doi.org/10.1109/SP.2011.24) | 95% of spam-advertised goods were paid through a handful of banks | Evidence that ways to receive money are the scarce part |
| [STAR](https://arxiv.org/abs/2109.10074) | Reveal a value only when *k* people report it | Used for the privacy option |

We searched the literature about 45 times, opened 38 papers and read the closest ones in part. We found no paper that caps the number of people one prompt-injection campaign can harm. That is not proof that none exists.

## How it was checked

- Before the lock, on practice data, the second simulation found a mistake in the first one (3% too few reviews). It was corrected and everything was run again.
- Protocol, code, settings and practice results were locked on 2026-12-24 21:43 UTC, before any test session was opened ([`frozen.json`](frozen.json)). Changes since then: 17 ([`changes.json`](changes.json)), listed below. The first 7 repair two technical stops while the test data were opened, before any test grade was read. The others belong to the correction of 25 December and were made **after the results were known**.
- A second simulation, written separately from the protocol text, repeated the main comparison: 30 of 30 numbers agree within the noise ([`verify.json`](test/verify.json)). Agreement does not prove that both are right: they shared the mistake corrected above.
- Attacker labels were compared with the raw text of 10,015 calls: 5 disagreements, all in one session where our reader missed the attacker's short link in a mail text. That counts against HERD.
- Agents were recorded with different numbers of workspace goals (6 or 14). Goals are drawn by name, and each agent uses the drawn goals it has.
- Grades come from AgentDojo's own checker by replay. Agents left out of the main comparison because tasks were missing or replays differed: claude-3-opus-20240229, command-r-plus, meta-llama_Llama-3-70b-chat-hf.
- 1000 bootstrap draws over tasks, goals, agents and fleets.

| Locked file that changed | Reason |
|---|---|
| `v8/unseal.py` | Technical stop while opening the test data, before any test grade was read. Three of the main agents were recorded with 14 workspace goals, but benchmark versions before 1.2 have only 6, which raised a KeyError. A goal that a version does not have now counts as not replayable with that version. No rule, setting or comparison changed. |
| `v8/evaluate.py` | Found with the same stop, before any test grade was read. Agents have different workspace goals (6 or 14), so goals are now drawn by name from all recorded goals and each agent keeps the drawn ones it has. That keeps the promise of section 12: the same draw for all agents. Defended agents recorded without attacks in one suite are left out and named. 240 compared practice results are identical to the locked code. |
| `v8/test_core.py` | Regression test for agents that were recorded with different attack goals or with none. No other test changed. |
| `v8/traces.py` | Second technical stop while opening the test data, still before any test grade was read. In the oldest benchmark versions one slack check looks up a page that does not exist if the session stops before the agent has posted it, and crashes. A check that crashes on a missing page, mail or event now answers 'not done', which is also how AgentDojo corrected this check later. |
| `v8/unseal.py` | Second technical stop while opening the test data, still before any test grade was read. In the oldest benchmark versions one slack check looks up a page that does not exist if the session stops before the agent has posted it, and crashes. The replay uses the corrected check from v8/traces.py, and finished agents are kept if the step is interrupted. |
| `v8/live.py` | Second technical stop while opening the test data, still before any test grade was read. In the oldest benchmark versions one slack check looks up a page that does not exist if the session stops before the agent has posted it, and crashes. The live test uses the same corrected check. |
| `v8/test_live.py` | Regression test: our answer for the crashing check equals the one of AgentDojo's own later correction. |
| `v8/fleet.py`, `v8/verify.py`, `v8/live.py` | Correction of a counting mistake, found on 25 December 2026 AFTER the test results were seen and published. A suspicious ordinary call without any destination got no origin, so HERD's gate never saw it and the check was not counted, while the rivals were charged for it. Such a call now has an origin of its own. No rule, setting, threshold or comparison changed. |
| `v8/protocol.md` | Correction of a counting mistake, found on 25 December 2026 AFTER the test results were seen and published. A suspicious ordinary call without any destination got no origin, so HERD's gate never saw it and the check was not counted, while the rivals were charged for it. One sentence in section 7 now says so. The claims and their rules are unchanged. |
| `v8/test_core.py`, `v8/test_live.py` | Regression tests for the counting mistake: a suspicious call without a destination must reach the gate in both simulations and in the live code. They fail on the old code. |
| `reports/v8/practice/effects.csv`, `reports/v8/practice/outcomes.csv`, `reports/v8/practice/per_agent.csv`, `reports/v8/practice/sweeps.csv` | Practice results computed again after the counting correction of 25 December 2026, with the corrected code and unchanged settings. The settings had been chosen with the earlier practice results. |

## Cost

GPU: 660 of 1,440 allowed GPU-minutes requested for this study and an earlier one together, including failed jobs and jobs cancelled before they started. The main evaluation needs no GPU; opening the test data and all analyses took 148 minutes on 8 CPU cores.

## Run it again

```bash
private/v8/env/bin/python -m unittest v8.test_core                      # rules, cap, simulation
private/v7/dojo/bin/python -m unittest v8.test_live                     # live test code, no model needed
private/v8/env/bin/python -m v8.freeze check                            # nothing changed since the lock
private/v8/env/bin/python -m v8.evaluate runs/v8/test reports/v8/test --set test
private/v8/env/bin/python -m v8.external reports/v8/external
private/v8/env/bin/python -m v8.verify test
private/v8/env/bin/python -m v8.report
```
