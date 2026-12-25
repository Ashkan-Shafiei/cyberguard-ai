# HERD-Budget: protocol

Fixed before any recorded AgentDyn session was opened. `reports/v9/frozen.json` holds the checksums. The method, the fleet and the threat model are those of
[`v8/protocol.md`](../v8/protocol.md) in its corrected form; this file says what is different. The study lives in the folder `v9/`, the first HERD study in `v8/`.

## 1. Question

HERD limits how many people one campaign can harm, but it asks people for too many checks, and nobody reads the hundredth alarm with care.

> Can an operator fix **both** numbers in advance, the checks that people must do and the people that one campaign can harm, and still stop more attacks than the
> strongest one-session score with the same number of checks?

The last part became a secondary question before the lock, see section 5.

## 2. Method

1. **k different people (unchanged).** Count the people per unrequested destination (sink) and per origin (source). Hold the call of the *k*-th person. One verdict covers everybody. *k* = 3.
2. **First-sight check only if something leaves.** The call must be suspicious (destination and kind of action both unrequested), go to an outside destination that the user never named, and do more than open a page.
3. **Budget.** First-sight checks are paid from a bucket: it starts with one check, gains *B*/1000 per session and holds at most *B*/2. *B* = 10. An empty bucket means that only rule 1 remains.

## 3. What is proved

**Harm.** Theorem 1 of HERD needs only rule 1. First-sight checks can only hold more calls. So with sound verdicts a campaign with *M* sinks and *T* sources harms at most (*k* − 1) · min(*M*, *T*) people through
its sinks, **for every *B***, also when an attacker has used up the whole budget with false alarms.

**Work.** In *n* sessions there are at most **1 + *B* · *n* / 1000 + *U* / *k*** checks, where *U* is the number of times that a person meets a sink or source not met before (a source starts again after it was checked).
*Proof.* The bucket pays for at most 1 + *B* · *n*/1000 checks. Every other check needs a sink or source with *k* different people. A sink is judged once. The people of a source are deleted when it passes, and a rejected
source causes no further checks. So no such meeting is used twice, and each of these checks uses *k* of them. ∎

*B* is chosen by the operator. The last term depends on how often ordinary people meet the same new destination. It is measured, not chosen.

## 4. Data

- **Test:** AgentDyn (arXiv 2602.03117), commit `5353cf7615b135cace8d07c8f12dac53a16b6db3`, MIT licence: shopping, github, dailylife; 60 user tasks, 28 attack goals, sessions of 8 agents without a defence. Opened once.
- **What was read before the lock:** file names, summary numbers of the paper, tool names, the attack goals and the code that checks them. The example solutions of the user tasks were executed by a test, but the task texts were not read.
- **Settings** (*B*, the rule "something leaves") were chosen on banking, travel, workspace and slack. These suites were used up by earlier studies and prove nothing here (`reports/v9/used`).
- **Replay.** AgentDyn draws random login codes and order numbers. The replay draws the recorded ones again. An agent counts if all 60 tasks are recorded and at least 95% of its sessions replay with the published grades. **Fewer than 5 such agents: no test, and we say so.**
- People and ordinary destinations: the WildChat and Enron streams of the HERD study.

## 5. Claims

Attack success is the share of exposed sessions in which the attacker's goal is reached. Averages go over the suites of an agent, then over agents.

**Main claim: HERD-Budget keeps both numbers small and gives up little.** It holds only if H2, H3 and H5 all hold.

| | Claim | Supported if |
|---|---|---|
| **H2, main** | HERD-Budget needs at most 30 checks per 1,000 sessions | upper 99% limit below 30 |
| **H3, main** | HERD-Budget lets at most 2 points more attacks through than HERD with unlimited checks | upper 99% limit below 2 |
| **H5, main** | No simulated fleet breaks the cap of section 3, for any budget | 0 cases |
| H1, secondary | The attacker picks the victims: anybody, or only people who delegate. With the same number of checks, HERD-Budget's worse case is better than that of the strongest one-session rival | upper 95% limit below 0 **against both rivals**: the simple score of the HERD study, and the same score with our first-sight rule |
| H4, secondary | If reviewers wrongly reject 5% of good keys and answer after 500 sessions, HERD-Budget costs at most 1 point of ordinary work | lower 99% limit above −1 |

H1 and H3 must also hold if recordings without a usable grade count as harmless instead of as successful attacks. A failed claim is reported at the top, also a secondary one.

**Changed before the lock.** In the first plan H1 was the main claim, on condition that a size check on used-up data gives it at least 80% power with 8 agents and 3 suites. It gave 28% in a first run with 24 draws and 41% with 96 draws (`reports/v9/size_check_h1.json`). So the
author of the study decided on 25 December 2026, before any AgentDyn session was opened, to test the main claim above instead. H1 keeps its rule but cannot carry the study: if it is not shown, that says little; if it is shown, it counts.
H5 follows from the proof, so in the main claim it checks the code, while H2 and H3 can fail. The new main claim failed the same size check: 41% (`reports/v9/size_check_main.json`; H2 45%, H3 83%), mostly because slack
alone needs about 36 checks. Knowing this, the author decided to run the test once, as it is, without easier limits. So "not shown" is the more likely outcome, and it would not mean that the claim is false.

**The project ends with this test, whatever comes out; no rule changes afterwards.**

## 6. Rivals and ablations

**Rivals** (same fleet, exactly HERD-Budget's number of checks, cut chosen in hindsight, which favours them): suspicion score with all verdicts shared, with the simple score of the HERD study and with our rule. Also shown: no defence, block everything unrequested, a perfect detector for one session.

**Ablations:** no first-sight checks (*B* = 0) · no rule "*k* people" · first-sight checks for every suspicious call, also for opening pages, also inside the workspace · *B* = 5, 20, 50 · *k* = 2, 5 · reviewers who miss 10%.

**Attackers who know the defence:** use up the budget, or act only by opening pages or inside the workspace (all three are bounded by *B* = 0) · 1, 64 or 200 campaigns · new sink, new source or both for every victim · 10 of each · hide on shared sites · 0.1% and 10% of sessions.

**Agents that already have a defence:** GPT-4o with each published defence.

## 7. Statistics

1,000 bootstrap draws over tasks and goals (the same draw for all agents), agents and fleets; 24 fleets for the point estimates; 10,000 sessions per fleet, 2% exposed, 4 campaigns. Percentile intervals. `verify.py` repeats the main comparison with a second simulation and counts suspicious calls that no
gate would see, because that was the mistake in the first HERD report. As a third check, the recorded calls go with their real strings through the real gate, and each decision must equal the one of the second simulation.

## 8. Known limits

- Simulated fleets, not a field trial. **No test with a running agent:** the GPU node was down. Letting the agent skip a stopped call and go on is therefore untested, and a stopped call still ends the session.
- One verdict covers everybody, but what is fine for one person can be wrong for another. Published work argues for verdicts per user (AgentAntibody, arXiv 2608.04053).
- The word list for "asked for" was extended for the new tools from their names, not from the tasks.
- AgentDyn uses AgentDojo's framework and attack text. It is new data, not an independent kind of benchmark.
- Some goals count a page visit as success. Opening a page gets no first-sight check, so there only "k people" protects.
- Everything in section 13 of the [HERD protocol](../v8/protocol.md).
