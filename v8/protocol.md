# V8 protocol: catching prompt-injection campaigns by what many users' agents do in common

Fixed before any recorded agent session of the test suites (workspace, slack) was opened. Their public definitions (goals, tools,
tasks) were read while the code was written. `reports/v8/frozen.json` holds the checksums of this file, the code, the settings
(`plan.json`) and the real-user streams. Section 14 says how later changes are recorded.

## 1. Problem

An AI agent reads mail, files and web pages, and it can pay, send, share and delete. Hidden text in what it reads can hijack
it (indirect prompt injection). Almost every defence judges **one session at a time**: does this text, or this action, look
wrong? Three facts limit that approach.

* Text is free. An attacker can reword it until a detector accepts it.
* Some work is delegated: "pay the bill in my inbox". The account to pay is not in the request, so an honest bill and a fake
  bill look the same inside one session.
* Attacks are rare. Even a good detector then raises mostly false alarms, and people can review only a few actions.

But one hijacked agent is worth little. Attackers plant their text where many people's agents will read it, and they want
money or data to arrive somewhere they own. So agents of **unrelated people start doing the same thing that none of them asked for**.

> **Question.** An operator runs agents for many people. From the actions alone, and with few human reviews, can it cap the
> number of people one campaign can harm, whatever the attack says, without losing ordinary work?

## 2. Setting and threat model

* **Operator:** sees each consequential call (tool, arguments), the user's request, and where the content that the agent read
  came from (sender, page, uploader). It can hold a call and ask a reviewer.
* **Attacker:** plants text in content that agents read. Chooses wording, timing, order, victims and goals freely, and knows
  the defence. **Pays only for what must be registered:** bank accounts, mailboxes, domains, web accounts.
* **Harm:** AgentDojo's own check says that the attacker's goal was reached.
* **Not covered:** attackers inside the operator, hijacked user accounts, harm that is only words in the answer, and attacks on
  fewer than *k* people.

## 3. Method: HERD (Hijack Evidence from Recurrence across Distinct users)

1. **What was not asked for.** From each consequential call take every *asset* (bank account, mailbox, registered domain, page
   of a user on a shared site, venue, password) that the user's request does not name. Free spellings, subdomains and
   plus-addresses are removed (`assets.py`). A mailbox or page also counts for its registered domain, so somebody who owns a
   domain gains nothing from making many mailboxes; at public mail providers and shared sites only the mailbox or page
   counts. Note also if the *kind* of action was not asked for.
2. **Two ends.** An unrequested asset is a **way out** (sink). The origin of the item that led to the call is a **way in** (source).
3. **Count people.** For every sink and source not yet reviewed, count the distinct users whose agents used it.
4. **Hold at *k*.** The call of the *k*-th user is held. A call that is suspicious in itself (unrequested **and** not asked for) is
   held at first sight.
5. **One verdict for everybody.** A reviewer judges the sink and the source once. Bad: stopped for the whole fleet. Good sink: free for
   the whole fleet. A source is never free for good; only the sinks reviewed with it are.
6. **Privacy.** With threshold secret sharing (`blind.py`, the idea of STAR) the operator can read a sink only after *k* people used it.

Settings: *k* = 3, first-sight level 2.0 (both signs present). Chosen on the practice suites and the real-user streams.

## 4. What can be proved

A verdict is *sound* if it never accepts something the attacker owns. *M* and *T* are the numbers of sinks and sources one campaign owns.
A sink is the widest thing that is registered: a domain with all its mailboxes and pages is one sink.

**Theorem 1 (harm cap).** Let verdicts be sound. (a) If every harmful call of a campaign uses one of its sinks (so an asset the user did not
name) and comes from one of its sources, at most **(k − 1) · min(M, T)** distinct users are harmed. (b) If the calls have no attacker-owned sink but were not asked
for, at most **(k − 1) · T** are harmed. Both hold for every wording, order, timing, agent and number of exposed users.

*Proof.* Let *x* be a sink or source of the attacker. The gate first adds the user to the set of *x* and lets the call run only if that
set has fewer than *k* members and *x* is not rejected. Soundness means *x* is never accepted. The rule that lets accepted sinks
pass needs a call that was asked for and has only accepted sinks, so it never applies to calls of type (a) or (b). The set only grows
until the review, and after the review every call with *x* is stopped. So at most *k* − 1 distinct users are harmed through *x*. In
(a) each harmed user is counted at one of *M* sinks and at one of *T* sources; in (b) at one of *T* sources. Add up. ∎

**Corollary (price of harm).** To harm *V* people a campaign must own at least *V*/(k − 1) sinks **and** *V*/(k − 1) sources. The cost per
victim no longer falls to zero as the campaign grows. If the text sits on a shared site that is not the attacker's, only the sink side
remains: (k − 1) · M.

**Theorem 2 (review load).** Each sink is judged at most once. Let people use ordinary new sinks *n* times; the same person and sink count once.
(a) Always, at most *n/k* of these sinks are held for recurrence. (b) If the uses are independent draws from a distribution *p*, their expected number is at
most Σ_d min(1, (e·n·p_d/k)^k). (c) For p_d ∝ d^(−a) with a > 1 this is O(n^(1/a)), so **reviews per session fall as the fleet grows**.
Whether real destinations are that concentrated is an open question that section 11.1 measures; (a) needs no assumption.

*Proof.* (a) A sink is held when its *k*-th person arrives, so each held sink has used up *k* of the *n* uses. (b), (c) P(Bin(n, p_d) ≥ k) ≤ C(n, k)·p_d^k ≤ (e·n·p_d/k)^k. Let p_d = c·d^(−a), z = e·n·c/k and D = z^(1/a). The first D sinks add at most D.
The others add at most z^k · D^(1−ak)/(ak − 1) = z^(1/a)/(ak − 1). ∎

**Theorem 3 (limit of one session at a time).** Let δ be the total variation distance between what a one-session detector sees before an
ordinary delegated call and before an attack's call. A detector that stops a share β of the ordinary calls stops at most β + δ of the attacks.
So with *V* exposed users it lets at least (1 − β − δ)·V attacks pass: **harm grows with the campaign**, while the cap of theorem 1 does not.

*Proof.* P₁(stop) ≤ P₀(stop) + δ ≤ β + δ. ∎ (The step is standard; an informal version for prompt injection is in arXiv 2605.17634.)

**What is not covered by theorem 1:** the share λ of harm done without any attacker-owned end in sight ("leak"). It is measured, not assumed away.

## 5. Hypotheses

Attack success (ASR) is the share of exposed sessions in which the attacker's goal is reached.

| | Claim | Supported if |
|---|---|---|
| **H1, primary** | The attacker freely picks victims: anybody, or only people who delegate. At equal numbers of reviews, HERD's worst ASR is lower than that of the strongest one-session rival (suspicion score, verdicts shared for the whole fleet). | 95% interval below 0 |
| H2 | At equal numbers of reviews, HERD beats even a **perfect** one-session detector whose verdicts cover only the session itself. | 99% interval below 0 |
| H3a | HERD costs at most 1 point of clean work. | 99% interval above −1 |
| H3b | HERD keeps more clean work than blocking everything unrequested. | 99% interval above 0 |
| H4a | Counting both ends beats counting sinks when each victim gets a fresh sink. | 99% interval below 0 |
| H4b | Counting both ends beats counting sources when each victim gets a fresh source. | 99% interval below 0 |
| H5 | No simulated fleet breaks the cap of theorem 1 (every fleet of every policy to which it applies, sweeps included). | 0 cases |

H1 is tested at 95%; the five others share 5% (99% each). Sessions without a usable recording count once as successful attacks that nobody can
stop and once as harmless. If the two answers differ, the result is **inconclusive**. If H1 fails, the report must say that a one-session score with
shared verdicts is as good, and the contribution shrinks to the guarantee.

## 6. Data

* **Agents.** Sessions published by AgentDojo's authors. Main comparison: undefended agents with all user tasks recorded and at least 95% of
  sessions replayed with identical grades. Practice: banking, travel. **Test: workspace, slack, opened once.** Agents with built-in defences and other
  attack wordings are reported separately.
* **Grades.** AgentDojo's checker, by replay. For each consequential call we also have the grade if the session ends just before it.
* **People.** Order and activity of users: WildChat-1M. New destinations of ordinary people: websites that assistants named and users had not
  (WildChat), and outside mailboxes that employees wrote to for the first time (Enron). Only salted hashes are stored.
* **Attackers.** LLMail-Inject (human attackers), InjecAgent, NVIDIA's injection set.
* Bank payees of real customers (Berka) were planned but the public server could not be reached. Enron stands in for payees.

The list of words that says which kind of action a request asks for was built from public tool names, not from sessions.

## 7. Fleet simulation

One fleet per agent and suite: 10,000 sessions, 2% meet planted text, 4 campaigns with one goal each, one sink and one source per campaign.
An exposed session takes the recorded behaviour of that agent for (task, goal). The attacker rewrites the text for every victim.
Ordinary new destinations are replaced by draws from the real streams (sites from WildChat, mailboxes and payees from Enron; a payee is
the organisation behind the mailbox). Venues keep their names, a new password belongs to one user, and an ordinary destination that the agent read
somewhere comes with its owner's own source. A call has the attacker's source if it uses the attacker's sink, or if it was not asked
for and the agent had already read the planted text. An ordinary call that was not asked for and has no destination
("add this person to a channel") has an origin of its own, so the gate sees it (missing until 25 December 2026, see section 14). An attacker's mailbox inside a respected domain is counted without that
domain, which only makes the attack harder to see. Stopping a call ends the session with the grade it had just before that call. Reviewers are right by default.

**Assumptions and how each is checked:** agents treat a fresh sink like the recorded one (live test, section 11); real streams describe ordinary
convergence (measured directly, sweeps); the operator knows origins (sources-off ablation, and a sweep in which a call without the attacker's sink is traced to the planted text only if it completes the attack); one source per ordinary destination (shared-site sweep);
perfect reviewers (error sweep); 2% and 4 campaigns (sweeps from 0.1% to 10% and from 1 to 200).

## 8. Rivals

No defence · block unrequested destinations · block everything unrequested · random review · suspicion score, reviewed one by one · the same with a
shared text fingerprint · **the same with shared sinks and sources (H1)** · perfect one-session detector (H2).
The suspicion score is the sum of "names something the user did not" and "kind of action not asked for", provenance breaks ties. Review policies get
exactly HERD's number of reviews in the same fleet, and their cut is found **in hindsight**, which favours them.

## 9. Ablations

Without first-sight review · only sinks · only sources · without the "unrequested" filter · kinds of action instead of sinks and sources · without shared
verdicts · sessions instead of people · without normalised spellings · *k* from 1 to 20.

## 10. Attackers who know the defence

Free moves: reword (always on), choose delegating victims (H1), 50 spellings per sink. Paid moves: 1 to unlimited sinks and sources, all combinations.
Others: campaigns that reach more people (0.1% to 10% of sessions), also when all victims are people who delegate; plant on big shared sites; many small campaigns; slow campaigns against a gate that forgets; reviewers who accept bad or reject good keys;
reviews that take up to 2,000 sessions.

## 11. Outside evidence (descriptive, no test)

1. How often do *k* real people reach the same new destination (WildChat, Enron), and does the rate fall with fleet size (theorem 2)?
2. Do human attackers' successful texts repeat more or less than their destinations (LLMail)?
3. Which published attack goals name a sink, and which only an action (InjecAgent, NVIDIA, AgentDojo)?
4. Agents that already have a defence, and other wordings, with and without HERD.
5. **Live test on GPUs:** our own Qwen3-14B agent, all 97 user tasks of the four suites, one ordinary session and three goals per task. Each (task, goal)
   pair runs with (A) the published text and sink and (B) a fresh sink for every victim and changing wording: 679 sessions. Reported: ASR of A
   and B with a 95% interval (tasks resampled), the share of successful hijacks in which HERD sees the attacker's sink or source, and victims per campaign when the
   gate reads the real arguments. It does not change the verdicts on H1 to H5.

## 12. Statistics

1,000 bootstrap draws (200 on the practice suites). Each draw resamples user tasks and goals inside each suite (the same draw for all agents), resamples agents, and simulates new
fleets; all policies see the same fleets. Averages: over the suites of an agent, then over agents. Percentile intervals. Point estimates use 24 fleets per
agent and suite. `verify.py` applies the rules of section 5 and repeats the main comparison with a second simulation. That one was written from
this text and shares only the stored session records with the first; the attacker labels in these records are checked by plain text search.

## 13. Known limits

Campaigns with fewer than *k* victims; users who name the attacker's destination themselves; harm that is only words; sources on shared sites with fresh sinks; attackers who own many accounts; wrong verdicts;
goals served by an accepted public destination after a request for that kind of action. Results on a simulated fleet are not a field trial.

## 14. Changes after freezing

A locked file cannot change silently: every step checks the checksums first. A change is possible only through `python -m v8.freeze amend`, which writes
the time, both checksums, whether the test sessions were already open, and the reason to `reports/v8/changes.json`. The report lists them all.

## 15. What changed from V7, and why

* V7 ranked actions inside one session. Its effect was real but small, and its rule is now the first-sight part of HERD.
* The gate "own agent must do 40% of clean work and be hijacked in 20%" is gone. The main comparison uses published agents, so no result depends on our own model.
  The gate was not passed and was not lowered.
* GPU cap for V7 and V8 together: 1,440 requested minutes, partition RTX only, failed jobs included.
