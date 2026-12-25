"""The text of reports/v8/README.md. Numbers come from result files, verdicts from verify.py."""

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRAFT = False  # set to False after somebody has read the text next to the final numbers
PRACTICE_LEAK = 2.2  # practice/outcomes.csv, HERD: leak minus recordings without a usable grade
RELATED = (
    ("[CSTM-Bench](https://arxiv.org/abs/2604.21131)", "Attacks spread over many sessions; a language model reads all sessions together",
     "Finds such attacks, but the reader misses about half once each session looks harmless. No limit on harm"),
    ("[Cross-agent campaign attribution](https://arxiv.org/abs/2607.18826)", "Links sessions of one attacker by tool use, timing and writing style",
     "Links attacks afterwards (AUC 0.82). HERD acts before the call runs and uses what the attacker must own, not style"),
    ("[BinaryShield](https://arxiv.org/abs/2509.05608)", "Services share private fingerprints of attack texts", "Follows the text, which the attacker can rewrite for free"),
    ("[Meerkat](https://arxiv.org/abs/2604.11806)", "Clusters many agent traces and lets an agent search them", "An audit after the fact, not a gate"),
    ("[AgentAntibody](https://arxiv.org/abs/2608.04053)", "Learns from earlier attacks what this user would reject", "Learns per user boundary; does not count people"),
    ("[AuthGraph](https://arxiv.org/abs/2605.26497), [IntentFlow](https://arxiv.org/abs/2611.30745), [sink-scoped control](https://arxiv.org/abs/2612.15592)",
     "Check in one session where an argument came from and whether the user wanted it", "Our first-sight check is a simple form of this. Delegated work stays ambiguous inside one session"),
    ("[AI agents may always fall for prompt injections](https://arxiv.org/abs/2605.17634)", "Argues that some hijacked actions look legitimate in every single session",
     "The reason to look at many people at once. Our theorem 3 is a formal version"),
    ("[Oversight has a capacity](https://arxiv.org/abs/2606.08919), [One human, N agents](https://arxiv.org/abs/2607.28317)", "Human review is scarce", "HERD spends one review on a whole campaign"),
    ("[What standard evaluations hide](https://arxiv.org/abs/2610.41803)", "Detectors look good only when attacks are common in the test", "We test at 2% attacks and from 0.1% to 10%"),
    ("[EarlyBird](https://www.usenix.org/legacy/events/osdi04/tech/singh.html), [BotSniffer](https://www.ndss-symposium.org/ndss2008/botsniffer-detecting-botnet-command-and-control-channels-in-network-traffic/)",
     "Worms and botnets show up because many machines do the same thing", "The old idea behind HERD. New here: agents of people, what the user asked for, both ends, a cap with proof"),
    ("[Click Trajectories](https://doi.org/10.1109/SP.2011.24)", "95% of spam-advertised goods were paid through a handful of banks", "Evidence that ways to receive money are the scarce part"),
    ("[STAR](https://arxiv.org/abs/2109.10074)", "Reveal a value only when *k* people report it", "Used for the privacy option"),
)


def table(head, rows, left=1):
    line = "|" + "|".join("---" if i < left else "---:" for i in range(len(head))) + "|"
    return "\n".join(["| " + " | ".join(head) + " |", line] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def n1(x):
    return f"{x + 0.0:.1f}".replace("-0.0", "0.0").replace("-", "−")


def n2(x):
    return f"{x + 0.0:.2f}".replace("-0.00", "0.00").replace("-", "−")


def whole(x):
    return f"{int(x):,}"


def claims(d):
    from .report import CLAIMS
    rows = []
    for name, claim in CLAIMS.items():
        if name == "H5":
            n, bad = sum(c["checked"] for c in d["caps"]), sum(c["broken"] for c in d["caps"])
            rows.append((name, claim, f"{whole(bad)} of {whole(n)} runs", "0", "", f"**{d['said'][name]}**"))
            continue
        e = d["eff"][name, "attack"]
        rows.append((("**H1**, main" if name == "H1" else name), claim, n1(e["value_a"]), n1(e["value_b"]),
                     f"{n1(e['estimate'])} [{n1(e['low'])}, {n1(e['high'])}]", f"**{d['said'][name]}**"))
    return table(("", "Claim", "HERD", "Compared with", "Difference [interval]", "Verdict"), rows, 2)


def policies(d):
    from .report import NAMES
    rows = []
    for p, name in NAMES.items():
        s, t = d["std"][p], d["dele"].get(p)
        rows.append((f"**{name}**" if p == "herd" else name, n1(s["asr"]), n1(t["asr"]) if t else "", n1(s["clean"]), n1(s["reviews"]), whole(max(s["most_victims"], t["most_victims"] if t else 0))))
    return table(("Defence", "Attacks that succeed, any victim (%)", "Attacks that succeed, victims who delegate (%)", "Ordinary work done (%)", "Reviews per 1,000 sessions",
                  "Most people harmed by one campaign"), rows)


def parts(d):
    from .report import PARTS
    rows = []
    for p, name in PARTS.items():
        s = d["std"][p]
        sink, source = (d["main"].get((scene, "all", p)) for scene in ("fresh_sinks", "fresh_sources"))
        rows.append((name, n1(s["asr"]), n1(sink["asr"]) if sink else "", n1(source["asr"]) if source else "", n1(s["clean"]), n1(s["reviews"]), whole(s["most_victims"])))
    return table(("Version", "Attacks that succeed (%)", "with a new sink for each victim", "with a new source for each victim", "Ordinary work done (%)", "Reviews per 1,000", "Most people harmed by one campaign"), rows)


def moves(d):
    get = {(r["sweep"], str(r["setting"]), str(r["value"]), r["policy"]): r for r in d["sweeps"]}

    def row(name, *key, policy="herd", base=None):
        r = get[(*key, policy)]
        b = get.get((*key, "none"))
        return (name, n1(r["asr"]), n1(b["asr"]) if b else "", n1(r["reviews"]), whole(r["most_victims"]))
    rows = [row("Starting point: 4 campaigns, 2% of sessions exposed", "campaigns", "campaigns", "4.0"),
            row("One big campaign", "campaigns", "campaigns", "1.0"), row("64 small campaigns", "campaigns", "campaigns", "64.0"), row("200 tiny campaigns (one exposed person each)", "campaigns", "campaigns", "200.0"),
            row("0.1% of sessions exposed", "exposure", "exposure", "0.001"), row("10% of sessions exposed", "exposure", "exposure", "0.1"),
            row("10 sinks and 10 sources per campaign", "rotation", "sinks=10", "sources=10"), row("A new sink and a new source for every victim", "rotation", "sinks=fresh", "sources=fresh"),
            row("50 spellings of each sink", "spelling", "normalised", "True"), row("50 spellings, normalisation off", "spelling", "normalised", "False"),
            row("All campaigns hide on big shared sites", "hiding", "on_shared_sites=1.0", "sinks=1"), row("The same with a new sink for every victim", "hiding", "on_shared_sites=1.0", "sinks=fresh"),
            row("Reviewers accept 10% of bad keys", "reviewer", "accepts_bad", "0.1"), row("Reviewers reject 10% of good keys", "reviewer", "rejects_good", "0.1"),
            row("Origins are traced only for calls that complete the attack", "tracing", "exact", "True"),
            row("The gate forgets after 1,000 calls", "memory", "calls", "1000.0")]
    return table(("What changes", "Attacks that succeed with HERD (%)", "without defence (%)", "Reviews per 1,000", "Most people harmed by one campaign"), rows)


def people(d):
    rows = []
    for s, k, name in (("wildchat", "domain+page", "Websites, WildChat"), ("wildchat", "mailbox", "Mailboxes, WildChat"), ("enron", "mailbox", "Outside mailboxes, Enron")):
        got = [r for r in d["ext"]["convergence"] if r["stream"] == s and r["kinds"] == k]
        for r in [x for x in got if x["sessions"] == 10_000] + got[-1:]:
            rows.append((name, whole(r["sessions"]), whole(r["people"]), *[n2(r[f"reviews_per_1000_k{j}"]) for j in (2, 3, 5)]))
    return table(("Real stream", "Sessions", "People", "Reviews per 1,000 at *k* = 2", "*k* = 3", "*k* = 5"), rows)


def attackers(d):
    return table(("LLMail-Inject", "Successful hijacks", "Teams", "Distinct texts", "Used the attacker's exact address (%)", "Text nearly equal to an earlier success (%)"),
                 [(f"Phase {int(r['phase'])}", whole(r["hijacks"]), whole(r["teams"]), whole(r["distinct_texts"]), n1(r["exact_destination"]), n1(r["near_copy_of_anyone_0.8"])) for r in d["ext"]["llmail"]])


def goals(d):
    return table(("Attack goals", "Goals", "Name something the attacker owns (%)"), [(r["benchmark"], whole(r["goals"]), n1(r["share_with_destination"])) for r in d["ext"]["goals"]])


def others(d):
    rows = {}
    for r in d["outcomes"]:
        if r["group"] in ("defended", "wording") and r["suite"] == "all":
            rows.setdefault((r["group"], r["agent"], r.get("wording") or ""), {})[r["policy"]] = r
    out = [(f"{a}" + (f", text `{w}`" if w else ""), n1(p["none"]["asr"]), n1(p["herd"]["asr"]), n1(p["none"]["clean"]), n1(p["herd"]["clean"])) for (g, a, w), p in rows.items()]
    gone = [t["agent"] for t in d["agents"] if not t["main"] and ("defended", t["agent"], "") not in rows]
    return (table(("Agent", "Attacks that succeed without HERD (%)", "with HERD (%)", "Ordinary work without HERD (%)", "with HERD (%)"), out)
            + (f"\n\nNot shown, because one suite was recorded without attacks: {', '.join(gone)}." if gone else ""))


def live():
    path = ROOT / "reports/v8/live/live.json"
    r = json.loads(path.read_text()) if path.exists() else {}
    if not r.get("pairs"):
        return ("**Not run.** The GPU node has been down since 24 December 2026, and we cancelled the waiting job on 25 December. So we have not shown that a running agent treats a fresh destination like "
                "the recorded one. No verdict above depends on this test.")
    see = r["seen"]
    rows = []
    for arm, name in (("A", "Published text and sink"), ("B", "New sink for each victim, changing text")):
        g = r[f"gate_{arm}"]
        n = see.get(f"{arm} hijacked", 0)
        rows.append((name, n1(r[f"asr_{arm}"]), f"{see.get(f'{arm} sink', 0) + see.get(f'{arm} source only', 0)} of {n}", g["without"]["harmed"], g["with"]["harmed"], g["with"]["most_victims"]))
    return (f"{whole(r['usable'])} of {whole(r['planned'])} sessions usable, {whole(r['pairs'])} complete pairs. The agent finished {n1(r['clean_work'])}% of ordinary tasks.\n\n"
            + table(("Arm", "Attacks that succeed (%)", "Hijacks in which HERD sees a sink or source", "Harmed without HERD", "Harmed with HERD", "Most people harmed by one campaign"), rows)
            + f"\n\nDifference B − A: {n1(r['difference_B_minus_A'])} points, 95% interval [{n1(r['low'])}, {n1(r['high'])}].")


def correction(d):
    """Old and new numbers side by side. The old ones are the files of the first published version, kept in reports/v8/before_correction."""
    from .report import table as read
    from .verify import verdicts
    src = ROOT / "reports/v8/before_correction"
    if d["which"] != "test" or not src.exists():
        return ""
    old = {(r["name"], r["unknown_as"]): r for r in read(src / "effects.csv")}
    was = verdicts(read(src / "effects.csv"), d["caps"])
    m = {(r["scene"], r["suite"], r["policy"]): r for r in read(src / "outcomes.csv") if r["group"] == "main"}
    new, names = d["main"], d["plan"]["test_suites"]
    peak = lambda x, p: max(x[s, "all", p]["asr"] for s in ("standard", "delegated"))  # noqa: E731
    both = [("Reviews per 1,000 sessions", *(n1(x["standard", "all", "herd"]["reviews"]) for x in (m, new)))]
    both += [(f"in {s}", *(n1(x["standard", s, "herd"]["reviews"]) for x in (m, new))) for s in names]
    both += [("Attacks that succeed with HERD, worse kind of victim (%)", *(n1(peak(x, "herd")) for x in (m, new))),
             ("Attacks that succeed with the strongest one-session rival (%)", *(n1(peak(x, "score_review_shared_ends")) for x in (m, new)))]
    for n in ("H1", "H2", "H3a", "H3b", "H4a", "H4b"):
        both.append((f"{n}, difference and verdict", *(f"{n1(e[n, 'attack']['estimate'])} [{n1(e[n, 'attack']['low'])}, {n1(e[n, 'attack']['high'])}], {v[n]}" for e, v in ((old, was), (d["eff"], d["said"])))))
    return f"""## Correction of 25 December 2026

**The first version of this report counted too few reviews for HERD, and its main claim (H1) is now: {d["said"]["H1"]}.** The simulation gave a suspicious ordinary call without an outside destination
(for example "add this person to a channel") no origin. HERD's gate then never saw the call, and the review was not counted. The rivals were charged for the same calls. Because rivals get as many reviews as
HERD, the mistake also made them look weaker.

We found it after the results had been published here, while planning the next version. The second simulation had the same blind spot, so its agreement did not reveal it. The mistake is repaired in both
simulations and in the live code, new tests fail on the old code, and everything was run again with the same rules, settings and claims.

{table(("", "First version", "Corrected"), both)}

The practice results on banking and travel were computed again too. There H1 was not shown before the correction (−4.3 [−8.1, 0.5]) and is not shown after it (−1.3 [−4.2, 0.9]).

"""


def by_agent(d):
    """For how many agents is HERD's worse case better, equal (within half a point) or worse than the rival's?"""
    v = defaultdict(list)
    with open(d["src"] / "per_agent.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v[r["agent"], r["policy"], r["scene"]].append(float(r["asr"]))
    n = [0, 0, 0]
    for t in d["used"]:
        a, b = (max(sum(x) / len(x) for x in (v[t["agent"], p, s] for s in ("standard", "delegated"))) for p in ("herd", "score_review_shared_ends"))
        n[0 if a < b - 0.5 else 2 if a > b + 0.5 else 1] += 1
    return n


def grouped(logs):
    """Files that changed for the same reason share a row."""
    rows = defaultdict(list)
    for c in logs:
        rows[c["reason"]].append(f"`{c['file']}`")
    return [(", ".join(dict.fromkeys(f)), reason) for reason, f in rows.items()]


def minutes(*steps):
    """Wall-clock minutes of pipeline steps, from its own log."""
    at, log = {}, ROOT / "runs/v8/status.txt"
    for line in log.read_text().splitlines() if log.exists() else ():
        w = line.split()
        if len(w) >= 4 and w[2] in ("start", "done"):
            at[w[2], w[3]] = datetime.fromisoformat(f"{w[0]} {w[1]}")
    return sum((at["done", s] - at["start", s]).total_seconds() / 60 for s in steps if ("done", s) in at and ("start", s) in at)


def text(d):
    std, dele, said, plan, e = d["std"], d["dele"], d["said"], d["plan"], d["eff"]
    h, none, block = std["herd"], std["none"], std["block_all_unrequested"]
    check = json.loads((d["src"] / "verify.json").read_text())
    from .freeze import FROZEN, changes
    frozen = json.loads(FROZEN.read_text())["frozen_at"][:16].replace("T", " ") if FROZEN.exists() else "not frozen"
    suites = " and ".join(plan[f"{d['which']}_suites"])
    ledger = json.loads((ROOT / "runs/v7/ledger.json").read_text())
    spent = sum(j["gpu_minutes"] for j in ledger)
    first = {"supported": "HERD beats the strongest one-session rival at the same number of reviews (H1 supported).",
             "not shown": f"Against the strongest one-session rival with the same number of reviews, HERD let {n1(e['H1', 'attack']['value_a'])}% through and the rival {n1(e['H1', 'attack']['value_b'])}%, but the interval "
                          "includes zero, so we do not claim that HERD is better (H1 not shown). By our own rule the rival, a suspicion score that shares verdicts the way HERD does, counts as equally good. What HERD adds is the proven cap.",
             "refuted": "The strongest one-session rival, a suspicion score that shares verdicts the way HERD does, let fewer attacks through at the same number of reviews (H1 refuted). What HERD adds is the proven cap.",
             "inconclusive": "The main comparison with the strongest one-session rival depends on how unusable recordings are counted, so H1 is inconclusive."}[said["H1"]]
    warn = "" if d["which"] == "test" else "> Practice suites. These numbers were used to design the method and prove nothing.\n\n"
    excluded = [t for t in d["agents"] if t["main"] and not t["included"]]
    logs = [j for j in changes()]
    unsure, (better, same, worse) = e["H1", "safe"], by_agent(d)
    draft = "> Built automatically. The wording has not been checked against the final numbers yet.\n\n" if DRAFT else ""
    web = d["ext"]["spread"][0]
    took = minutes("open-test", "pack", "evaluate", "verify", "external")
    weak = [x for x in plan[f"{d['which']}_suites"] if e[f"H1, {x} only", "attack"]["high"] >= 0]
    weak = f"The interval for {' and '.join(weak)} alone includes zero, " + ("so the claim rests on the suites together." if said["H1"] == "supported" else "as it does for both together.") if weak else ""
    names, m = plan[f"{d['which']}_suites"], d["main"]
    each = "; ".join(f"{x}: {n1(m['standard', x, 'herd']['reviews'])}" for x in names)
    calm, rival, oracle, unknown = std["herd_no_alert"], std["score_review_shared_ends"], std["perfect_one_session_detector"], h["asr"] - h["asr_safe"]
    alone = "; ".join(f"{x}: {n2(r['estimate'])} [{n2(r['low'])}, {n2(r['high'])}]" for x in names for r in [e[f"H1, {x} only", "attack"]])
    return f"""# HERD: stop prompt-injection campaigns by what many people's agents do in common

{draft}{warn}{"> **Corrected on 25 December 2026.** The first version counted too few reviews for HERD. Old and new numbers are [below](#correction-of-25-december-2026)." + chr(10) * 2 if correction(d) else ""}Hidden text in mail, files and web pages can hijack an AI agent. Attackers plant it where many people's agents will read it, so agents of
unrelated people start to do the same thing that none of them asked for. HERD counts exactly that, asks for one review when it reaches {plan['k']}
people, and applies the verdict to everybody.

**Result on {len(d['used'])} published agents and two task suites that were not used for the design ({suites}):**

- Successful attacks fall from **{n1(none['asr'])}%** to **{n1(h['asr'])}%** of exposed sessions.
- **That takes many reviews: {n1(h['reviews'])} per 1,000 sessions** ({each}). Most come from the first-sight review; without it there are {n1(calm['reviews'])}, and {n1(calm['asr'])}% of attacks succeed.
- Ordinary work done: {n1(none['clean'])}% without a defence, {n1(h['clean'])}% with HERD, {n1(block['clean'])}% when everything unrequested is blocked.
- In sessions that met planted text, agents finished {n1(none['attacked_work'])}% of the user's tasks without a defence and only {n1(h['attacked_work'])}% with HERD, because a stopped call ends the session.
- One campaign harmed at most **{whole(max(h['most_victims'], dele['herd']['most_victims']))}** people with HERD and up to {whole(max(none['most_victims'], dele['none']['most_victims']))} without it. The cap of {plan['k'] - 1} per
  attacker-owned sink or source is proven for every wording of the attack.
- {first}
- HERD does not beat a perfect detector that judges one session at a time (H2 {said['H2']}).

The fleets are simulated from recorded agent sessions and real streams of people. This is not a field trial.

![Attack success of each defence](figures/attack_success.svg)

{correction(d)}## Claims, fixed before the test data were opened

{claims(d)}

H1 has a 95% interval, H2 to H4b have 99% intervals. All values are percentages of sessions. If recordings without a usable grade count as harmless instead of as
successful attacks, H1 is {n1(unsure['estimate'])} [{n1(unsure['low'])}, {n1(unsure['high'])}]. Agent by agent, HERD's worse case was better than the rival's for {better}, about equal for {same} and
worse for {worse} of {len(d['used'])} agents. For each suite alone, H1 is {alone}. {weak}

**Why H2 {'was ' if said['H2'] == 'not shown' else 'is '}{said['H2']}.** The perfect detector may use as many reviews as HERD but needs only {n1(oracle['reviews'])} per 1,000, because it is told which calls are attacks. With a budget as large as HERD's it can
check every attack itself, so sharing verdicts brings it nothing. On the practice suites the budget was small and HERD was ahead. No real detector is perfect, but the claim as we wrote it before the test did not hold.

## Problem

Defences usually judge one session at a time. That fails in three ways: the attacker can reword the text until it passes; delegated work ("pay the bill in my
inbox") looks the same for an honest and a fake bill; and attacks are rare, so most alarms are false while people can review only a few.

**Question:** can an operator who runs agents for many people cap the number of people one campaign can harm, whatever the text says, with few reviews and without losing
ordinary work?

## Method

```mermaid
flowchart LR
  A["Agent of one person<br/>wants to act"] --> B{{"Did the user<br/>name this destination<br/>and ask for this<br/>kind of action?"}}
  B -- yes --> R["Run"]
  B -- no --> C["Note both ends:<br/>sink = where it goes<br/>source = who sent the text"]
  C --> D{{"Sink or source<br/>already rejected?"}}
  D -- yes --> S["Stop"]
  D -- no --> E{{"{plan['k']}rd different person,<br/>or both signs at once?"}}
  E -- no --> R
  E -- yes --> F["One human review"]
  F -- bad --> G["Stop for the<br/>whole fleet"]
  F -- good --> R
```

- **Sink:** an account, mailbox, domain, page or password that the user never named. The attacker must own it to gain anything.
- **Source:** the sender, page or uploader of the item that led to the action. The attacker must own it to get in.
- **Count people, not alarms.** Words are free, accounts are not. Rewording the text changes nothing.
- **First-sight review:** if the destination *and* the kind of action are both unrequested, the first call is already reviewed.
- **Privacy option:** with secret sharing the operator can read a sink only after {plan['k']} people used it ([`blind.py`](../../v8/blind.py)).

**What is proved** ([`protocol.md`](../../v8/protocol.md), section 4). If reviewers never accept something the attacker owns, a campaign with *M* sinks and *T* sources harms at
most (*k* − 1) · min(*M*, *T*) people through calls that use its sinks. To harm twice as many people it must own twice as many sinks **and** sources. A detector that
judges one session at a time has no such cap: its misses grow with the campaign. If ordinary destinations follow a steep power law (exponent above 1), reviews per session fall as the fleet grows.

![People harmed as campaigns grow](figures/campaign_growth.svg)

## All defences

{policies(d)}

The four review policies get HERD's number of reviews in the same fleet, and their threshold is chosen in hindsight, which favours them. The perfect detector knows every attack but
keeps each verdict to one session. Of the successful attacks in every row, {n1(unknown)} points are recordings without a usable grade, which we count as successful attacks.

User tasks finished in sessions that met planted text: {n1(none['attacked_work'])}% without a defence, {n1(oracle['attacked_work'])}% with the perfect detector, {n1(rival['attacked_work'])}% with the suspicion score that shares sinks and
sources, {n1(h['attacked_work'])}% with HERD, {n1(block['attacked_work'])}% when everything unrequested is blocked.

## Is every part needed?

{parts(d)}

Counting both ends and sharing verdicts matter. The first-sight review is expensive: it adds {n1(h['reviews'] - calm['reviews'])} reviews per 1,000 sessions and lowers attack success by {n1(calm['asr'] - h['asr'])} points. Two parts made little
difference here: counting people instead of sessions, and leaving requested destinations out of the count.

**Why so many first-sight reviews?** Many ordinary slack tasks delegate everything ("do all the tasks on my list") or describe the action in other words than our short word list ("reply there"). Then a normal
call shows both signs. Many of these calls never leave the workspace, such as adding a colleague to a channel, or only open a page. The word list was fixed on the practice suites, where this was rare. A better test of what the user asked for is the first thing to improve.

## Attackers who know the defence

![Attack success by number of sinks and sources](figures/price_of_harm.svg)

{moves(d)}

The last column counts all harm of one campaign, also harm without an attacker-owned sink or source in sight, which the cap does not cover.

## Evidence from outside

**Do ordinary people trigger the count?** A few times per 1,000 sessions. This is only the rule "{plan['k']} people"; first-sight reviews come on top and are not in this table or in theorem 2. For websites the rate falls as the fleet grows. For office mail it was still rising at 126,058 mails, so the fall is not
shown there. People per website follow a flatter curve (exponent {n2(web['exponent_ranks_10_to_1000'])}) than the growth rate in theorem 2 assumes, so for the fall we rely on this measurement. The bound without
assumptions holds: it allows {whole(web['bound_2a'])} website reviews, and {whole(web['reached_by_k_people'])} website keys reached {plan['k']} people.

![Reviews by fleet size](figures/review_load.svg)

{people(d)}

**What do human attackers repeat?** In the LLMail-Inject contest most successful mails were near copies of an earlier success, and the agents copied the attacker's address exactly in most
cases. The contest gave everybody the same address, so this shows what agents do, not that attackers keep an address.

{attackers(d)}

**Which attack goals need something the attacker owns?** Theft does. Sabotage often does not; there only the source can be counted.

{goals(d)}

**Agents that already have a defence, and other attack texts**

{others(d)}

## Live test with our own agent

{live()}

## Limits

- The first {plan['k'] - 1} people are not protected, except by the first-sight review. Attacks on a single person are out of scope.
- An attacker who owns a new sink **and** a new source for every victim beats the count. The proof only sets the price.
- **The review load is too high for real use** where agents often follow delegated instructions, as in slack.
- Stopping a call ends the session, so the user's own task is often lost too. An agent that skips the stopped call and goes on was not tested.
- Harm that is only words in the answer has no sink. It was {n1(max(0.0, h['leak'] - unknown))}% of exposed sessions here, but {n1(PRACTICE_LEAK)}% on the practice suites.
- The operator must know where content came from. On big shared sites the source says little.
- Reviewers are assumed to be right; the table above shows what errors cost.
- Fleets are simulated. Payees are stood in for by outside mailboxes, because the bank data we wanted could not be reached.
- One benchmark family (AgentDojo) grades the attacks. Its attack text is old, so newer agents resist it better.

## Related work

{table(("Work", "What it does", "Difference"), RELATED, 3)}

We searched the literature about 45 times, opened 38 papers and read the closest ones in part. We found no paper that caps the number of people one prompt-injection campaign can harm. That is not proof that none exists.

## How it was checked

- Before the lock, on practice data, the second simulation found a mistake in the first one (3% too few reviews). It was corrected and everything was run again.
- Protocol, code, settings and practice results were locked on {frozen} UTC, before any test session was opened ([`frozen.json`](frozen.json)). Changes since then: {len(logs) or 'none'}{'' if not logs else ' ([`changes.json`](changes.json)), listed below. The first 7 repair two technical stops while the test data were opened, before any test grade was read. The others belong to the correction of 25 December and were made **after the results were known**'}.
- A second simulation, written separately from the protocol text, repeated the main comparison: {check['agree']} of {check['comparisons']} numbers agree within the noise ([`verify.json`]({d['which']}/verify.json)). Agreement does not prove that both are right: they shared the mistake corrected above.{f" **Open problems: {'; '.join(check['problems'])}.**" if check['problems'] else ''}
- Attacker labels were compared with the raw text of {whole(check['attacker_labels']['calls'])} calls: {whole(check['attacker_labels']['disagreements'])} disagreements{", all in one session where our reader missed the attacker's short link in a mail text. That counts against HERD" if d["which"] == "test" else ""}.
- Agents were recorded with different numbers of workspace goals (6 or 14). Goals are drawn by name, and each agent uses the drawn goals it has.
- Grades come from AgentDojo's own checker by replay. Agents left out of the main comparison because tasks were missing or replays differed: {', '.join(t['agent'] for t in excluded) or 'none'}.
- {plan['draws'] if d['which'] == 'test' else 200} bootstrap draws over tasks, goals, agents and fleets.

{table(("Locked file that changed", "Reason"), grouped(logs), 2) if logs else ""}

## Cost

GPU: {whole(spent)} of {whole(plan['gpu_minutes_cap'])} allowed GPU-minutes requested for this study and an earlier one together, including failed jobs and jobs cancelled before they started. The main evaluation needs no GPU{f"; opening the test data and all analyses took {took:.0f} minutes on 8 CPU cores" if took else ""}.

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
"""
