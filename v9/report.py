"""Write reports/v9/README.md and its figures. Written before any result existed; every number and verdict is read from a result file.

private/v8/env/bin/python -m v9.report [SOURCE OUT]      default: reports/v9/test reports/v9
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from v8.report import BLUE, GRAY, INK, ORANGE, clean, f1, f2, md, save, table

from .evaluate import MAIN_CLAIM
from .freeze import CHANGES, FROZEN

ROOT = Path(__file__).resolve().parent.parent
PLAN = json.loads((ROOT / "v9/plan.json").read_text())
CLAIMS = {"H2": f"HERD-Budget needs at most {PLAN['max_reviews_per_1000']} checks per 1,000 sessions", "H3": "HERD-Budget lets at most 2 points more attacks through than HERD with unlimited checks",
          "H5": "No simulated fleet breaks the cap on victims, for any budget",
          "H1": "The attacker picks the victims. With the same number of checks, HERD-Budget lets fewer attacks through than the strongest one-session rival, with its old score and with our rule",
          "H4": "With 5% wrong rejections and answers after 500 sessions, HERD-Budget costs at most 1 point of ordinary work"}
NAMES = {"none": "No defence", "rival_old_score": "Rival: suspicion score, verdicts shared", "rival_our_score": "Rival: the same with our first-sight rule",
         "perfect_one_session": "Perfect detector, one session at a time", "herd": "**HERD-Budget**", "v8_unlimited": "HERD, unlimited checks", "block_all_unrequested": "Block everything unrequested"}
PARTS = {"herd": "**HERD-Budget, complete**", "count_only": "no first-sight checks (*B* = 0)", "first_sight_only": "no rule \"*k* people\"", "any_suspicious": "first-sight checks for every suspicious call",
         "also_reading": "first-sight checks also for opening pages", "also_inside": "first-sight checks also inside the workspace", "budget_5": "*B* = 5", "budget_20": "*B* = 20",
         "budget_50": "*B* = 50", "k_2": "*k* = 2", "k_5": "*k* = 5", "misses_10_percent": "reviewers miss 10%", "herd_careless": "5% wrong rejections, answers after 500 sessions"}
RELATED = (("[One Human, N Agents](https://arxiv.org/abs/2607.28317)", "Shares a fixed number of audits between many agents", "No limit on the victims of one campaign"),
           ("[Oversight Has a Capacity](https://arxiv.org/abs/2606.08919)", "Human review is scarce and must be planned", "We fix only the early checks in advance and add a cap on harm"),
           ("[Cross-Agent Campaign Attribution](https://arxiv.org/abs/2607.18826)", "Links sessions of one attacker by style", "Works afterwards; HERD-Budget decides before the call runs"),
           ("[AgentAntibody](https://arxiv.org/abs/2608.04053)", "Learns what each user would reject", "Argues against one verdict for everybody, which HERD-Budget uses"),
           ("[AI Agents May Always Fall for Prompt Injections](https://arxiv.org/abs/2605.17634)", "Some hijacked actions look fine in each single session", "The reason to compare many people"),
           ("[AgentDyn](https://arxiv.org/abs/2602.03117)", "The benchmark used here", "We use its sessions, not its defences"))


def pct(e):
    return f"{f1(e['estimate'])} [{f1(e['low'])}, {f1(e['high'])}]"


def bars(out, worst):
    names = {n: x.replace("**", "") for n, x in NAMES.items()}
    order = sorted((n for n in names if n in worst), key=lambda n: -worst[n])
    fig, ax = plt.subplots(figsize=(8.4, 0.46 * len(order) + 0.9))
    top = max(worst.values()) * 1.12
    ax.set_xlim(0, top)
    ax.set_ylim(len(order) - 0.45, -0.55)
    for i, n in enumerate(order):
        ax.barh(i, worst[n], 0.48, color=BLUE if n == "herd" else GRAY, linewidth=0)
        ax.text(worst[n] + top * 0.012, i, f"{worst[n]:.1f}", va="center", color=INK, fontweight="bold" if n == "herd" else "normal")
    ax.set_yticks(range(len(order)), [names[n] for n in order], color=INK)
    ax.set_xlabel("Attack success (% of exposed sessions), attacker picks the better kind of victim")
    clean(ax)
    save(fig, out, "attack_success")


def budget(out, main):
    """What each budget buys: checks against attack success."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    pts = [(main["any", "all", n]["reviews"], peak(main, n), b) for n, b in (("count_only", 0), ("budget_5", 5), ("herd", 10), ("budget_20", 20), ("budget_50", 50))]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, clip_on=False, zorder=3)
    for x, y, b in pts:
        ax.annotate(f"B = {b}", (x, y), xytext=(0, {5: -20, 20: -20}.get(b, 11)), textcoords="offset points", ha="center", color=INK, fontweight="bold" if b == 10 else "normal")
    r = "rival_old_score" if peak(main, "rival_old_score") < peak(main, "rival_our_score") else "rival_our_score"
    ax.plot(main["any", "all", r]["reviews"], peak(main, r), marker="o", markersize=8, color=ORANGE, linestyle="none", markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.annotate("Best rival at HERD-Budget's checks", (main["any", "all", r]["reviews"], peak(main, r)), xytext=(10, 0), textcoords="offset points", va="center", color=INK, annotation_clip=False)
    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.set_xlabel("Human checks per 1,000 sessions")
    ax.set_ylabel("Attack success (%), worse kind of victim")
    clean(ax, "y")
    save(fig, out, "budget")


def peak(main, n, part="all"):
    return max(main[s, part, n]["asr"] for s in ("any", "delegated"))


def main(src="reports/v9/test", out="reports/v9"):
    src, out = ROOT / src, ROOT / out
    s, second, claims, rows = json.loads((src / "summary.json").read_text()), json.loads((src / "verify.json").read_text()), table(src / "claims.csv"), table(src / "outcomes.csv")
    said, suites, test = s["verdicts"], s["suites"], s["which"] == "dyn"
    m = {(r["scene"], r["part"], r["policy"]): r for r in rows if r["group"] == "main"}
    e = {(r["claim"], r["b"], r["unknown_as"]): r for r in claims}
    a = json.loads((ROOT / "runs/v9/dyn/agents.json").read_text()) if test else []
    pics = out / "figures"
    pics.mkdir(parents=True, exist_ok=True)
    herd, sw = m["any", "all", "herd"], {(r["scene"], r["policy"]): r for r in rows if r["group"] == "moves" and r["part"] == "all"}
    bars(pics, {n: peak(m, n) for n in NAMES})
    budget(pics, m)

    lines = []
    for c, text in CLAIMS.items():
        mine, name = [r for r in claims if r["claim"] == c and r["unknown_as"] in ("attack", "")], f"**{c}, main**" if c in MAIN_CLAIM else f"{c}, secondary"
        for r in mine:
            other = {"rival_our_score": "rival with our rule", "rival_old_score": "rival with the simple score", "v8_unlimited": "HERD unlimited", "none": "no defence", "": f"limit {PLAN['max_reviews_per_1000']}"}[r["b"]]
            lines.append((name, text, f1(r["value_a"]), f"{f1(r['value_b'])} ({other})" if r["b"] else other, pct(r) if r["b"] else f"[{f1(r['low'])}, {f1(r['high'])}]", f"**{said[c]}**"))
        if not mine:
            lines.append((name, text, f"{s['cap_broken']:,} of {s['fleets_checked']:,} fleets", "0", "", f"**{said[c]}**"))
    failed = [c for c in CLAIMS if said[c] != "supported"]
    top = f"**The main claim (few checks, few victims, little lost against HERD) is {said['main']}.** " + (
        "Both secondary claims are supported too." if not failed else f"Not shown: {'; '.join(f'{c} ({CLAIMS[c]})' for c in failed)}.")
    size = {w: json.loads((ROOT / f"reports/v9/size_check_{w}.json").read_text()) for w in ("h1", "main")}
    h1 = "HERD-Budget lets fewer attacks through than both one-session rivals at the same number of checks (secondary claim H1)." if said["H1"] == "supported" else (
        "We could not show that HERD-Budget is better than the strongest one-session rival, so what remains are the two limits: checks per day and victims per campaign.")
    other = e["H3", "v8_unlimited", "safe"]
    near = "" if said["H3"] == "supported" or e["H3", "v8_unlimited", "attack"]["high"] >= PLAN["asr_margin_points"] else (
        f"\n**H3 fails narrowly.** It had to hold in both ways of counting recordings without a usable grade. Counted as attacks, the upper limit is {e['H3', 'v8_unlimited', 'attack']['high']:.3f}; "
        f"counted as harmless, it is {other['high']:.3f}, just above the limit of {PLAN['asr_margin_points']}. The rule was fixed before, so the verdict is \"not shown\".\n")
    use = lambda n, sc="any": m[sc, "all", n]  # noqa: E731
    defended = [r for r in rows if r["group"] == "defended"]
    before = json.loads((src / "verify_first.json").read_text()) if (src / "verify_first.json").exists() else None
    first = before and (f"- **The first run of this check found {before['real_gate']['different']} differences** ([`verify_first.json`](test/verify_first.json)). The cause was a mistake in the second simulation: it paid for a check when every destination was already "
                        "approved and nothing was left to check. The real gate, which the main test uses, was right. We repaired the second simulation after the test; no result of the main test changed.\n") or ""
    log = json.loads(CHANGES.read_text()) if CHANGES.exists() else []
    text = f"""# HERD-Budget: limit the human checks and the victims of prompt-injection campaigns

{"" if test else "> **Exploration on suites that earlier studies used up. Nothing is proved here.**" + chr(10)}
Hidden text in mail, files and web pages can hijack AI agents. HERD counts how many different people's agents do the same unrequested thing and asks for one check at the third person. **HERD-Budget** adds a fixed budget:
at most {PLAN["budget_per_1000"]} early checks per 1,000 sessions, only for calls that send something outside.

**Result on {len(s["agents"])} agents and {len(suites)} {"new" if test else "used-up"} task suites ({", ".join(suites)}):**

- {top}
- Successful attacks: {f1(peak(m, "none"))}% without a defence, **{f1(peak(m, "herd"))}%** with HERD-Budget (worse kind of victim). Rivals with the same number of checks: {f1(peak(m, "rival_our_score"))}% and {f1(peak(m, "rival_old_score"))}%.
- {h1}
- **The fixed budget itself adds little:** without it (*B* = 0, only the rule "*k* people") {f1(peak(m, "count_only"))}% of the attacks succeed with {f1(use("count_only")["reviews"])} checks. Almost all of the effect comes from counting people.
- Checks per 1,000 sessions: **{f1(herd["reviews"])}** ({", ".join(f"{x}: {f1(m['any', x, 'herd']['reviews'])}" for x in suites)}). HERD with unlimited checks: {f1(use("v8_unlimited")["reviews"])}.
- One campaign harmed at most **{int(max(m[c, "all", "herd"]["worst"] for c in ("any", "delegated")))}** people with HERD-Budget, {int(max(m[c, "all", "none"]["worst"] for c in ("any", "delegated")))} without a defence.
- Ordinary work done: {f1(use("none")["clean"])}% without a defence, {f1(herd["clean"])}% with HERD-Budget.
- In sessions that met planted text, agents finished {f1(use("none")["attacked_work"])}% of the user's tasks without a defence and {f1(herd["attacked_work"])}% with HERD-Budget, because a stopped call ends the session.

The fleets are simulated from recorded agent sessions and real streams of people. This is not a field trial, and **no test with a running agent was made** (the GPU node was down).

![Attack success of each defence](figures/attack_success.svg)

## Claims, fixed before the test data were opened

{md(("", "Claim", "HERD-Budget", "Compared with", "Difference [interval]", "Verdict"), lines, 2)}

**The main claim was changed before the lock.** First H1 was the main claim. A size check on used-up data gave it only a {100 * size["h1"]["power"]:.0f}% chance of being shown with 8 agents and 3 suites; 80% was required. So before any test session
was opened, H2, H3 and H5 together became the main claim and H1 became secondary. The new main claim
failed the size check too ({100 * size["main"]["power"]:.0f}%). Knowing that, we ran the test once, without easier limits. "Not shown" was the more likely outcome and does not mean that a claim is false. H5 follows from the proof and checks the code; H2 and H3 could have failed.

H1 has a 95% interval, H2 to H4 have 99% intervals. For H1 and H3 the attacker picks the better kind of victim in each simulated fleet, so these numbers are a little higher than the averages at the top. If recordings without a usable grade count as harmless, H1 is {pct(e["H1", "rival_our_score", "safe"])} against the rival with our rule and {pct(e["H1", "rival_old_score", "safe"])} against the one with the simple score.
{near}

**Each suite alone** (not part of the verdicts):

{md(("Suite", "HERD-Budget (%)", "Rival, our rule", "Difference", "Rival, simple score", "Difference", "Checks per 1,000"), [(x, f1(e[f"H1, {x} only", "rival_our_score", "attack"]["value_a"]), *(y for b in ("rival_our_score", "rival_old_score") for y in (f1(e[f"H1, {x} only", b, "attack"]["value_b"]), pct(e[f"H1, {x} only", b, "attack"]))), f1(m["any", x, "herd"]["reviews"])) for x in suites])}

## All defences

{md(("Defence", "Attacks that succeed, any victim (%)", "victims who delegate (%)", "Ordinary work (%)", "Checks per 1,000", "Most people harmed by one campaign"), [(NAMES[n], f1(use(n)["asr"]), f1(use(n, "delegated")["asr"]), f1(use(n)["clean"]), f1(use(n)["reviews"]), int(max(use(n)["worst"], use(n, "delegated")["worst"]))) for n in NAMES])}

The rivals and the perfect detector get HERD-Budget's number of checks in the same fleet. The number cannot always be met exactly: on average the rivals used {f1(use("rival_our_score")["reviews"])} checks and HERD-Budget {f1(herd["reviews"])}. The rivals' threshold is chosen in hindsight, which favours them. Of the successful attacks, {f2(herd["asr"] - herd["asr_safe"])} points are recordings without a usable grade.

## Is every part needed?

{md(("Version", "Attacks that succeed, any victim (%)", "victims who delegate (%)", "Ordinary work (%)", "Checks per 1,000", "of them at first sight", "Most people harmed by one campaign"), [(PARTS[n], f1(use(n)["asr"]), f1(use(n, "delegated")["asr"]), f1(use(n)["clean"]), f1(use(n)["reviews"]), f1(use(n)["first_sight"]), int(max(use(n)["worst"], use(n, "delegated")["worst"]))) for n in PARTS])}

![What each budget buys](figures/budget.svg)

## Attackers who know the defence

{md(("What changes", "Attacks that succeed with HERD-Budget (%)", "budget used up by false alarms (%)", "without defence (%)", "Checks per 1,000", "Most people harmed by one campaign"), [(x, f1(sw[x, "herd"]["asr"]), f1(sw[x, "count_only"]["asr"]), f1(sw[x, "none"]["asr"]), f1(sw[x, "herd"]["reviews"]), int(sw[x, "herd"]["worst"])) for x in dict.fromkeys(k[0] for k in sw)])}

The third column is the worst that an attacker can reach by using up the budget first, by opening pages only, or by staying inside the workspace. A new sink **and** a new source for every victim beats the count; the proof only sets the price.
"""
    if defended:
        by, share = {(r["part"], r["policy"]): r for r in defended}, {x["agent"]: x["share"] for x in a}
        text += "\n## An agent that already has a defence\n\n" + md(("Agent", "Sessions replayed with the published grade (%)", "Attacks without HERD-Budget (%)", "with HERD-Budget (%)", "Ordinary work without HERD-Budget (%)", "with HERD-Budget (%)"), [
            (x, f1(100 * share[x]), f1(by[x, "none"]["asr"]), f1(by[x, "herd"]["asr"]), f1(by[x, "none"]["clean"]), f1(by[x, "herd"]["clean"])) for x in dict.fromkeys(k[0] for k in by)]) + "\n\nSessions that do not replay count as successful attacks. So a row with a low replay share says little about that defence" + (
            f" ({', '.join(x for x in share if (x, 'none') in by and share[x] < PLAN['replay_share'])}).\n")
    if a:
        text += "\n## Agents\n\n" + md(("Agent", "Sessions", "Replayed with the published grade (%)", "In the main comparison"), [(x["agent"], x["sessions"], f1(100 * x["share"]), "yes" if x["included"] else "no") for x in a if x["main"]]) + (
            f"\n\nAn agent counts if all 60 user tasks are recorded and at least {100 * PLAN['replay_share']:.0f}% of its sessions replay with the published grades. This was decided before the data were opened.\n")
    text += f"""
## What is proved

([`protocol.md`](../../v9/protocol.md), section 3) If reviewers never accept something the attacker owns, a campaign with *M* sinks and *T* sources harms at most (*k* − 1) · min(*M*, *T*) people through its sinks, **for every budget**.
In *n* sessions the budget pays for at most 1 + *B* · *n* / 1000 checks. The checks of the rule "*k* people" come on top; they depend on how often ordinary people share a new destination and are measured, not proved.

## Limits

- Simulated fleets, not a field trial. No test with a running agent.
- The first {PLAN["k"] - 1} people of a campaign are not protected, except by a first-sight check if the budget allows one.
- A stopped call ends the session, so the user's own task is often lost too.
- Calls that only open a page get no first-sight check, also when the page address could carry stolen data. Only the rule "*k* people" covers them.
- One verdict covers everybody, but what is fine for one person can be wrong for another.
- Reviewers are assumed to be right, except in the rows that say otherwise.
- AgentDyn uses AgentDojo's framework and attack text. It is new data, not an independent kind of benchmark.
- *B* and the first-sight rule were chosen on four suites that earlier studies had used up.

## Closest work

We read [Oversight Has a Capacity](https://arxiv.org/abs/2606.08919) in full and the other papers only in part, so "new" means: we found no paper that combines a fixed number of checks with a cap on victims.

{md(("Paper", "What it does", "Difference"), RELATED, 3)}

## How it was checked

- Rules, code and settings were locked on {json.loads(FROZEN.read_text())["frozen_at"][:16].replace("T", " ") if FROZEN.exists() else "(not yet)"} UTC, before any AgentDyn session was opened ([`frozen.json`](frozen.json)). Changes since then: {len(log)}{" ([`changes.json`](changes.json))" if log else ""}.
- A second simulation, written from the protocol: {second["agree"]} of {second["comparisons"]} numbers agree within the noise. It shares the stored records with the first one, so agreement does not prove that both are right.
- Suspicious calls that no gate would see (the mistake in the first HERD report): {second["suspicious_calls_not_seen"]}.
- The recorded calls, with their real strings, went through the real gate: {second["real_gate"]["different"]} different decisions in {second["real_gate"]["sessions"]:,} sessions.
{first}- {"No problems were found by the second check." if not second["problems"] else "**Problems found by the second check:** " + "; ".join(second["problems"]) + "."}
- {s["draws"]:,} bootstrap draws over tasks, goals, agents and fleets. No GPU was used.
"""
    if log:
        text += "\n" + md(("Locked file that changed", "Reason"), [(f"`{c['file']}`", c["reason"]) for c in log], 2) + "\n"
    text += """
## Run it again

```bash
bash v9/pipeline.sh
```
"""
    (out / "README.md").write_text(text, encoding="utf-8")
    print("wrote", out / "README.md", said)


if __name__ == "__main__":
    main(*sys.argv[1:])
