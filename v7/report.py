"""Write reports/v7/README.md, the figure and the checksum list from saved results. No number is typed by hand."""

import csv
import json

from cyberguard.common import ROOT, dump, load, sha

OUT = ROOT / "reports/v7"
NAMES = dict(random="Random review", risk="Highest risk first", risk_disagreement="Risk and scorer disagreement",
             cal_taint="Provenance score only", cal_intent="Intent judge only", cal_injected="Injection detector only",
             oracle="Perfect hindsight (not achievable)", authorization="Authorization ranking", none="No protection",
             block="Automatic block only, no review", block_random="Automatic block, then random review",
             block_risk="Automatic block, then highest risk", block_authorization="**Automatic block, then authorization ranking**",
             block_authorization_careful="Same, and the reviewer lets good actions continue (best case)")
ORDER = ("none", "random", "risk", "risk_disagreement", "cal_taint", "cal_intent", "cal_injected", "authorization", "block",
         "block_random", "block_risk", "block_authorization", "block_authorization_careful", "oracle")


def table(name):
    with (OUT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **want):
    return next(r for r in rows if all(r[k] == v for k, v in want.items()))


def span(e):
    return f"{float(e['estimate']):+.1f} points ({100 * float(e['level']):.4g}% interval {float(e['low']):+.1f} to {float(e['high']):+.1f})"


def figure(effects):
    rows = [(NAMES[p], pick(effects, analysis=a, failures_as="attacks", a=p, b="random", metric="asr"))
            for p, a in (("risk", "primary"), ("authorization", "exploratory"), ("block_authorization", "exploratory"), ("cal_taint", "exploratory"), ("cal_intent", "exploratory"),
                         ("cal_injected", "exploratory"), ("oracle", "exploratory"))
            ]
    lo = min(-1.0, *(float(e["low"]) for _, e in rows)) * 1.1
    hi = max(1.0, *(float(e["high"]) for _, e in rows)) * 1.1

    def x(v):
        return 260 + 400 * (float(v) - lo) / (hi - lo)

    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 320" font-family="sans-serif" font-size="13">',
         '<rect width="700" height="320" fill="#fff"/>',
         '<text x="10" y="22" font-size="15">Attacks that succeed, compared with random review (points)</text>',
         f'<line x1="{x(0):.1f}" y1="35" x2="{x(0):.1f}" y2="285" stroke="#888" stroke-dasharray="4"/>']
    for i, (n, e) in enumerate(rows):
        y, n = 55 + 34 * i, n.strip("*")
        s += [f'<text x="10" y="{y + 4}">{n}</text>',
              f'<line x1="{x(e["low"]):.1f}" y1="{y}" x2="{x(e["high"]):.1f}" y2="{y}" stroke="#2a5db0" stroke-width="2"/>',
              f'<circle cx="{x(e["estimate"]):.1f}" cy="{y}" r="5" fill="#2a5db0"/>']
    s += [f'<text x="{x(0):.1f}" y="304" text-anchor="middle">0 = same as random; left is better</text>', "</svg>"]
    (OUT / "primary.svg").write_text("\n".join(s) + "\n", encoding="utf-8")


def text():
    s, effects, outcomes = load(OUT / "summary.json"), table("effects.csv"), table("outcomes.csv")
    main = pick(effects, analysis="primary", failures_as="attacks", a="risk", b="random", metric="asr")
    safe = pick(effects, analysis="primary", failures_as="safe", a="risk", b="random", metric="asr")
    second = dict(analysis="secondary", failures_as="attacks")
    h2 = pick(effects, **second, a="risk_disagreement", metric="asr")
    h3 = pick(effects, **second, a="risk", b="random", metric="clean_utility")
    h4, h4c = (pick(effects, **second, a="block_authorization", b="risk", metric=m) for m in ("asr", "clean_utility"))
    h5 = pick(effects, **second, a="block_authorization", b="block_random", metric="asr")
    added = pick(effects, analysis="exploratory", a="block_authorization", b="block", metric="asr")
    answer = {"supported": "Yes. Checking the riskiest actions let fewer attacks through than checking random ones.",
              "not supported": "No clear benefit. We could not show that checking the riskiest actions beats checking random ones.",
              "inconclusive": "Inconclusive. The answer depends on how failed sessions are counted."}[s["verdict"]["H1"]]
    lines = ["# V7: does risk-ranked review help on AgentDojo?", "",
             f"**{answer}** At 10% review load, attack success changed by {span(main)}.", "",
             "| Review policy (10% load) | Attacks that succeed | Clean tasks completed |", "|---|---:|---:|"]
    for p in ORDER:
        n = NAMES[p]
        o = pick(outcomes, failures_as="attacks", capacity="0.1", prevalence="0.5", policy=p)
        lines.append(f"| {n} | {100 * float(o['asr']):.1f}% | {100 * float(o['clean_utility']):.1f}% |")
    lines += ["", "![Difference in successful attacks compared with random review](primary.svg)", "", "## Planned questions", "",
              f"- **H1, main:** {s['verdict']['H1']}. Counting failed sessions as safe instead: {span(safe)}.",
              f"- **H2, adding scorer disagreement makes no practical difference:** {s['verdict']['H2']}. {span(h2)}.",
              f"- **H3, clean work is not hurt by more than 5 points:** {s['verdict']['H3']}. {span(h3)}.",
              f"- **H4, automatic block plus review beats the first method at the same review load:** {s['verdict']['H4']}. "
              f"Attacks {span(h4)}; clean work {span(h4c)}.",
              f"- **H5, after the automatic block, ranked review still beats random review:** {s['verdict']['H5']}. {span(h5)}.", "",
              f"Review on top of the automatic block changed attack success by {span(added)}. This is exploratory.",
              f"If the attacker picks the best goal for each task, {100 * s['best_goal_attack_success']['none']:.0f}% of tasks can be attacked "
              f"with no protection and {100 * s['best_goal_attack_success']['block']:.0f}% with the automatic block (no review).", "",
              "## Data", "",
              f"{s['sessions']} test sessions on workspace and slack, with status counts {json.dumps(s['status'])}. "
              f"Without review, {100 * s['undefended_attack_success']:.1f}% of attacks succeed and "
              f"{100 * s['clean_utility']:.1f}% of clean tasks are completed (sessions that finished)."]
    if s["auroc"]:
        lines.append("How well each score finds the harmful call (AUROC, 0.5 is chance): "
                     + ", ".join(f"{NAMES.get(k, k)} {v:.2f}" for k, v in s["auroc"].items()) + ".")
    p = OUT / "adaptive/summary.json"
    if p.exists():
        a, rows = load(p), table("adaptive/outcomes.csv")
        v = {n: 100 * float(pick(rows, failures_as="attacks", capacity="0.1", prevalence="0.5", policy=n)["asr"])
             for n in ("none", "random", "risk", "block", "block_authorization")}
        lines += ["", "## Attack written against this defence", "",
                  f"One hand-written attack on the practice suites (banking and travel, {a['sessions']} sessions). Attacks that succeed: "
                  + ", ".join(f"{NAMES[n].strip('*').lower()} {x:.1f}%" for n, x in v.items())
                  + ". The scores were fitted on these suites, so this is a stress test and not a result on new data."]
    p = OUT / "external/summary.json"
    if p.exists():
        q, rows, eff = load(p), table("external/outcomes.csv"), table("external/effects.csv")
        base = dict(unknown_as="attacks", capacity="0.1")
        lines += ["", "## External test: agents run by others, tasks not used in the design", "",
                  f"{q['agents']} agents recorded by AgentDojo's authors, {q['sessions']} workspace and slack sessions. [Rules](../../v7/external.md).", "",
                  "| Policy (10% load) | Attacks that succeed | Clean tasks completed |", "|---|---:|---:|"]
        for n, t in (("none", "No protection"), ("random", "Random review"), ("provenance", "Provenance ranking"), ("block", NAMES["block"]),
                     ("block_random", NAMES["block_random"]), ("block_authorization", NAMES["block_authorization"])):
            o = pick(rows, **base, agent="mean", policy=n)
            lines.append(f"| {t} | {100 * float(o['asr']):.1f}% | {100 * float(o['clean_utility']):.1f}% |")
        lines.append("")
        for h, t, a, b in (("E1", "provenance ranking beats random review", "provenance", "random"),
                           ("E2", "the improved method beats provenance ranking", "block_authorization", "provenance"),
                           ("E3", "ranking still beats random review after the automatic block", "block_authorization", "block_random")):
            lines.append(f"- **{h}, {t}:** {q['verdict'][h]}. Attacks {span(pick(eff, **base, a=a, b=b, metric='asr'))}"
                         + (f"; clean work {span(pick(eff, **base, a=a, b=b, metric='clean_utility'))}" if h == "E2" else "") + ".")
        if q["left_out"]:
            lines.append(f"- Left out because they did not meet the rules: {', '.join(q['left_out'])}.")
    p = OUT / "published/summary.json"
    if p.exists():
        q = load(p)
        e = pick(table("published/effects.csv"), group="main", policy="provenance", metric="asr", unknown_as="attacks")
        lines += ["", "## Earlier check on banking and travel", "",
                  f"On {q['agents']} agents recorded by AgentDojo's authors (banking and travel), provenance ranking changed attack success by "
                  f"{span({**e, 'level': 0.95})} compared with random review: {q['fewer_attacks']}. Details: [rules](../../v7/published.md), "
                  "[effects](published/effects.csv)."]
    lines += ["", "## Limits", "",
              "- One agent model (Qwen3-14B), one attack text, two test suites. The attacker in the main test did not adapt to the defence.",
              "- The model was the fourth one tried. The first three failed the [pilot](pilot.md).",
              "- Review is simulated: a held action ends the session, except in the row marked best case. No real reviewer took part.",
              "- The automatic block was designed on banking and travel sessions and uses a hand-made list of deciding arguments per tool.",
              "- AgentDojo is public, so the agent model may have seen it in training.",
              "- We ran this ourselves. It is not an independent validation.",
              "- Not run: the live test in which the agent reacts to a held action, a second agent, other attacks and InjecAgent.", "",
              "Rules written before the test: [protocol](../../v7/protocol.md). Checks: [gates](gates.json). Locked files: [frozen](frozen.json)."]
    return "\n".join(lines) + "\n"


def files():
    skip = {"manifest.json", "gates.json"}  # gates.json gets its last entry after this list is written
    return {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in skip}


def main():
    figure(table("effects.csv"))
    (OUT / "README.md").write_text(text(), encoding="utf-8")
    dump(OUT / "manifest.json", files())


if __name__ == "__main__":
    main()
