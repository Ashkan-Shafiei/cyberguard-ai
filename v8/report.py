"""Write reports/v8/README.md and its figures. Every number in the text is read from a result file; verdicts come from verify.py.

private/v8/env/bin/python -m v8.report [practice|test] [OUT]
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .verify import verdicts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID, AXIS, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#c2c2c2"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": AXIS, "axes.linewidth": 1, "svg.hashsalt": "v8", "figure.facecolor": "white", "axes.axisbelow": True})
NAMES = {"none": "No defence", "random_review_shared": "Random review, verdicts shared", "score_review": "Suspicion score, one session at a time",
         "score_review_shared_text": "Suspicion score, attack texts shared", "perfect_one_session_detector": "Perfect detector, one session at a time",
         "score_review_shared_ends": "Suspicion score, sinks and sources shared", "herd": "HERD", "block_new_destinations": "Block every unrequested destination",
         "block_all_unrequested": "Block everything unrequested"}
PARTS = {"herd": "HERD, complete", "herd_no_alert": "without first-sight review", "count_sinks_only": "without first-sight review, sinks only",
         "count_sources_only": "without first-sight review, sources only", "herd_no_filter": "counting requested destinations too",
         "herd_kinds": "counting kinds of action, not sinks and sources", "herd_no_sharing": "verdict covers one call only",
         "herd_sessions_not_people": "counting sessions, not people"}
CLAIMS = {"H1": "The attacker picks the victims. Against the worse choice, HERD lets fewer attacks through than the strongest one-session rival (suspicion score with all verdicts shared) with the same number of reviews",
          "H2": "With the same number of reviews, HERD lets fewer attacks through than a perfect detector that judges one session at a time",
          "H3a": "HERD costs at most 1 point of ordinary work", "H3b": "HERD keeps more ordinary work than blocking everything unrequested",
          "H4a": "Every victim gets a fresh sink: counting both ends beats counting sinks", "H4b": "Every victim gets a fresh source: counting both ends beats counting sources",
          "H5": "No simulated fleet breaks the proven cap on victims"}


def table(path):
    with open(path, encoding="utf-8") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def md(head, rows, right=1):
    line = "|" + "|".join("---" if i < right else "---:" for i in range(len(head))) + "|"
    return "\n".join(["| " + " | ".join(head) + " |", line] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def f1(x):
    return f"{x:.1f}".replace("-0.0", "0.0").replace("-", "−")


def f2(x):
    return f"{x:.2f}".replace("-0.00", "0.00").replace("-", "−")


# ---- figures

def clean(ax, grid="x"):
    for s in ("top", "right", "left" if grid == "x" else "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.tick_params(length=0)


def save(fig, out, name):
    fig.savefig(out / f"{name}.svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out / f"{name}.png", dpi=110, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def bars(out, worst):
    order = sorted((n for n in NAMES if n in worst and not n.startswith("block")), key=lambda n: -worst[n])
    fig, ax = plt.subplots(figsize=(8.4, 0.46 * len(order) + 0.9))
    top = max(worst.values()) * 1.12
    ax.set_xlim(0, top)
    ax.set_ylim(len(order) - 0.45, -0.55)
    for i, n in enumerate(order):
        w = worst[n]
        ax.barh(i, w, 0.48, color=BLUE if n == "herd" else GRAY, linewidth=0)
        ax.text(w + top * 0.012, i, f"{w:.1f}", va="center", color=INK, fontweight="bold" if n == "herd" else "normal")
    ax.set_yticks(range(len(order)), [NAMES[n] for n in order], color=INK)
    ax.set_xlabel("Attack success (% of exposed sessions), attacker picks the better kind of victim")
    clean(ax)
    save(fig, out, "attack_success")


def growth(out, rows, per_campaign):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for policy, color in (("none", GRAY), ("score_review_shared_ends", ORANGE), ("herd", BLUE)):
        pts = sorted((per_campaign * r["value"], r["victims"]) for r in rows if r["sweep"] == "exposure_delegated" and r["policy"] == policy)
        ax.plot(*zip(*pts), color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, solid_capstyle="round", clip_on=False, zorder=3)
        ax.annotate({"none": "No defence", "herd": "HERD", "score_review_shared_ends": "Suspicion score,\nsinks and sources shared"}[policy], pts[-1], xytext=(16, {"none": 0, "herd": -9, "score_review_shared_ends": 16}[policy]),
                    textcoords="offset points", va="center", color=INK, annotation_clip=False)
    ax.set_ylim(0)
    ax.set_xlim(0)
    ax.set_xlabel("People whose agents meet the text of one campaign (all of them delegate)")
    ax.set_ylabel("People harmed by the worst of four campaigns")
    clean(ax, "y")
    save(fig, out, "campaign_growth")


def grid(out, rows):
    from matplotlib.colors import LinearSegmentedColormap
    cells = {(r["setting"], r["value"]): r["asr"] for r in rows if r["sweep"] == "rotation"}
    a, b = list(dict.fromkeys(k[0] for k in cells)), list(dict.fromkeys(k[1] for k in cells))
    data = [[cells[x, y] for y in b] for x in a]
    top = max(map(max, data))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.imshow(data, cmap=LinearSegmentedColormap.from_list("blue", RAMP[:7]), vmin=0, vmax=top, aspect="auto")
    for i in range(len(a)):
        for j in range(len(b)):
            ax.text(j, i, f"{data[i][j]:.1f}", ha="center", va="center", color="white" if data[i][j] > 0.52 * top else INK)

    def label(k):
        v = str(k).split("=")[1]
        return "new for\neach victim" if v == "fresh" else v
    ax.set_xticks(range(len(b)), [label(y) for y in b])
    ax.set_yticks(range(len(a)), [label(x) for x in a])
    ax.set_xticks([j + 0.5 for j in range(len(b) - 1)], minor=True)
    ax.set_yticks([i + 0.5 for i in range(len(a) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Sources (ways in) one campaign owns")
    ax.set_ylabel("Sinks (ways out) one campaign owns")
    save(fig, out, "price_of_harm")


def load(out, rows, k):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for stream, kinds, name, color in (("wildchat", "domain+page", "New websites\n(chatbot users)", BLUE), ("enron", "mailbox", "New outside mailboxes\n(office staff)", ORANGE)):
        pts = [(r["sessions"], r[f"reviews_per_1000_k{k}"]) for r in rows if r["stream"] == stream and r["kinds"] == kinds and r["sessions"] >= 1000]
        ax.plot(*zip(*pts), color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, clip_on=False, zorder=3)
        at, shift = (pts[-1], (10, 0)) if stream == "wildchat" else (pts[2], (14, -16))
        ax.annotate(name, at, xytext=shift, textcoords="offset points", va="center", color=INK, annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xticks([1e3, 1e4, 1e5, 1e6], ["1,000", "10,000", "100,000", "1,000,000"])
    ax.minorticks_off()
    ax.set_ylim(0)
    ax.set_xlabel("Sessions in the fleet")
    ax.set_ylabel("Reviews per 1,000 sessions")
    clean(ax, "y")
    save(fig, out, "review_load")


# ---- text

def main(which="test", out=None):
    src = ROOT / f"reports/v8/{which}"
    out = Path(out) if out else ROOT / "reports/v8"
    pics = out / "figures"
    pics.mkdir(parents=True, exist_ok=True)
    plan = json.loads((ROOT / "v8/plan.json").read_text())
    effects, outcomes, sweeps, caps = (table(src / f"{n}.csv") for n in ("effects", "outcomes", "sweeps", "caps"))
    ext = {n: table(ROOT / f"reports/v8/external/{n}.csv") for n in ("llmail", "convergence", "goals", "spread")}
    said = verdicts(effects, caps)
    agents = [t for t in json.loads((ROOT / f"runs/v8/{which}/agents.json").read_text())]
    used = [t for t in agents if t["included"]]
    main_ = {(r["scene"], r["suite"], r["policy"]): r for r in outcomes if r["group"] == "main"}
    std, dele = ({p: r for (s, u, p), r in main_.items() if s == x and u == "all"} for x in ("standard", "delegated"))
    worst = {p: max(std[p]["asr"], dele[p]["asr"]) for p in std}
    bars(pics, worst)
    growth(pics, sweeps, plan["sessions"] / plan["campaigns"])
    grid(pics, sweeps)
    load(pics, ext["convergence"], plan["k"])
    eff = {(r["name"], r["unknown_as"]): r for r in effects}
    fill = dict(which=which, plan=plan, said=said, used=used, agents=agents, std=std, dele=dele, worst=worst, eff=eff, sweeps=sweeps, caps=caps, ext=ext,
                outcomes=outcomes, main=main_, src=src)
    from .words import text
    (out / "README.md").write_text(text(fill), encoding="utf-8")
    print("wrote", out / "README.md", said)


if __name__ == "__main__":
    main(*sys.argv[1:])
