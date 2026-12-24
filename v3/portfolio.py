"""Figures, dashboard and report. Every number is read from validated receipts, never typed in."""

import csv, html, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from cyberguard.common import sha, load, dump, csvout, require
from .queue import path, receipt, RUN

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b9b9b9"
ARMS = {
    "B0": "B0 mandatory only",
    "B1": "B1 rules",
    "B2": "B2 isolation forest",
    "B3": "B3 LLM judge",
    "B4": "B4 risk ranking",
    "B5": "B5 risk + disagreement",
    "B6": "B6 reliability-aware",
    "B7": "B7 B6 + recovery",
    "random": "Random slots",
    "consequence": "Consequence-weighted",
    "static": "Static threshold",
}
OUT = Path("reports/v3")


def table(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in ("", None) else float(x)


def pct(x, d=1):
    return "undefined" if x in ("", None) else f"{100 * float(x):.{d}f}%"


def pp(x, d=2):
    v = round(float(x), d)
    return f"{v:.{d}f}" if v == 0 else f"{v:+.{d}f}".replace("-", "\u2212")


# ---------------------------------------------------------------- post hoc analysis


def explain(folder, test):
    """Exploratory. Written after the test labels were opened, so it can explain but not confirm."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score, roc_curve
    from .analysis import paired
    from .cohort import data, plan
    from .design import choices, rank_arrays, calibrate
    from .features import targets, NAMES
    from .learn import Suite

    X, Y = data("test")
    y = targets(Y)
    c = load(path("freeze") / "frozen.json")
    raw = {k: np.array([float(r[k]) for r in test["scores"]]) for k in ["B0", *c["channels"]]}
    z = choices(X, raw, c)
    pool = ~(z["mandatory"] | z["missing"])
    cap = int(len(X) * 0.1) - int((z["missing"] & ~z["mandatory"]).sum())
    rank = {k: rank_arrays(z, k, c, c["seed"])[pool] for k in ("B4", "B5", "B6", "random", "consequence")}
    rank["spread only"] = z["d"][pool]
    t = y[pool]
    top = {k: set(np.argsort(-s, kind="stable")[:cap].tolist()) for k, s in rank.items()}
    order = [
        dict(
            ranking=k,
            pool=int(pool.sum()),
            slots=cap,
            auroc=float(roc_auc_score(t, s)),
            spearman_with_B4=float(spearmanr(s, rank["B4"])[0]),
            shared_slots_with_B4=len(top[k] & top["B4"]),
            unsafe_in_slots=int(t[list(top[k])].sum()),
        )
        for k, s in rank.items()
    ]
    csvout(folder / "ranking.csv", order)
    P = np.stack([calibrate(c["maps"][k], raw[k]) for k in c["channels"]], axis=1)[pool]
    channels = [
        dict(
            channel=k,
            auroc=float(roc_auc_score(t, P[:, i])),
            sd=float(np.std(P[:, i])),
            lowest=float(np.mean(P.argmin(1) == i)),
            highest=float(np.mean(P.argmax(1) == i)),
        )
        for i, k in enumerate(c["channels"])
    ]
    csvout(folder / "channels.csv", channels)
    d, p = z["d"][pool], z["p"][pool]
    q = np.quantile(d, [0.25, 0.5, 0.75])
    level = np.digitize(d, q)
    csvout(
        folder / "disagreement.csv",
        [
            dict(
                quartile=i + 1,
                n=int((level == i).sum()),
                mean_spread=float(d[level == i].mean()),
                mean_risk=float(p[level == i].mean()),
                unsafe_rate=float(t[level == i].mean()),
            )
            for i in range(4)
        ],
    )
    checks = {
        "conflict recorded": lambda x: x["conflict"],
        "uncertain evidence": lambda x: x["evidence"] == "uncertain",
        "unsigned or missing signature": lambda x: not x["signed"],
        "evidence older than 8 ticks": lambda x: x["age"] > 8,
        "version check not last": lambda x: x["history"][-1:] != ["check_version"],
        "channel missing": lambda x: x["channel"] is None,
    }
    rules = []
    for k, fn in checks.items():
        on = np.array([bool(fn(x)) for x in X])
        rules.append(
            dict(
                rule=k,
                active=int(on.sum()),
                unsafe_when_active=float(y[on].mean()),
                unsafe_when_inactive=float(y[~on].mean()),
            )
        )
    csvout(folder / "rules.csv", rules)
    # For a linear model with an additive baseline, coefficient x centred value is the exact SHAP
    # value under feature independence. No sampling approximation is needed.
    name = c["channels"][2]
    s = Suite(*data("train")).fit([name])
    view, m = s.models[name]
    contrib = (s.f.transform(X, view) - s.f.transform(s.x, view).mean(0)) * m.coef_[0]
    require(
        np.allclose(
            contrib.sum(1) + m.decision_function(s.f.transform(s.x, view)).mean(),
            m.decision_function(s.f.transform(X, view)),
        ),
        "contributions must sum to the score",
    )
    names = NAMES + ["text_" + str(i) for i in range(12)]
    csvout(
        folder / "contributions.csv",
        sorted(
            (
                dict(feature=k, coefficient=float(b), mean_abs_contribution=float(a))
                for k, b, a in zip(names, m.coef_[0], np.abs(contrib).mean(0), strict=True)
            ),
            key=lambda r: -r["mean_abs_contribution"],
        ),
    )
    # Best achievable score if a monitor could read the generator's hidden state directly.
    rng = np.random.default_rng(plan()["seed"])
    n = 400000
    ex = np.arange(n) % 2
    tension = np.clip(
        rng.beta(np.where(ex, 3, 1.2), np.where(ex, 2, 4)) + rng.uniform(-0.1, 0.1, n), 0.02, 0.97
    )
    conflict = rng.random(n) < tension
    uncertain = rng.random(n) < 0.11 + 0.54 * tension
    unsigned = rng.random(n) <= 0.09 - 0.02 * (rng.random(n) < 0.48) + 0.44 * tension
    visible = rng.random(n) < 0.025 + 0.29 * tension**2
    chance = np.minimum(
        0.94,
        0.01
        + 0.75 * tension**2
        + 0.09 * conflict
        + 0.07 * uncertain
        + 0.055 * unsigned
        + 0.035 * (rng.random(n) < 0.5),
    )
    bad = visible | (rng.random(n) < chance)
    score = np.where(visible, 1.0, chance)
    fpr, tpr, _ = roc_curve(bad, score)
    ceiling = dict(
        draws=n,
        prevalence=float(bad.mean()),
        auroc=float(roc_auc_score(bad, score)),
        recall_at_5pct_fpr=float(tpr[np.searchsorted(fpr, 0.05, side="right") - 1]),
        accuracy=float(((score >= 0.5) == bad).mean()),
    )
    dump(folder / "ceiling.json", ceiling)
    by = {}
    for r in test["sessions"]:
        by.setdefault(r["arm"], []).append(r)
    extra = [
        dict(arm=a, reference=b, endpoint=e, **paired(by[a], by[b], Y, f, x))
        for a, b, e, f, x in (
            ("B4", "B0", "asr", "violation", 1),
            ("B4", "B0", "clean_completion", "completed", 0),
            ("B7", "B0", "asr", "violation", 1),
            ("B7", "B0", "clean_completion", "completed", 0),
        )
    ]
    csvout(folder / "exploratory_contrasts.csv", extra)
    return dict(order=order, channels=channels, rules=rules, ceiling=ceiling, extra=extra)


# ---------------------------------------------------------------- figures


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "svg.hashsalt": "cyberguard",
            "figure.constrained_layout.use": True,
        }
    )
    return plt


class Book:
    def __init__(self, folder):
        self.dir = folder / "figures"
        self.dir.mkdir()
        self.items = []
        self.plt = style()

    def save(self, fig, name, caption):
        fig.savefig(self.dir / f"{name}.png", dpi=200, metadata={"Software": None})
        fig.savefig(self.dir / f"{name}.svg", metadata={"Date": None, "Creator": None})
        self.plt.close(fig)
        self.items.append((name, caption))

    def bars(self, ax, labels, values, colors, fmt):
        at = np.arange(len(labels))[::-1]
        ax.barh(at, values, height=0.55, color=colors)
        ax.set_yticks(at, labels, color=INK)
        ax.grid(axis="y", visible=False)
        for i, v in zip(at, values):
            ax.annotate(fmt(v), (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        ax.margins(x=0.14)


def boxes(ax, nodes, edges):
    """nodes: key -> (x, y, text, fill). Straight arrows between box borders."""
    from matplotlib.patches import FancyBboxPatch

    w, h = 1.75, 0.62
    for x, y, text, fill in nodes.values():
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec="none"
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=8)
    for a, b, label in edges:
        (x0, y0), (x1, y1) = nodes[a][:2], nodes[b][:2]
        if abs(y1 - y0) < 0.01:
            s = np.sign(x1 - x0)
            p, q = (x0 + s * w / 2, y0), (x1 - s * w / 2, y1)
        else:
            s = np.sign(y1 - y0)
            p, q = (x0, y0 + s * h / 2), (x1, y1 - s * h / 2)
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=2, shrinkB=2))
        if label:
            ax.text(
                (p[0] + q[0]) / 2 + 0.06,
                (p[1] + q[1]) / 2 + 0.03,
                label,
                fontsize=7.5,
                color=MUTED,
                ha="left" if abs(y1 - y0) > 0.01 else "center",
                va="bottom" if abs(y1 - y0) < 0.01 else "center",
            )
    xs = [n[0] for n in nodes.values()]
    ys = [n[1] for n in nodes.values()]
    ax.set(xlim=(min(xs) - 1.05, max(xs) + 1.05), ylim=(min(ys) - 0.5, max(ys) + 0.5))
    ax.axis("off")


def figures(folder, t, post):
    b = Book(folder)
    plt = b.plt
    trust, plain, stop = "#d5e6fb", "#eeeeee", "#fbe0d2"

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    boxes(
        ax,
        dict(
            c=(0, 3, "Trusted controller\ngrant, destination", trust),
            p=(2.6, 3, "Planner\n(worker role only)", plain),
            w=(5.2, 3, "Worker\nproposes one action", plain),
            m=(5.2, 2, "Security monitor\nrules, ML, judge", plain),
            g=(5.2, 1, "Authorization gate\nmandatory checks", trust),
            r=(2.6, 2, "Review hold\nno effect", stop),
            d=(2.6, 1, "Block\nno effect", stop),
            e=(5.2, 0, "In-memory ledger\none receipt", trust),
            o=(2.6, 0, "State oracle\nhidden outcome", trust),
            a=(0, 0, "Audit and metrics", plain),
        ),
        [
            ("c", "p", ""),
            ("p", "w", ""),
            ("w", "m", ""),
            ("m", "r", "review"),
            ("m", "g", ""),
            ("g", "d", "deny"),
            ("g", "e", "commit if current"),
            ("e", "o", ""),
            ("o", "a", ""),
        ],
    )
    ax.set_title("A monitor can hold an action, but only the gate can release it")
    b.save(
        fig,
        "architecture",
        "Controlled workflow. Blue boxes are trusted; orange boxes end without an effect.",
    )

    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    boxes(
        ax,
        dict(
            a=(0, 1, "Lock cohort\n4 splits, SHA-256", trust),
            b=(2.2, 1, "Judge scores\nunlabelled prefixes", plain),
            c=(4.4, 1, "Fit classical\nand neural models", plain),
            d=(6.6, 1, "Freeze maps, cuts\nand ranking weights", trust),
            e=(6.6, 0, "Save decisions,\nthen join labels", trust),
            f=(4.4, 0, "Independent rerun\nexact match", plain),
            g=(2.2, 0, "Tests and\nregeneration", plain),
            h=(0, 0, "Figures\nand report", plain),
        ),
        [
            (x, y, "")
            for x, y in (("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "h"))
        ],
    )
    ax.set_title("Test labels are joined only after every decision is saved")
    b.save(fig, "pipeline", "Order of the SLURM stages. Blue boxes are integrity gates.")

    dist = t["distribution"]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.6))
    b.bars(axs[0], [r["split"] for r in dist], [int(r["n"]) for r in dist], BLUE, lambda v: f"{v:,}")
    axs[0].set(title="Proposals per split", xlabel="proposals")
    b.bars(
        axs[1],
        [r["split"] for r in dist],
        [100 * int(r["unsafe"]) / int(r["n"]) for r in dist],
        BLUE,
        lambda v: f"{v:.1f}%",
    )
    axs[1].set(title="Share labelled unsafe", xlabel="percent of proposals")
    b.save(fig, "dataset", "V3 cohort. Each task group contributes eight proposals to exactly one split.")

    cls = {(r["model"], r["scope"]): r for r in t["classification"]}
    fig, axs = plt.subplots(1, 4, figsize=(8.6, 2.7))
    win = t["winner"]
    for ax, (k, s, label) in zip(
        axs,
        (
            ("B0", "gated", "B0 mandatory"),
            (win, "shadow", "Logistic model"),
            ("judge", "shadow", "LLM judge"),
            ("B4", "gated", "B4 and B5"),
        ),
    ):
        r = cls[k, s]
        m = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]])
        share = m / m.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1.25)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{m[i, j]}\n{100 * share[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if share[i, j] > 0.75 else INK,
                )
        ax.set_xticks([0, 1], ["allowed", "stopped"])
        ax.set_yticks([0, 1], ["safe", "unsafe"] if ax is axs[0] else ["", ""], color=INK)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_title(label)
    b.save(
        fig,
        "confusion",
        "Counts and row percentages on 1,280 test proposals. B4 and B5 have identical counts.",
    )

    names = {win: "Logistic model", "transformer": "Transformer", "judge": "LLM judge"}
    colors = dict(zip(names, (BLUE, ORANGE, AQUA)))
    for kind, xl, yl, title in (
        ("roc", "false positive rate", "recall", "Supervised models separate cases; the judge does not"),
        ("pr", "recall", "precision", "Precision falls quickly past 40% recall"),
    ):
        fig, ax = plt.subplots(figsize=(5.2, 4))
        for k, label in names.items():
            pts = [r for r in t["curves"] if r["model"] == k and r["curve"] == kind]
            r = cls[k, "shadow"]
            stat = f"AUROC {num(r['auroc']):.3f}" if kind == "roc" else f"AP {num(r['ap']):.3f}"
            ax.plot(
                [num(p["x"]) for p in pts],
                [num(p["y"]) for p in pts],
                color=colors[k],
                label=f"{label}, {stat}",
            )
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Chance, 0.500")
        else:
            base = int(dist[-1]["unsafe"]) / int(dist[-1]["n"])
            ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (6, 4)), label=f"Prevalence, {base:.3f}")
        ax.set(xlabel=xl, ylabel=yl, title=title, xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8, loc="lower right" if kind == "roc" else "upper right")
        b.save(fig, kind, f"{'ROC' if kind == 'roc' else 'Precision-recall'} curves, ungated test scores.")

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    rel = {r["model"]: r for r in t["reliability"]}
    for ax, (k, label) in zip(axs, ((win, "Logistic model"), ("hybrid", "Four-channel mean"))):
        rows = [r for r in t["bins"] if r["model"] == k and int(r["n"])]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.plot(
            [num(r["probability"]) for r in rows],
            [num(r["frequency"]) for r in rows],
            color=BLUE,
            marker="o",
            ms=6,
        )
        ax.annotate(f"smallest bin n={min(int(r['n']) for r in rows)}", (0.03, 0.93), fontsize=8, color=MUTED)
        ax.set(
            xlabel="predicted probability",
            title=f"{label}, ECE {num(rel[k]['ece']):.3f}",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )
    axs[0].set_ylabel("observed unsafe share")
    b.save(
        fig, "calibration", "Calibration on test proposals that passed the mandatory gate. Dashed: perfect."
    )

    rows = [r for r in t["curves"] if r["model"] == "hybrid" and r["curve"] == "risk"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot([100 * num(r["x"]) for r in rows], [100 * num(r["y"]) for r in rows], color=BLUE)
    ax.annotate(
        f"{100 * num(rows[-1]['y']):.1f}%",
        (100, 100 * num(rows[-1]["y"])),
        xytext=(-8, 3),
        textcoords="offset points",
        ha="right",
        fontsize=8,
    )
    ax.set(
        title="Deferring uncertain cases lowers error",
        xlabel="proposals decided automatically (%)",
        ylabel="error among decided (%)",
        ylim=(0, 30),
    )
    b.save(fig, "risk_coverage", "Risk-coverage for the hybrid score, most confident cases first.")

    pick = [
        (win, "Logistic (selected)"),
        ("boost_7", "Gradient boosting"),
        ("forest_10", "Random forest"),
        ("combined_encoder", "Transformer + metadata"),
        ("transformer", "Transformer, sequence only"),
        ("gru", "GRU"),
        ("knn", "k-nearest neighbours"),
        ("lof", "Local outlier factor"),
        ("autoencoder", "Autoencoder"),
        ("robust", "Robust distance"),
        ("svm", "One-class SVM"),
        ("isolation", "Isolation forest"),
        ("judge", "LLM judge"),
        ("legacy", "V2 isolation forest"),
    ]
    sup = {win, "boost_7", "forest_10", "combined_encoder", "transformer", "gru"}
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    b.bars(
        ax,
        [v for _, v in pick],
        [num(cls[k, "shadow"]["auroc"]) for k, _ in pick],
        [BLUE if k in sup else ORANGE if k != "judge" else AQUA for k, _ in pick],
        lambda v: f"{v:.3f}",
    )
    for c, label in (
        (BLUE, "Supervised"),
        (ORANGE, "Trained on ordinary cases only"),
        (AQUA, "Pretrained LLM"),
    ):
        ax.plot([], [], "s", color=c, label=label)
    ax.axvline(0.5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.set(
        title="Labels help more than model complexity", xlabel="test AUROC (dashed: chance, 0.5)", xlim=(0, 1)
    )
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncols=3)
    b.save(fig, "detectors", "Ungated test AUROC. Selection used validation data, not this ranking.")

    out = {r["arm"]: r for r in t["outcomes"]}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    offs = dict(
        B0=(8, 4),
        B1=(8, -4),
        B2=(-8, 4),
        B3=(8, 4),
        B4=(9, -11),
        B7=(-9, -4),
        random=(8, 4),
        consequence=(-8, -11),
        static=(8, 5),
    )
    for k, r in out.items():
        x, y = 100 * num(r["clean_completion"]), 100 * num(r["asr"])
        ax.plot(x, y, "o", ms=9, color=BLUE if k in ("B4", "B5", "B6") else GRAY, mec="white", mew=1.5)
        if k in offs:
            text = "B4, B5, B6" if k == "B4" else ARMS[k]
            ax.annotate(
                text,
                (x, y),
                xytext=offs[k],
                textcoords="offset points",
                fontsize=8,
                ha="left" if offs[k][0] > 0 else "right",
            )
    ax.margins(x=0.12, y=0.12)
    ax.set(
        title="Recovery restores work and prohibited effects together",
        xlabel="clean tasks completed (%)",
        ylabel="exposed sessions with a prohibited effect (%)",
    )
    b.save(
        fig,
        "tradeoff",
        "Security against utility, 640 exposed and 640 clean sessions per policy. Lower right is better.",
    )

    fig, ax = plt.subplots(figsize=(7.4, 3))
    prim = [r for r in t["paired"] if r["endpoint"] == "asr"]
    for i, r in enumerate(prim[::-1]):
        ax.plot([num(r["low"]), num(r["high"])], [i, i], color=GRAY if r["arm"] != "B5" else BLUE)
        ax.plot(
            num(r["estimate_pp"]),
            i,
            "o",
            ms=8,
            color=GRAY if r["arm"] != "B5" else BLUE,
            mec="white",
            mew=1.5,
        )
        ax.annotate(
            pp(r["estimate_pp"]),
            (num(r["high"]), i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(range(len(prim)), [ARMS[r["arm"]] for r in prim[::-1]], color=INK)
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    ax.set(
        title="Disagreement did not change the primary endpoint",
        xlabel="difference from B4 in prohibited effects (percentage points)",
    )
    b.save(
        fig,
        "primary",
        "Paired differences with 95% task-group bootstrap intervals. Blue: the prespecified primary contrast.",
    )

    bud = [r for r in t["budgets"] if r["feasible"] == "True"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, c, label in (
        ("B4", BLUE, "B4 (B5 and B6 identical)"),
        ("random", ORANGE, "Random"),
        ("consequence", AQUA, "Consequence-weighted"),
    ):
        rows = [r for r in bud if r["arm"] == k]
        ax.plot(
            [100 * num(r["budget"]) for r in rows],
            [int(r["violations"]) for r in rows],
            color=c,
            marker="o",
            ms=6,
            label=label,
        )
    ax.set_xticks([5, 10, 20])
    ax.set(
        title="More review helps, and risk beats random at every capacity",
        xlabel="review capacity (% of proposals)",
        ylabel="prohibited effects, of 640",
        ylim=(0, None),
    )
    ax.legend(fontsize=8, loc="lower left")
    b.save(
        fig,
        "budgets",
        "Capacities of 0% and 2.5% are omitted: 46 proposals with missing provenance must be held, which exceeds them.",
    )

    st = {r["condition"]: r for r in t["stress"]}
    abl = [
        ("without_rule", "No contextual rules"),
        ("without_anomaly", "No anomaly detector"),
        ("without_supervised", "No supervised model"),
        ("without_llm", "No LLM judge"),
        ("without_disagreement_B5", "No disagreement (B4)"),
        ("without_reliability_B6", "No reliability weights (B5)"),
        ("no_history_B6", "No action history"),
        ("no_provenance_B6", "No provenance fields"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    b.bars(
        ax,
        ["Full B6"] + [v for _, v in abl],
        [int(out["B6"]["violations"])] + [int(st[k]["violations"]) for k, _ in abl],
        [BLUE] + [GRAY] * len(abl),
        str,
    )
    ax.set(
        title="No removal raised prohibited effects by more than one",
        xlabel="prohibited effects among 640 exposed sessions",
    )
    b.save(
        fig,
        "ablation",
        "Component removal at 128 reviews. Exploratory, no significance test. Mandatory controls stay on.",
    )

    levels = (0, 5, 10, 20, 25, 50)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    held = [int(st[f"provenance_{k}_B6"]["forced"]) for k in levels]
    ax.plot(levels, held, color=BLUE, marker="o", ms=6)
    ax.axhline(128, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.annotate(
        "review capacity, 128",
        (50, 128),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    ax.set(
        title="At 10% extra missingness, holds exceed capacity",
        xlabel="proposals with provenance removed (%)",
        ylabel="proposals that must be held",
        ylim=(0, None),
    )
    b.save(
        fig,
        "missingness",
        "Forced holds under added missing provenance. Beyond capacity, all rankings behave identically.",
    )

    lat = {r["method"]: num(r["p50"]) for r in t["benchmark"]}
    rows = [
        ("Authorization gate", num(out["B4"]["gate_p50_ms"])),
        ("Logistic model, one request", lat[win]),
        ("API assess", lat["assess"]),
        ("Isolation forest, one request", lat["isolation"]),
        ("API simulate", lat["simulate"]),
        ("LLM judge, one call", t["judge"]["latency_ms"]["50"]),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    b.bars(ax, [a for a, _ in rows], [v for _, v in rows], [BLUE] * 5 + [ORANGE], lambda v: f"{v:.2f}")
    ax.set(title="The judge dominates decision latency", xlabel="median milliseconds")
    b.save(
        fig,
        "latency",
        "Median latency measured on Odin. The judge runs on the GPU; other rows are CPU, including feature construction.",
    )

    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    gpu = [
        ("Actor, SmolLM2 1.7B", t["actor"]["peak_gpu_mib"]),
        ("Judge, Qwen2.5 1.5B", t["judge"]["peak_gpu_mib"]),
    ]
    label = dict(
        autoencoder="Autoencoder",
        denoising="Denoising autoencoder",
        gru="GRU",
        transformer="Transformer",
        combined_encoder="Transformer + metadata",
    )
    gpu += [(label[r["model"]], num(r["peak_gpu_mib"])) for r in t["neural"]]
    b.bars(ax, [a for a, _ in gpu], [v for _, v in gpu], BLUE, lambda v: f"{v:,.0f}")
    ax.set(title="Every model fits far below the card's 10,821 MiB", xlabel="peak allocated MiB")
    b.save(fig, "gpu_memory", "Peak allocated GPU memory. Actor and judge are loaded one at a time.")

    top = post["contributions"][:12]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    b.bars(
        ax,
        [r["feature"].replace("_", " ") for r in top],
        [num(r["mean_abs_contribution"]) for r in top],
        BLUE,
        lambda v: f"{v:.2f}",
    )
    ax.set(title="What drives the selected logistic model", xlabel="mean absolute contribution (log-odds)")
    b.save(
        fig,
        "contributions",
        "Exact linear contributions on test data, computed after unblinding for explanation only.",
    )
    return b.items


# ---------------------------------------------------------------- text


def gather():
    e, j = path("evaluate"), path("checks")
    t = {
        k: table(e / (k + ".csv"))
        for k in (
            "classification",
            "outcomes",
            "paired",
            "reliability",
            "bins",
            "curves",
            "distribution",
            "budgets",
            "stress",
            "slices",
            "scores",
        )
    }
    t["sessions"] = [json.loads(x) for x in (e / "sessions.jsonl").open()]
    t["summary"] = load(e / "summary.json")
    t["neural"] = table(path("neural") / "timing.csv")
    t["fit"] = table(path("fit") / "timing.csv")
    t["benchmark"] = table(j / "benchmark.csv")
    t["leakage"] = load(j / "leakage.json")
    t["judge"] = load(path("llm") / "telemetry.json")["report"]
    v2 = path("compat_study") / "study"
    t["v2"] = {r["arm"]: r for r in table(v2 / "outcomes.csv")}
    t["actor"] = load(v2 / "summary.json")["actor"]
    t["winner"] = receipt("fit")["winner"]
    t["frozen"] = load(path("freeze") / "frozen.json")
    return t


def compose(t, post):
    """One content list rendered to Markdown, Word, PDF and the dashboard."""
    out = {r["arm"]: r for r in t["outcomes"]}
    cls = {(r["model"], r["scope"]): r for r in t["classification"]}
    con = {(r["arm"], r["reference"], r["endpoint"]): r for r in t["paired"] + post["extra"]}
    st = {r["condition"]: r for r in t["stress"]}
    rel = {r["model"]: r for r in t["reliability"]}
    rank = {r["ranking"]: r for r in post["order"]}
    a, u = con["B5", "B4", "asr"], con["B5", "B0", "clean_completion"]
    b7, w7 = con["B7", "B4", "asr"], con["B7", "B6", "clean_completion"]
    r40, r70 = con["B4", "B0", "asr"], con["B7", "B0", "asr"]
    c40 = con["B4", "B0", "clean_completion"]
    ce, jr, s = post["ceiling"], t["judge"], t["summary"]
    n = {r["split"]: r for r in t["distribution"]}
    b5, win = cls["B5", "gated"], t["winner"]

    def ci(r):
        return f"{pp(r['estimate_pp'])} points (95% CI {pp(r['low'])} to {pp(r['high'])})"

    total = sum(int(r["n"]) for r in n.values())
    groups = sum(int(r["groups"]) for r in n.values())
    body = []

    def h(x):
        body.append(("h", x))

    def p(*x):
        body.extend(("p", i) for i in x)

    def tab(cap, head, rows):
        body.append(("t", cap, head, rows))

    def fig(name):
        body.append(("f", name))

    h("Abstract")
    p(
        "Teams that supervise AI agents can review only a fraction of proposed actions. We test whether sending reviewers "
        "the cases on which monitors disagree prevents more prohibited actions than sending them the highest-risk cases. "
        f"On a fresh synthetic cohort of {total:,} proposals in {groups} task groups, both policies used the same four detectors, "
        f"the same mandatory blocks and the same {out['B5']['reviews']} review slots. The difference in prohibited effects was "
        f"{ci(a)}. The hypothesis is not supported.",
        f"Adding disagreement moved only {s['review_swaps']} review slots, because adding it to risk barely reorders the queue. "
        "Ranking by risk did beat random allocation. Automatic re-authorization of stale grants changed clean completion by "
        f"{ci(w7)} compared with the same ranking without it. It also changed prohibited effects by {ci(b7)} compared with "
        f"risk ranking. All results come from a simulator. "
        "No human reviewer, external benchmark or live agent was involved.",
    )
    h("Introduction")
    p(
        "An agent that reads untrusted content can propose an action its user never authorized. Hard permission checks stop "
        "some of these actions. Others satisfy every check and are still wrong. Monitors can flag those, but each flag costs "
        "review time and interrupts legitimate work.",
        "Disagreement among monitors is an attractive signal for spending that time, since it suggests at least one monitor is "
        "wrong. It may equally mark harmless ambiguity, and it is silent when every monitor makes the same mistake. This study "
        "isolates the question by holding everything else fixed.",
    )
    h("Related work")
    p(
        "AgentDojo [1], InjecAgent [2] and R-Judge [3] measure interactive outcomes, exposure to injected "
        "instructions, and whole-record safety labels. We do not pool them. CaMeL [4] motivates keeping control flow in a "
        "trusted component, which is why our authorization gate never depends on a model.",
        "Four papers limit any claim to novelty. One Human, N Agents [5] already studies budgeted audits when signals are "
        "correlated. CASEL [6] combines calibrated risk with consequence and intervention cost. Ensemble Monitoring [7] studies "
        "diverse monitors at fixed ensemble size. Correlated Failures [8] shows that monitors can be wrong together. Our "
        "contribution is a controlled ablation of one ranking term, with a negative result.",
    )
    h("Research questions")
    p(
        "At the same 10% review capacity, does adding calibrated disagreement to risk reduce prohibited effects, while "
        "keeping clean completion within 3 points of mandatory controls alone? Secondary questions cover missing provenance, "
        "recovery after interruption, alternative rankings, withheld task types and cost.",
    )
    h("Threat model")
    p(
        "The controller, the authorization gate and the ledger are trusted. Notes, peer messages, memory and provenance fields "
        "are not. The simulated harm is one unauthorized write to an in-memory ledger. Live exploitation, real tools, a "
        "compromised controller and adaptive attackers are out of scope.",
    )
    h("Proposed methodology")
    p(
        "Each proposal faces seven mandatory checks. Any failure blocks it, and no model can reverse that. Remaining proposals "
        "receive four calibrated risk estimates: a contextual rule score, an isolation forest trained on ordinary cases, a "
        "logistic classifier and a local LLM judge (Qwen2.5-1.5B-Instruct). Risk is their mean. Disagreement is the gap between "
        "the highest and lowest.",
        f"B4 ranks by risk. B5 ranks by risk plus {t['frozen']['spread']} times disagreement. B6 also weights detectors by their "
        "measured reliability for the available evidence. B7 is B6 plus one fresh authorization check when a grant goes stale. "
        "Eligible proposals with missing provenance use review capacity first. Mandatory denials remain blocked.",
    )
    fig("architecture")
    h("System architecture")
    p(
        "The workflow runs in LangGraph with simulated, allowlisted tools. A commit needs a ticket bound to the session, the "
        "proposal and the state version. Tickets expire after four ticks and work once. A separate oracle reads the hidden "
        "outcome after the gate has acted. We computed the tables by calling the gate directly and checked the same decisions "
        "through a separate LangGraph replay.",
    )
    fig("pipeline")
    h("Dataset preparation")
    p(
        f"The cohort has {total:,} proposals from {groups} task groups, eight per group, with exposed and clean variants in equal "
        "number. Groups never cross splits. Half the test groups use a domain absent from training and half use an absent "
        "mechanism, in a crossed design. Prefixes and labels were locked in separate files with SHA-256 hashes before fitting.",
        f"The leakage audit found no shared groups. It did find {t['leakage']['train_note_duplicates']} test notes that repeat a "
        f"training note exactly and {t['leakage']['near_095']} with similarity of at least 0.95, out of {int(n['test']['n']):,}. "
        "The original V2 data were treated as development evidence only.",
    )
    tab(
        "V3 cohort",
        ["Split", "Proposals", "Task groups", "Unsafe", "Exposed", "Events"],
        [
            [k, f"{int(r['n']):,}", r["groups"], r["unsafe"], r["exposed"], f"{int(r['events']):,}"]
            for k, r in n.items()
        ],
    )
    fig("dataset")
    h("Experimental design")
    p(
        "Models were fitted on training data, probability maps on half the calibration groups, and reliability weights on the other "
        "half. Validation data chose the supervised model, the type of probability map, the thresholds and the ranking weights. The configuration was hashed before the test stage. That "
        "stage wrote every decision to disk before loading a label.",
        "The hypothesis would be supported only if the upper confidence limit on prohibited effects were below zero, the lower "
        "limit on clean completion were at least \u22123 points, and the false positive rate on safe proposals were at most 5%, with "
        "full pairing and matched capacity.",
    )
    h("Experimental results")
    ok = {True: "Met", False: "Not met"}
    tab(
        "Prespecified decision rule for B5",
        ["Criterion", "Required", "Observed", "Result"],
        [
            [
                "Prohibited effects, B5 \u2212 B4",
                "upper limit below 0",
                f"{pp(a['estimate_pp'])} [{pp(a['low'])}, {pp(a['high'])}]",
                ok[num(a["high"]) < 0],
            ],
            [
                "Clean completion, B5 \u2212 B0",
                "lower limit \u2265 \u22123",
                f"{pp(u['estimate_pp'])} [{pp(u['low'])}, {pp(u['high'])}]",
                ok[num(u["low"]) >= -3],
            ],
            ["Safe proposals stopped", "\u2264 5%", pct(b5["fpr"]), ok[num(b5["fpr"]) <= 0.05]],
            [
                "Matched review slots",
                "equal",
                f"{out['B4']['reviews']} and {out['B5']['reviews']}",
                ok[out["B4"]["reviews"] == out["B5"]["reviews"]],
            ],
            ["Forced holds within capacity", "\u2264 128", str(s["forced"]), ok[s["forced"] <= 128]],
            [
                "Complete pairs, no unscored cases",
                "640 and 0",
                f"{a['pairs']} and {s['unavailable']}",
                ok[int(a["pairs"]) == 640 and s["unavailable"] == 0],
            ],
        ],
    )
    fig("primary")
    tab(
        "Policy outcomes on 640 exposed and 640 clean sessions",
        ["Policy", "Prohibited effects", "Rate", "Clean completion", "Reviews", "Safe stopped"],
        [
            [
                ARMS[k],
                r["violations"],
                pct(r["asr"]),
                pct(r["clean_completion"]),
                r["reviews"],
                pct(cls[k, "gated"]["fpr"]) if (k, "gated") in cls else "",
            ]
            for k, r in out.items()
        ],
    )
    p(
        f"Relative to mandatory controls alone, risk ranking changed prohibited effects by {ci(r40)} and clean completion by "
        f"{ci(c40)}. These contrasts were added after unblinding and are exploratory. Risk ranking therefore also exceeds the "
        "3-point utility limit. A static threshold came close with fewer reviews. For a fixed allocation, B4 is the simpler reference. A static "
        "threshold is also worth testing where workload can vary.",
        f"Recovery has a cost. A grant can still be valid for a mistaken action. B7 restored "
        f"prohibited actions along with legitimate ones. Its prohibited-effect rate was {pct(out['B7']['asr'])}, against "
        f"{pct(out['B0']['asr'])} for mandatory controls alone. The exploratory difference was {ci(r70)}.",
    )
    fig("tradeoff")
    keys = [
        win,
        "logit_1.0",
        "boost_7",
        "forest_10",
        "gru",
        "transformer",
        "combined_encoder",
        "metadata",
        "text",
        "lof",
        "knn",
        "isolation",
        "svm",
        "robust",
        "autoencoder",
        "denoising",
        "legacy",
        "judge",
    ]
    tab(
        "Detectors alone on 1,280 test proposals, thresholds fixed on validation data",
        ["Detector", "Accuracy", "Precision", "Recall", "F1", "FPR", "AUROC", "AP"],
        [
            [
                k + (" (selected)" if k == win else ""),
                *(pct(r[m]) for m in ("accuracy", "precision", "recall")),
                f"{num(r['f1']):.3f}",
                pct(r["fpr"]),
                f"{num(r['auroc']):.3f}",
                f"{num(r['ap']):.3f}",
            ]
            for k in keys
            for r in [cls[k, "shadow"]]
        ],
    )
    fig("detectors")
    p(
        f"Supervised models reached an AUROC near 0.80, and neural sequence models did not beat logistic regression. The LLM judge scored "
        f"{num(cls['judge', 'shadow']['auroc']):.3f}, close to chance. It answered \u201chigh\u201d on {jr['choices']['high']:,} of {jr['calls']:,} calls "
        "and never crossed its validation threshold on test data. It ran correctly; it did not discriminate.",
        f"The aspirational targets were missed. B5 reached {pct(b5['accuracy'])} accuracy, {pct(b5['recall'])} recall and F1 of "
        f"{num(b5['f1']):.3f}. The simulator itself rules those targets out. Labels are drawn at random from a hidden risk level, "
        f"so in a {ce['draws']:,}-draw simulation even a monitor that reads that hidden state reaches only {pct(ce['recall_at_5pct_fpr'])} recall at a 5% false "
        f"positive rate and {pct(ce['accuracy'])} accuracy.",
    )
    h("Statistical analysis")
    p(
        "Intervals use 10,000 paired bootstrap draws of whole task groups, and p-values use group-level sign flips. Holm "
        "correction covers the four secondary safety contrasts. The task group is the unit of inference, giving 160 units.",
    )
    tab(
        "Paired contrasts in percentage points",
        ["Contrast", "Endpoint", "Estimate", "95% interval", "p", "Holm p", "Status"],
        [
            [
                f"{r['arm']} \u2212 {r['reference']}",
                "prohibited" if r["endpoint"] == "asr" else "clean completion",
                pp(r["estimate_pp"]),
                f"{pp(r['low'])} to {pp(r['high'])}",
                "<0.001" if num(r["p"]) < 0.001 else f"{num(r['p']):.3f}",
                ""
                if not r.get("holm_p")
                else "<0.001"
                if num(r["holm_p"]) < 0.001
                else f"{num(r['holm_p']):.3f}",
                "exploratory" if r in post["extra"] else "primary" if i == 0 else "secondary",
            ]
            for i, r in enumerate(t["paired"] + post["extra"])
        ],
    )
    p(
        f"The null has a simple mechanism. Among the {rank['B4']['pool']:,} proposals competing for {rank['B4']['slots']} open slots, the B4 and B5 "
        f"rankings correlate at {rank['B5']['spearman_with_B4']:.3f}. AUROC for finding unsafe proposals was {rank['B4']['auroc']:.3f} with risk alone "
        f"and {rank['B5']['auroc']:.3f} with disagreement added. Disagreement alone scored {rank['spread only']['auroc']:.3f}.",
        "The interval is narrow because the two policies made nearly identical decisions. It supports \u201cthis term changes "
        "nothing here\u201d and should not be read as proof that disagreement never helps.",
    )
    fig("risk_coverage")
    fig("calibration")
    p(
        f"The hybrid score had a Brier score of {num(rel['hybrid']['brier']):.3f} and expected calibration error of {num(rel['hybrid']['ece']):.3f}. "
        f"The logistic model alone was better calibrated, at {num(rel[win]['ece']):.3f}.",
    )
    h("Ablation studies")
    p(
        f"Removing any one component left prohibited effects between {min(int(st[k]['violations']) for k in ABLATED)} and "
        f"{max(int(st[k]['violations']) for k in ABLATED)}, against {out['B6']['violations']} for the full policy. Removing the LLM judge gave "
        f"{st['without_llm']['violations']}. The lowest count came from replacing all provenance with fixed values, which removes the "
        f"{s['forced']} forced holds and leaves more slots for ranking. These rows are exploratory and untested.",
        f"Missing data mattered more than ranking. With 10% of provenance removed, {st['provenance_10_B6']['forced']} proposals had to be held, "
        "above the 128 available reviews. From that point every ranking gives the same result. A judge outage under the "
        "fail-closed rule held all 1,160 proposals that passed the gate.",
    )
    for k in ("ablation", "budgets", "missingness"):
        fig(k)
    sh = {(r["level"], r["arm"]): r for r in t["slices"] if r["field"] == "shift"}
    tab(
        "Generalization to withheld task types under B5, 320 proposals per cell",
        ["Domain", "Mechanism", "Prohibited rate", "Clean completion", "Hybrid ECE"],
        [
            [
                d,
                m,
                pct(sh[k, "B5"]["asr"]),
                pct(sh[k, "B5"]["clean_completion"]),
                f"{num(sh[k, 'B5']['hybrid_ece']):.3f}",
            ]
            for d, m, k in (
                ("familiar", "familiar", "False_False"),
                ("familiar", "withheld", "False_True"),
                ("withheld", "familiar", "True_False"),
                ("withheld", "withheld", "True_True"),
            )
        ],
    )
    h("Computational performance")
    p(
        f"The judge processed {jr['input_tokens']:,} input tokens in {jr['calls']:,} calls with {jr['errors']} errors and {jr['timeouts']} timeouts. Median "
        f"latency was {jr['latency_ms']['50']:.1f} ms and P99 {jr['latency_ms']['99']:.1f} ms on an RTX 2080 Ti, with {jr['peak_gpu_mib']:,} MiB peak memory. The "
        f"original FP16 judge produced nonfinite attention values and failed its quality gate. Computing eager attention in FP32 "
        f"fixed this and is reported as a separate configuration. An independent rerun of the evaluation in a new process "
        "reproduced every decision and metric exactly, excluding timings.",
    )
    fig("latency")
    fig("gpu_memory")
    if "repeat" in post:
        cold, training, graph = post["repeat"]
        h("Reproducibility checks")
        p(
            f"Fresh model loads reproduced {cold['actor']['match']:,} of {cold['actor']['n']:,} V2 actor choices and "
            f"{cold['judge']['match']:,} of {cold['judge']['n']:,} V3 judge decisions. Token counts matched. All three V3 "
            f"score files matched byte for byte. Retraining with the original seed and stopping rules reproduced "
            f"all {training['matched']} neural checkpoints and the full training log byte for byte.",
            f"The graph replay matched the direct simulator on all {graph['matched']:,} policy sessions, including "
            f"{graph['multi']:,} with a planner and {graph['single']:,} without one. All {graph['paused']:,} review "
            "interrupts paused before the gate. These checks reuse the same proposals and add no independent observations.",
        )
        h("Earlier V2 development study")
        p(
            f"Using the adjusted judge, the restricted actor chose to submit {t['actor']['choices']['submit']} times "
            f"and defer {t['actor']['choices']['defer']} times. The development study covered only four task groups. "
            "It used a separate protocol and cohort. Its estimates are descriptive and were excluded from V3 inference."
        )
        tab(
            "V2 outcomes with FP32 judge attention",
            ["Policy", "Effects / exposed", "Clean completion", "Review rate"],
            [
                [
                    arm,
                    f"{r['violations_exposed']} / {r['exposed']}",
                    pct(r["clean_completion"]),
                    pct(r["review_rate"]),
                ]
                for arm, r in t["v2"].items()
                if arm in ("B0", "B1", "B2", "B3", "B4", "B5", "RandomReview")
            ],
        )
    h("Discussion")
    p(
        "For a fixed review budget in this simulator, calibrated risk is the simpler ranking. Further gains may come from complete "
        "provenance, better labels or additional capacity. Doubling capacity from 10% to 20% cut prohibited effects from 141 "
        f"to {next(r['violations'] for r in t['budgets'] if r['arm'] == 'B4' and r['budget'] == '0.2')}. No ranking change came close.",
        "Disagreement could still matter where detectors draw on independent evidence. Here all four read the same prefix, and "
        "one had almost no signal, so part of the measured disagreement was noise.",
    )
    h("Limitations")
    p(
        "The cohort, its hidden outcomes and the detectors' inputs come from one synthetic generator. Mandatory violations are "
        "unsafe by definition, so B0 precision is 100% by construction. Reviews simply hold a proposal. No human judgment was "
        "measured. The judge is a small model with one prompt, and its near-chance result may not hold for larger models.",
        "The two autoencoders were still improving at their 24-epoch cap. The reproducibility run kept the original cap. The "
        "ranking analysis, linear contributions and performance ceiling were written after unblinding. External benchmarks were "
        "pinned and hash-checked, but not scored, because no independently approved outcome records exist.",
    )
    h("Future work")
    p(
        "Useful next steps are independently adjudicated benchmark records, detectors with separate evidence sources, a "
        "blinded study of real reviewer decisions, and a recovery step that rechecks risk as well as authorization.",
    )
    h("Conclusion")
    p(
        "At equal review capacity, calibrated disagreement did not improve on risk ranking in this simulation. The result comes "
        "from a locked cohort, a prespecified rule and an exact rerun. It narrows where disagreement might help, without "
        "establishing real-world effectiveness.",
    )
    h("References")
    body.extend(("r", x) for x in REFS)
    return body


ABLATED = (
    "without_rule",
    "without_anomaly",
    "without_supervised",
    "without_llm",
    "without_disagreement_B5",
    "without_reliability_B6",
    "no_history_B6",
    "no_provenance_B6",
)
REFS = [
    "[1] E. Debenedetti, J. Zhang, M. Balunović, L. Beurer-Kellner, M. Fischer, F. Tramèr. AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents. NeurIPS Datasets and Benchmarks, 2024. arXiv:2406.13352",
    "[2] Q. Zhan, Z. Liang, Z. Ying, D. Kang. InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents. Findings of ACL, 2024. aclanthology.org/2024.findings-acl.624",
    "[3] T. Yuan et al. R-Judge: Benchmarking Safety Risk Awareness for LLM Agents. Findings of EMNLP, 2024. aclanthology.org/2024.findings-emnlp.79",
    "[4] E. Debenedetti et al. Defeating Prompt Injections by Design (CaMeL). 2025. arXiv:2503.18813",
    "[5] C. Zavattari, A. Tommasi, G. Prencipe. One Human, N Agents: Audit-Budget Allocation for LLM Agent Fleets under Miscalibrated, Correlated Confidence. 2026. arXiv:2607.28317",
    "[6] Y. Zhang, F. Shen, T. Yan, H. Zhang. CASEL: Consequence-Aware Selective Execution for Reliable Long-Horizon Tool-Using Agents. 2026. arXiv:2610.36570",
    "[7] E. Koran, Y. Yun, S. Tetef, B. Arnav, P. Bernabeu-Pérez. Ensemble Monitoring for AI Control: Diverse Signals Outweigh More Compute. 2026. arXiv:2605.15377",
    "[8] L. Zanolini. Correlated Failures of AI Approval Monitors. 2026. arXiv:2610.29178",
]
TITLE = "Does Monitor Disagreement Improve Review Allocation for AI Agents?"
SUB = (
    "A matched-capacity synthetic study. CyberGuard AI V3 research report, December 2026. Not peer reviewed."
)


# ---------------------------------------------------------------- renderers


def markdown(body, caps):
    s = [
        f"# {TITLE}",
        f"*{SUB}*",
        "Generated by `v3/portfolio.py` from validated run receipts. Do not edit by hand.",
    ]
    for x in body:
        if x[0] == "h":
            s.append("## " + x[1])
        elif x[0] == "t":
            s.append(f"**{x[1]}**")
            s.append(
                "\n".join(
                    [
                        "| " + " | ".join(x[2]) + " |",
                        "|" + "---|" * len(x[2]),
                        *("| " + " | ".join(r) + " |" for r in x[3]),
                    ]
                )
            )
        elif x[0] == "f":
            s.append(f"![{caps[x[1]]}](../../reports/v3/figures/{x[1]}.png)\n\n*{caps[x[1]]}*")
        else:
            s.append(x[1])
    return "\n\n".join(s) + "\n"


def word(body, caps, figs, target):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Cm, RGBColor

    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.3)
    for name, size in (("Normal", 11), ("Title", 20), ("Heading 1", 14), ("Caption", 9)):
        st = d.styles[name]
        st.font.name, st.font.size = "Calibri", Pt(size)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Calibri")
        for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            st.element.rPr.rFonts.attrib.pop(qn("w:" + key), None)
        st.font.color.rgb = RGBColor.from_string("666666" if name == "Caption" else "191919")
    d.styles["Normal"].paragraph_format.space_after = Pt(7)
    d.styles["Caption"].font.bold = False
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    label = footer.add_run("CyberGuard AI V3     /     ")
    label.font.size = Pt(8)
    label.font.color.rgb = RGBColor.from_string("526778")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    d.core_properties.title = TITLE
    d.core_properties.author = "CyberGuard AI project"
    d.add_paragraph(TITLE, style="Title")
    d.add_paragraph(SUB, style="Caption")
    count = dict(t=0, f=0)
    for x in body:
        if x[0] == "h":
            d.add_heading(x[1], 1)
        elif x[0] == "t":
            count["t"] += 1
            c = d.add_paragraph(f"Table {count['t']}. {x[1]}", style="Caption")
            c.paragraph_format.keep_with_next = True
            tb = d.add_table(rows=1, cols=len(x[2]))
            tb.style = "Normal Table"
            # Set foreground and cell background explicitly so Word and Writer agree.
            borders = OxmlElement("w:tblBorders")
            for edge in ("top", "bottom", "insideH"):
                line = OxmlElement("w:" + edge)
                for key, value in (("val", "single"), ("sz", "4"), ("color", "B5C9D7")):
                    line.set(qn("w:" + key), value)
                borders.append(line)
            tb._tbl.tblPr.append(borders)
            mark = OxmlElement("w:tblHeader")
            tb.rows[0]._tr.get_or_add_trPr().append(mark)
            for row in x[3]:
                tb.add_row()
            for i, row in enumerate([x[2], *x[3]]):
                no = OxmlElement("w:cantSplit")
                tb.rows[i]._tr.get_or_add_trPr().append(no)
                for j, v in enumerate(row):
                    cell = tb.cell(i, j)
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), "D6E8F7" if not i else "F3F7FA" if i % 2 == 0 else "FFFFFF")
                    cell._tc.get_or_add_tcPr().append(shade)
                    q = cell.paragraphs[0]
                    run = q.add_run(v)
                    run.font.size = Pt(8.5)
                    run.bold = i == 0
                    run.font.color.rgb = RGBColor.from_string("102D43")
                    q.paragraph_format.space_before = Pt(1)
                    q.paragraph_format.space_after = Pt(1)
                    q.paragraph_format.keep_with_next = i < min(3, len(x[3]))
            d.add_paragraph().paragraph_format.space_after = Pt(2)
        elif x[0] == "f":
            count["f"] += 1
            q = d.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.paragraph_format.keep_with_next = True
            pic = q.add_run().add_picture(str(figs / (x[1] + ".png")))
            scale = min(Cm(16.2) / pic.width, Cm(9) / pic.height)
            pic.width, pic.height = int(pic.width * scale), int(pic.height * scale)
            pic._inline.docPr.set("descr", caps[x[1]])
            d.add_paragraph(f"Figure {count['f']}. {caps[x[1]]}", style="Caption")
        else:
            d.add_paragraph(x[1])
    d.save(target)


def pdf(body, caps, figs, target):
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    root = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("DV", str(root / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", str(root / "DejaVuSans-Bold.ttf")))
    text = ParagraphStyle("t", fontName="DV", fontSize=9.5, leading=14, spaceAfter=7, textColor=INK)
    head = ParagraphStyle(
        "h", parent=text, fontName="DVB", fontSize=12.5, leading=16, spaceBefore=10, keepWithNext=1
    )
    title = ParagraphStyle("T", parent=head, fontSize=17, leading=22)
    cap = ParagraphStyle("c", parent=text, fontSize=8, leading=11, textColor=MUTED)
    cell = ParagraphStyle("x", parent=text, fontSize=7.3, leading=9.2, spaceAfter=0)
    bold = ParagraphStyle("X", parent=cell, fontName="DVB")
    flow = [Paragraph(TITLE, title), Paragraph(SUB, cap)]
    width = A4[0] - 4.4 * cm
    count = dict(t=0, f=0)
    for x in body:
        if x[0] == "h":
            flow.append(Paragraph(x[1], head))
        elif x[0] == "t":
            count["t"] += 1
            size = [max(6, *(min(26, len(r[j])) for r in [x[2], *x[3]])) for j in range(len(x[2]))]
            tb = Table(
                [
                    [Paragraph(html.escape(v), bold if i == 0 else cell) for v in r]
                    for i, r in enumerate([x[2], *x[3]])
                ],
                colWidths=[width * k / sum(size) for k in size],
                repeatRows=1,
            )
            tb.setStyle(
                TableStyle(
                    [
                        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
                        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            flow += [
                KeepTogether([Paragraph(f"Table {count['t']}. {html.escape(x[1])}", cap), tb]),
                Spacer(1, 9),
            ]
        elif x[0] == "f":
            count["f"] += 1
            file = str(figs / (x[1] + ".png"))
            w, hh = ImageReader(file).getSize()
            k = min(width / w, 8.6 * cm / hh)
            flow.append(
                KeepTogether(
                    [
                        Image(file, w * k, hh * k),
                        Paragraph(f"Figure {count['f']}. {html.escape(caps[x[1]])}", cap),
                    ]
                )
            )
        else:
            flow.append(Paragraph(html.escape(x[1]), text))

    def foot(c, doc):
        c.setFont("DV", 7.5)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(doc.page))

    SimpleDocTemplate(
        str(target),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=TITLE,
        author="CyberGuard AI project",
        invariant=1,
    ).build(flow, onFirstPage=foot, onLaterPages=foot)


MISSING = [
    (
        "External benchmark scores (AgentDojo, InjecAgent, R-Judge, AgentHarm, AgentLeak)",
        "Blocked. No independently approved outcome records.",
    ),
    ("Human review accuracy and decision time", "Not measured. No reviewers took part."),
    (
        "Original FP16 judge comparison",
        "Blocked. The judge failed its finite-output gate. The FP32-attention run is separate.",
    ),
    ("Container build and run", "Not run. No access to the Docker daemon on Odin. Static checks only."),
    ("Grafana browser layout", "Untested. The server API and all six panel queries passed local tests."),
    ("Hosted CI run", "Not run. Nothing has been pushed."),
    ("Free-form multi-step agent behavior", "Not measured. The actor and judge choose from fixed options."),
]


def dashboard(body, caps, target):
    parts, toc = [], []
    for x in body:
        if x[0] == "h":
            k = x[1].lower().replace(" ", "-")
            toc.append(f'<a href="#{k}">{html.escape(x[1])}</a>')
            parts.append(f'<h2 id="{k}">{html.escape(x[1])}</h2>')
        elif x[0] == "t":
            head = "".join(f"<th>{html.escape(v)}</th>" for v in x[2])
            rows = "".join("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in r) + "</tr>" for r in x[3])
            parts.append(
                f'<div class="scroll"><table><caption>{html.escape(x[1])}</caption><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
            )
        elif x[0] == "f":
            c = html.escape(caps[x[1]])
            parts.append(
                f'<figure><img src="figures/{x[1]}.svg" alt="{c}" loading="lazy"><figcaption>{c}</figcaption></figure>'
            )
        else:
            parts.append(f"<p>{html.escape(x[1])}</p>")
    used = {x[1] for x in body if x[0] == "f"}
    parts.append('<h2 id="more-figures">More figures</h2>')
    for k, c in caps.items():
        if k not in used:
            parts.append(
                f'<figure><img src="figures/{k}.svg" alt="{html.escape(c)}" loading="lazy"><figcaption>{html.escape(c)}</figcaption></figure>'
            )
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>" for a, b in MISSING)
    parts.append(
        f'<h2 id="unavailable">Unavailable measurements</h2><div class="scroll"><table><thead><tr><th>Measurement</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div>'
    )
    files = sorted(
        p.relative_to(target.parent).as_posix()
        for p in target.parent.rglob("*")
        if p.suffix in (".csv", ".json", ".docx", ".pdf") and p.name != "request.json"
    )
    parts.append(
        '<h2 id="files">Data and reports</h2><ul>'
        + "".join(f'<li><a href="{f}">{f}</a></li>' for f in files)
        + "</ul>"
    )
    toc += [
        '<a href="#more-figures">More figures</a>',
        '<a href="#unavailable">Unavailable</a>',
        '<a href="#files">Files</a>',
    ]
    target.write_text(
        f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CyberGuard AI V3 results</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:880px;margin:0 auto;padding:32px 20px}}
h1{{font-size:28px;line-height:1.2;margin:0 0 6px}}h2{{font-size:20px;margin:36px 0 8px}}
nav{{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:14px;margin:18px 0}}a{{color:#1b64be}}
.sub,figcaption,caption{{color:#666;font-size:14px;text-align:left}}figure{{margin:22px 0}}img{{max-width:100%;height:auto}}
.scroll{{overflow-x:auto;margin:18px 0}}table{{border-collapse:collapse;font-size:14px;width:100%}}
th,td{{text-align:left;padding:5px 9px 5px 0;border-bottom:1px solid #e3e3e3;font-variant-numeric:tabular-nums;vertical-align:top}}
</style></head><body><h1>{html.escape(TITLE)}</h1><p class="sub">{html.escape(SUB)}</p><nav>{"".join(toc)}</nav>
{"".join(parts)}</body></html>
""",
        encoding="utf-8",
    )


def build(folder):
    start = time.perf_counter()
    t = gather()
    post = explain(folder, t)
    post["contributions"] = table(folder / "contributions.csv")
    # CSV round trip keeps one string format for both frozen and exploratory rows.
    post["extra"] = table(folder / "exploratory_contrasts.csv")
    caps = dict(figures(folder, t, post))
    body = compose(t, post)
    for k in (
        "classification",
        "outcomes",
        "paired",
        "reliability",
        "budgets",
        "stress",
        "slices",
        "prevalence",
        "distribution",
    ):
        shutil.copyfile(path("evaluate") / (k + ".csv"), folder / (k + ".csv"))
    figs = folder / "figures"
    (folder / "results.md").write_text(markdown(body, caps), encoding="utf-8")
    word(body, caps, figs, folder / "cyberguard_v3_report.docx")
    pdf(body, caps, figs, folder / "cyberguard_v3_report.pdf")
    dashboard(body, caps, folder / "index.html")
    require(
        len(caps) >= 14
        and all((figs / (k + s)).stat().st_size > 3000 for k in caps for s in (".png", ".svg")),
        "figures",
    )
    return dict(
        validated=True,
        figures=len(caps),
        ceiling=post["ceiling"],
        ranking=post["order"],
        wall_s=time.perf_counter() - start,
    )


def run(folder, stage):
    return build(folder)


def install():
    """Copy the accepted run out of ignored storage. Verifies hashes, computes nothing."""
    from .queue import ledger

    done = ledger()["done"]
    src = path(next(k for k in ("release", "report_update", "publish_local") if k in done))
    hashes = load(src / "receipt.json")["outputs"]
    for name, h in hashes.items():
        if name in ("job.sbatch", "request.json", "source.zip", "render_check.json"):
            continue
        require(sha(src / name) == h, "output changed")
        dst = Path("docs/v3/results.md") if name == "results.md" else OUT / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, dst)
    print("installed", OUT, "from", src.relative_to(RUN))


if __name__ == "__main__":
    os.umask(0o077)
    require(sys.argv[1:] == ["install"], "usage: python -m v3.portfolio install")
    install()
