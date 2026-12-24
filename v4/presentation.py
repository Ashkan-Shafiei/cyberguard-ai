"""Generate the manuscript and local interactive figures from sealed summaries."""

import csv
import subprocess
import tempfile
import html
import shutil
from pathlib import Path
import numpy as np
from cyberguard.common import sha, load, dump, require, write
from v3 import portfolio as layout, local_validation as office
from .pipeline import path, result

TITLE = "When does a changed field help prevent a wrong write?"
SUB = "CyberGuard AI V4  /  A controlled simulation of shared reference repair  /  24 December 2026"
PRIMARY = "Primary"
TRANSFER = "Transfer"
EXTRA = "Precision"
STUDIES = (PRIMARY, TRANSFER, EXTRA)
ENVS = ("coupled", "half", "crossed")
NAMES = ("Coupled", "Half crossed", "Crossed")
INK = "#14334b"
GREEN = "#00766b"
RED = "#b74529"
BLUE = "#265cab"
AMBER = "#a46100"
MUTED = "#637789"


def read(f):
    with f.open(newline="") as src:
        return list(csv.DictReader(src))


def pct(val):
    return f"{100 * float(val):.2f}%"


def pp(x):
    return f"{float(x):+.3f}".replace("-", "−")


def interval(r):
    return f"[{pp(r['low'])}, {pp(r['high'])}]"


def delta(r):
    return pp(r["delta_pp"]) + " " + interval(r)


def gather(out):
    prior = path("repeat")
    check = prior / "followup"
    files = {
        "lock": ["cohort.csv"],
        "fit": ["training.csv", "calibration.csv", "selection.csv", "frozen.json", "timing.csv"],
        "actors": ["inference.json"],
        "decide": ["timing.csv"],
        "evaluate": [
            "outcomes.csv",
            "contrasts.csv",
            "batch_contrasts.csv",
            "slices.csv",
            "calibration_bins.csv",
            "workload_checks.csv",
            "streams.csv",
            "classification.csv",
            "verdict.json",
        ],
        "repeat": [
            "prediction_replay.csv",
            "receipt_replay.csv",
            "replication.json",
            "latency.csv",
            "latency_samples.csv",
            "contracts.txt",
        ],
    }
    for stage, names in files.items():
        for name in names:
            target = {
                "timing.csv": stage + "_timing.csv",
                "verdict.json": "original_numeric_verdict.json",
            }.get(name, name)
            shutil.copyfile(path(stage) / name, out / target)
    for f in check.glob("*.csv"):
        shutil.copyfile(f, out / f.name)
    for name in ("confirmation.json", "rules.json"):
        shutil.copyfile(check / name, out / name)

    def table(name):
        return read(out / (name + ".csv"))

    t = {
        k: table(k)
        for k in (
            "cohort",
            "selection",
            "classification",
            "latency",
            "switch",
            "fit_timing",
            "attribution",
            "confirmation_streams",
            "precision_streams",
        )
    }
    t["inference"] = load(out / "inference.json")
    t["original"] = {
        r["arm"]: r for r in table("outcomes") if r["condition"] == "coupled" and r["split"] == "test"
    }
    t["original_delta"] = {r["contrast"]: r for r in table("contrasts") if r["split"] == "test"}
    t["effects"] = {}
    t["data"] = {}
    t["check"] = load(out / "confirmation.json")
    t["precision"] = load(out / "precision.json")
    for study in STUDIES:
        new = study == EXTRA
        split = "test" if study == PRIMARY else "transfer"
        t["effects"][study] = {
            r["contrast"]: r for r in table("precision_effects" if new else "effects") if r["split"] == split
        }
        t["data"][study] = {
            (r["condition"], r["arm"]): r
            for r in table("precision_results" if new else "confirmation")
            if r["split"] == split
        }
        for e in ENVS:

            def policy(arm):
                return t["data"][study][e, arm]

            ref = policy("feedback")
            for arm in ("disjoint", "reverse", "status", "adaptive_greedy"):
                row = policy(arm)
                require(
                    ref["paid_reads"] == row["paid_reads"] and row["bypasses"] == row["missing"] == "0",
                    "budget/coverage",
                )
                diff = float(ref["wrong_rate"]) - float(row["wrong_rate"])
                require(
                    abs(100 * diff - float(t["effects"][study][f"{e}_{arm}"]["delta_pp"])) < 1e-8,
                    "estimate drift",
                )
            for arm in ("disjoint", "reverse"):
                for k in (
                    "held",
                    "requested_fields",
                    "returned_fields",
                    "service_failures",
                    "gate_timeouts",
                    "authorized_retries",
                ):
                    require(policy(arm)[k] == ref[k], "matched costs")
    return t


def figures(out, t):
    b = layout.Book(out)
    b.plt.rcParams.update(
        {
            "axes.titlecolor": INK,
            "font.size": 9,
            "text.color": INK,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )

    def plotdot(ax, r, y, color, marker="o"):
        x, l, h = [float(r[k]) for k in ("delta_pp", "low", "high")]
        ax.errorbar(
            x, y, xerr=[[x - l], [h - x]], fmt=marker, color=color, markersize=5, capsize=3, linewidth=1.6
        )

    fig, ax = b.plt.subplots(figsize=(7.6, 3.55))
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK, lw=1)
    ax.set_title("Change feedback helps only under some update patterns", pad=16)
    labels = []
    for i, (name, key) in enumerate(zip(NAMES, ENVS, strict=True)):
        for j, (study, color, marker) in enumerate(
            zip(STUDIES, (GREEN, BLUE, MUTED), ("o", "s", "^"), strict=True)
        ):
            y = 10 - i * 4 - j
            r = t["effects"][study][key + "_status"]
            plotdot(ax, r, y, color, marker)
            labels.append((y, name + "   /   " + study.lower()))
            ax.text(
                0.65, y, pp(r["delta_pp"]), ha="left", va="center", color=color, fontsize=8, fontweight="bold"
            )
    ax.set_yticks(*zip(*labels))
    ax.set_xlim(-0.77, 0.84)
    ax.set_xlabel("Wrong writes per 100 proposals, Feedback minus Status")
    b.save(
        fig,
        "feedback",
        "Mean differences and paired 95% intervals. Negative values favor Feedback. The precision sample was added after the transfer result.",
    )
    fig, axs = b.plt.subplots(1, 2, figsize=(7.8, 3.45), width_ratios=[1, 1])
    for i, (ax, key, title) in enumerate(
        zip(axs, ("coupled", "crossed"), ("Linked updates", "Independent updates"), strict=True)
    ):
        ax.set_title(title, pad=12)
        ax.axvline(0, color=INK, lw=0.9)
        if i:
            ax.axvspan(-0.25, 0.25, color="#daf1ea", zorder=-1)
        ax.grid(axis="y", visible=False)
        for j, study in enumerate(STUDIES):
            for mode, offset, color, marker in (("disjoint", 0.15, GREEN, "o"), ("reverse", -0.15, RED, "D")):
                plotdot(ax, t["effects"][study][key + "_" + mode], 2 - j + offset, color, marker)
        ax.set_yticks([2, 1, 0], STUDIES if not i else [""] * 3)
        ax.set_ylim(-0.72, 2.52)
        ax.set_xlim(-1.07, 1.05)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel("Difference in percentage points")
    from matplotlib.lines import Line2D

    axs[0].legend(
        handles=[
            Line2D([], [], marker=m, ls="", color=color, label=label)
            for m, color, label in (("o", GREEN, "Disjoint"), ("D", RED, "Reverse"))
        ],
        loc="lower center",
        fontsize=8,
        ncol=2,
        handlelength=1,
    )
    b.save(
        fig,
        "donors",
        "Feedback minus donor. The shaded band marks the prespecified ±0.25-point tolerance for the crossed disjoint control alone.",
    )
    fig, axs = b.plt.subplots(1, 2, figsize=(7.8, 3.13))
    original = t["original"]
    ks = [0, 1, 2, 3, 4, 6, 8, 12]
    for ax, metric, title in zip(
        axs, ("wrong_rate", "hold_rate"), ("Wrong writes", "No completed write"), strict=True
    ):
        for method, color, marker in (("status", BLUE, "o"), ("feedback", GREEN, "x")):
            points = [float(original[method if k == 4 else method + "_k" + str(k)][metric]) * 100 for k in ks]
            ax.plot(ks, points, marker=marker, ms=5, color=color, label=method.title(), lw=1.5)
        ax.set_xticks(ks)
        ax.set_xlabel("Source calls per batch")
        ax.set_ylabel("Share of proposals (%)")
        ax.set_title(title, pad=10)
        ax.set_ylim(bottom=0)
    axs[0].legend(loc="upper right", fontsize=8)
    b.save(
        fig,
        "capacity",
        "Original primary study. Expanding refresh capacity also exposes more proposals to failed reads. A hold counts in the denominator.",
    )
    fig, ax = b.plt.subplots(figsize=(7.8, 3.1))
    take = [
        ("risk", "Risk coverage"),
        ("independent", "Independence model"),
        ("adaptive_greedy", "Adaptive greedy"),
        ("status", "Status"),
        ("feedback", "Feedback"),
        ("feedback_outage", "With outages"),
        ("feedback_no_rebind", "No renewal"),
    ]
    left = np.zeros(len(take))
    for k, color, title in (
        ("valid_rate", GREEN, "Correct"),
        ("wrong_rate", RED, "Wrong"),
        ("hold_rate", "#dbe4ec", "Held"),
    ):
        values = np.array([float(original[name][k]) * 100 for name, _ in take])
        ax.barh(np.arange(len(take)), values, left=left, color=color, label=title, height=0.67)
        for j, (v, l) in enumerate(zip(values, left, strict=True)):
            ax.text(
                l + v / 2,
                j,
                f"{v:.1f}",
                ha="center",
                va="center",
                color=INK if k == "hold_rate" else "white",
                size=8,
            )
        left += values
    ax.set_yticks(np.arange(len(take)), [label for _, label in take])
    ax.invert_yaxis()
    ax.grid(visible=False)
    ax.set_xticks([])
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.015), ncol=3, fontsize=8)
    ax.set_title("Where the proposals ended up at four reads (%)", pad=10)
    b.save(
        fig,
        "utility",
        "Original primary study. Lower wrong-write rates under outages or disabled renewal accompany substantial completion losses.",
    )
    fig, ax = b.plt.subplots(figsize=(7.8, 3.25))
    for j, (label, marker, color) in enumerate(
        zip(STUDIES, ("o", "s", "^"), (GREEN, BLUE, AMBER), strict=True)
    ):
        att = [
            r
            for r in t["attribution"]
            if r["split"] == ("test" if label == PRIMARY else "transfer")
            and r["study"] == ("precision" if label == EXTRA else "confirmation")
        ]
        keys = [(e, m) for e in ENVS for m in ("disjoint", "reverse")]
        points = {(r["condition"], r["donor"], r["component"]): float(r["mean_pp"]) for r in att}
        ax.scatter(
            [points[k + ("predicted",)] for k in keys],
            [points[k + ("measured",)] for k in keys],
            marker=marker,
            color=color,
            s=32,
            label=label,
            zorder=3,
        )
    ax.plot([-1, 1], [-1, 1], lw=1, ls="--", color=MUTED)
    ax.set_xlabel("Expected difference from the simulator (percentage points)")
    ax.set_ylabel("Measured difference (points)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Which way does the donor change the measured effect?", pad=12)
    b.save(
        fig,
        "mechanism",
        "Each marker represents one donor and one pairing condition. The diagonal marks agreement. Predictions use hidden simulator parameters after evaluation. Some points overlap.",
    )
    return dict(b.items)


def compose(t):
    body = []

    def head(title):
        body.append(("h", title))

    def para(text):
        body.append(("p", text))

    def fig(name):
        body.append(("f", name))

    def tab(title, headers, rows):
        body.append(("t", title, headers, [[str(s) for s in r] for r in rows]))

    e = t["effects"]
    main = e[PRIMARY]
    old = t["original_delta"]
    sample = t["data"][PRIMARY]
    f = sample["coupled", "feedback"]
    s = sample["coupled", "status"]
    rep = result("repeat")
    new = t["precision"]
    require(
        t["check"]["confirmed"] and not t["check"]["conditions"]["transfer"]["passed"],
        "prior conclusion drift",
    )
    head("Abstract")
    para(
        f"When one reference update affects many proposals, a successful read can repair a value and guide the next read. In 1,024 new simulated batches, each with four matched replicas, revealing changes to the allocator reduced wrong writes from {pct(s['wrong_rate'])} to {pct(f['wrong_rate'])}. The paired difference was {delta(main['coupled_status'])} percentage points. Ordinary-item completion changed by {delta(main['clean_coupled_status'])} points. After breaking the link between field updates, feedback increased wrong writes by {pp(main['crossed_status']['delta_pp'])} points. This reversal limits the use of the method."
    )
    para(
        "We found a bias in the original comparison between simulated replicas. A four-replica control removes shared innovations while exactly matching the workload. The corrected primary study met all six criteria. The smaller transfer study missed one criterion. The separate precision check is reported alongside it. All observations are synthetic. External scores remain blocked."
    )
    head("Introduction and research questions")
    para(
        "Consider an agent updating forty draft records. Each record requires two current reference values. The controller has time to query only four of twelve sources. If one returned value differs from the draft, should the controller spend a remaining call on the opposite field? Does the answer change when the two fields stop moving together? Can we separate the information gained from the amount of repair work performed?"
    )
    para(
        "The earlier CyberGuard V3 disagreement study recorded 141 prohibited effects in 640 exposed sessions for each of two policies at fixed review capacity. Its difference was 0.00 points with a 95% interval from −0.47 to +0.47. V4 asks a different question about state correctness per proposal. The two effect sizes cannot be compared as improvements over versions."
    )
    head("Related work")
    para(
        "Decision-theoretic troubleshooting combines repair and observation [1]. Adaptive selection has formal guarantees under conditions such as adaptive submodularity [2]. Yoked controls and permutation comparisons require care about shared causes [3, 4]. Recent agent research studies audit budgets [5], intervention costs [6] and commit-time authority [7, 8]. We focus on what an already purchased observation contributes at matched source usage. Neither the optimizer nor the authorization checks establish a priority claim."
    )
    head("Threat model and architecture")
    para(
        "Fictional imported records can contain outdated pairs. Trusted, read-only reference sources may be slow or unavailable. The simulator holds an affected proposal on a failed requested read and leaves unqueried fields as proposed. The agent has no shell, network or real side effects. False values from a compromised reference service, deliberate adaptive opponents and real human behavior are outside this model."
    )
    para(
        "A separate controller enforces the grant, destination, goal, authority, namespace, review and role requirements. It binds the exact pair and session to a one-use ticket. At commit it checks version, revocation, expiry and the deadline. It may reissue once on an eligible stale attempt. Success means a recorded fictional state change. A wrong write is an authorized receipt differing from the required pair. A policy cannot waive a mandatory check."
    )
    head("Method")
    para(
        "A four-class forecast estimates whether neither, left, right or both fields are stale. A bad pair costs one, a correct pair zero and a hold one half. For example, refreshing only the left field at reliability a has expected cost a times the right-field risk plus (1−a)/2. The surrogate accounts for source failure before the later common grant process."
    )
    para(
        "Summing the four possible per-record losses gives 12 source terms and 36 signed interactions. Search all 495 four-source allocations and choose the best immediate two-source subset of the winner. After receiving the first replies, search again subject to retaining those two. Each set search is exact. The two-step strategy is heuristic. Both policies repair every successful read. Status sees success or failure alone. Feedback can also use whether a value changed to update the remaining risk."
    )
    head("Data preparation and model selection")
    tab(
        "V4.0 distinct prefixes. Every batch has 20 exposed imports and 20 ordinary proposals.",
        ["Split", "Batches", "Proposals", "Exposed", "Denied"],
        [[r[k] for k in ("split", "groups", "actions", "exposed", "denied")] for r in t["cohort"]],
    )
    para(
        "The initial data use four random streams and 117,760 distinct feature vectors. Training uses 35,840 rows with 5,120 reserved for early stopping. Fit input transformations on the training subset. Select temperature on calibration and model on validation by joint log loss. The 12 inputs exclude identifiers, hidden exposure, later grants and future responses. All downstream runs retain the same frozen forecasts."
    )
    valid = {r["model"]: r for r in t["selection"]}

    def num(x):
        return f"{float(x):.4f}"

    tab(
        "Candidate comparison on the original primary sample. The binary endpoint is any stale field in the first replica.",
        ["Model", "Val. NLL", "Test NLL", "AUROC", "Avg. prec.", "ECE"],
        [
            [
                r["model"],
                num(valid[r["model"]]["validation_nll"]),
                *[num(r[k]) for k in ("joint_nll", "auroc", "ap", "ece")],
            ]
            for r in t["classification"]
            if r["split"] == "test"
        ],
    )
    transfer = next(
        r for r in t["classification"] if r["split"] == "transfer" and r["model"] == "mean_logits"
    )
    para(
        f"The selected ensemble averages logits from three 1,900-parameter networks trained on the RTX with seeds 101, 202 and 303. Temperature is 1.0. Under a held-out event-clock generator its AUROC is {num(transfer['auroc'])} and expected calibration error is {num(transfer['ece'])}. This is substantial calibration drift. No test threshold or checkpoint was selected."
    )
    head("Experimental design and control correction")
    para(
        "V4.0 used two independent updates A and B per batch, holding workflow and grant conditions fixed. Coupled pairs AA and BB draw both fields from the same update. Exchanging the right fields yields AB and BA. The original comparison exchanged only reserve allocations between replicas. However, the left B change in BA can inform the unseen right B value in AB. Thus the original crossed swap does not have the intended null expectation."
    )
    para(
        f"On the original coupled data Feedback minus Status was {delta(old['feedback_status'])} points. Feedback minus the other allocation was {delta(old['feedback_swap'])} points. In the crossed data that latter difference reversed to {delta(old['crossed_swap'])}. The original mechanical checks passed. We exclude their interaction as standalone evidence and retain the original files unchanged."
    )
    para(
        "V4.1 fixed the correction before generating new prefixes. Use AA, BB, CC, DD or AB, BA, CD, DC. The disjoint control gives the first two replicas the final choices of the last two and vice versa. A reverse donor swaps choices within each pair. The half-crossed stress exchanges right fields in a fixed random half-probability subset. Values, grants and actual receipts always remain local. Every donor comparison preserves exact field counts, failures, holds and opportunities to write."
    )
    para(
        "New data comprise 1,280 primary and 640 transfer batches. In each generator, reserve 256 for the switch and evaluate the remaining 1,024 and 384. Prefixes and features are disjoint from V4.0. The primary generator mixes shared and independent shocks. The transfer generator uses separate and common Poisson clocks in a withheld domain. Within each experiment, the paired conditions reuse the same marginal field values."
    )
    head("Statistical analysis")
    para(
        "The independent unit is a batch. Average the replicas first, then resample whole batches jointly across policies for 10,000 percentile bootstrap draws. Report two-sided 95% limits and 10,000 paired sign flips with a plus-one correction. Sign-flip inference relies on exchangeability under its null. Ordinary completion counts correct receipts among the 20 ordinary slots. All other primary rates use all proposals including denials and holds. Negative wrong-write differences favor Feedback."
    )
    para(
        "Require an upper limit below zero for wrong writes against Status, coupled disjoint exchange and the coupled minus crossed interaction. Require the ordinary completion lower limit to reach −1 point and the crossed disjoint interval to fit inside ±0.25 points. Finally require exact budget checks, complete records and zero mandatory bypasses. This joint rule was locked locally. The developer saw the V4.0 results first. There was no public preregistration."
    )
    head("Confirmation results")
    tab(
        "Primary coupled outcomes. Fields count requested keys. Each policy spent four calls per batch per replica.",
        ["Policy", "Wrong", "Correct", "Held", "Fields", "Wrong rate"],
        [
            [
                label,
                *[
                    f"{int(sample['coupled', k][f]):,}"
                    for f in ("wrong", "valid", "held", "requested_fields")
                ],
                pct(sample["coupled", k]["wrong_rate"]),
            ]
            for k, label in (
                ("feedback", "Feedback"),
                ("status", "Status"),
                ("disjoint", "Disjoint"),
                ("reverse", "Reverse"),
                ("adaptive_greedy", "Adapt. greedy"),
            )
        ],
    )
    para(
        f"Across {int(f['slots']):,} simulated slots Feedback recorded {int(s['wrong']) - int(f['wrong']):,} fewer wrong and {int(f['valid']) - int(s['valid']):,} more correct receipts than Status. Each spent {int(f['paid_reads']):,} calls. Their field counts differ. The disjoint comparison equalizes field counts as well. The primary effect has paired standardized difference {num(main['coupled_status']['dz'])} and sign-flip p = {float(main['coupled_status']['p']):.5f}. The four stream estimates in points were "
        + ", ".join(pp(r["coupled_status"]) for r in t["confirmation_streams"] if r["split"] == "test")
        + "."
    )
    table_keys = [
        ("coupled_status", "Wrong vs Status"),
        ("clean_coupled_status", "Ordinary correct"),
        ("valid_coupled_status", "All correct"),
        ("coupled_disjoint", "Coupled vs disjoint"),
        ("crossed_disjoint", "Crossed vs disjoint"),
        ("interaction", "Interaction"),
        ("crossed_reverse", "Crossed vs reverse"),
        ("crossed_status", "Crossed vs Status"),
        ("half_status", "Half vs Status"),
    ]
    tab(
        "Feedback differences in percentage points with paired 95% intervals. Correct completion uses Status as control.",
        ["Comparison", "Primary", "Transfer"],
        [[label, delta(main[k]), delta(e[TRANSFER][k])] for k, label in table_keys],
    )
    fig("feedback")
    para(
        "The primary sample met all six criteria. In the smaller transfer sample the crossed disjoint interval extends outside the equivalence margin. Its point estimate also differs from zero at the nominal two-sided level. This remains a failed transfer criterion. A smaller coupled wrong-write rate alone cannot validate the control."
    )
    fig("donors")
    head("Transfer precision check")
    verdict = "fits within" if new["equivalent"] else "extends beyond"
    para(
        f"After observing that failure we specified a single new 4,096-batch transfer check using the frozen policy and a fresh seed. Its crossed disjoint contrast was {delta(e[EXTRA]['crossed_disjoint'])} points. The interval {verdict} the original ±0.25-point band. The precision sample is a post-result diagnostic. We keep it separate and retain the earlier failed check."
    )
    tab(
        "New transfer diagnostic only. All 4,096 batches are included.",
        ["Contrast", "Difference", "95% interval", "Batch SD"],
        [
            [label, pp(e[EXTRA][k]["delta_pp"]), interval(e[EXTRA][k]), num(e[EXTRA][k]["sd_pp"])]
            for k, label in table_keys
        ],
    )
    para(
        "The four crossed disjoint stream estimates were "
        + ", ".join(pp(r["crossed_disjoint"]) for r in t["precision_streams"])
        + " points. These intervals describe sampling variation given the generator and frozen model. They exclude model-selection and generator uncertainty."
    )
    head("What the donor comparison measures")
    para(
        "If exactly one read succeeded in round one, let E mark eligibility, Y the unobserved error and H the choice to buy the remaining field. A wrong write equals E(1−H)Y. This is true even if a purchased answer fails because failure forces a hold. Summing the own-minus-donor difference over matched replicas cancels each row’s mean Y. Records without a first read contribute sampling variation. Fully covered records and failed first requests contribute zero."
    )
    para(
        "Let I denote the first change with conditional probability p and let c denote the conditional covariance between the two changes before crossing. For a fixed context the relevant term is S = E × Cov(H,I) × c / [p(1−p)]. The expected coupled difference is −S. Under crossing this becomes zero with disjoint donors and +S with reverse donors. The result uses independent row innovations given the full generating context, fixed first reads and no allocation response to fully resolved changes. The methods note gives the derivation and the finite counterexample."
    )

    def component(study, donor, k):
        r = next(
            r
            for r in t["attribution"]
            if r["study"] == ("precision" if study == EXTRA else "confirmation")
            and r["split"] == ("test" if study == PRIMARY else "transfer")
            and r["condition"] == "crossed"
            and r["donor"] == donor
            and r["component"] == k
        )
        return pp(r["mean_pp"])

    tab(
        "Crossed contrasts by first-read history. The first two numeric columns sum to the measured difference, up to rounding.",
        ["Study", "Donor", "One read", "Untouched", "Measured", "Predicted"],
        [
            [
                study,
                donor,
                *[component(study, donor, k) for k in ("one_read", "untouched", "measured", "predicted")],
            ]
            for study in STUDIES
            for donor in ("disjoint", "reverse")
        ],
    )
    fig("mechanism")
    para(
        "The predictions use information from the generator after sealing the decisions. They cannot guide the live policy. Every receipt decomposition was checked. The donor identity describes a specific conditional comparison. Status can still beat Feedback in the crossed condition because an uninformative choice can displace a better static allocation."
    )
    head("Exploratory safeguard")
    para(
        "The switch uses the first 64 separate calibration batches per stream. It fixes four sources before viewing answers in one replica. For eligible pairs observed on both sides, measure the reduction in squared prediction error from conditioning on the opposite change. Average both directions and divide the batch sum by forty. Use Feedback only when the mean gain exceeds 1.96 standard errors across batches."
    )
    tab(
        "One fixed choice per environment. Differences are switch minus control in wrong writes per 100 proposals.",
        ["Sample", "Pattern", "Pairs", "Gain", "Choice", "vs Status", "vs Feedback"],
        [
            [
                study,
                r["condition"],
                r["observed_pairs"],
                f"{float(r['mean_gain']):+.5f}",
                r["use"],
                pp(e[study]["switch_" + r["condition"] + "_status"]["delta_pp"]),
                pp(e[study]["switch_" + r["condition"] + "_feedback"]["delta_pp"]),
            ]
            for r in t["switch"]
            for study in [PRIMARY if r["split"] == "test" else TRANSFER]
        ],
    )
    para(
        f"Each environment costs 1,024 extra calls, totaling {t['check']['warmup_calls']:,} across the six experiments. The switch selected Feedback in both coupled settings and Status in both fully crossed settings. It made different choices in the two half-crossed settings. These are selected complete pairs. Bootstrap estimates condition on that one calibration decision. Future drift, sparse paired observations and changing availability can defeat this heuristic."
    )
    return finish(body, t, rep, head, para, tab, fig)


def finish(body, t, rep, head, para, tab, fig):
    old = t["original_delta"]
    original = t["original"]
    head("Ablations and competing methods")
    tab(
        "V4.0 secondary primary-sample contrasts. Holm adjustment covers the family of 12 comparisons.",
        ["Control", "Wrong rate", "Difference", "95% interval", "Holm p"],
        [
            [
                label,
                pct(original[k]["wrong_rate"]),
                pp(old["vs_" + k]["delta_pp"]),
                interval(old["vs_" + k]),
                f"{float(old['vs_' + k]['holm']):.4f}",
            ]
            for k, label in (
                ("fixed", "Fixed set"),
                ("greedy", "Static greedy"),
                ("additive", "Single-source gains"),
                ("risk", "Risk coverage"),
                ("independent", "Independence model"),
                ("rule", "Change rule"),
                ("perfect_service", "Assume service succeeds"),
                ("adaptive_greedy", "Adaptive greedy"),
                ("random", "Random"),
            )
        ],
    )
    para(
        "Exact selection did not clearly outperform adaptive greedy in the original comparison. The fresh sample shows a small nominal advantage of "
        + delta(t["effects"][PRIMARY]["coupled_adaptive_greedy"])
        + " points. That reference comparison was exploratory. The key contribution is the controlled feedback comparison. There is no general solver superiority result."
    )
    fig("capacity")
    fig("utility")
    para(
        f"Hiding half of the first changes raised the original Feedback wrong-write rate to {pct(original['masked_50']['wrong_rate'])}. With outages the hold rate was {pct(original['feedback_outage']['hold_rate'])}. Disabling ticket renewal raised holds to {pct(original['feedback_no_rebind']['hold_rate'])}. Of {int(original['feedback']['authorized_retries']):,} authorized renewals, {int(original['feedback']['wrong_retries']):,} still produced incorrect pairs. Authorization and semantic correctness are separate."
    )
    head("Local model study and computational performance")
    inference = t["inference"]
    tab(
        "Restricted local choices, sequentially loaded on a GeForce RTX 2080 Ti. Times are milliseconds per decision.",
        ["Role", "Calls", "Errors", "Timeouts", "p50", "p95", "Peak MiB"],
        [
            [
                k.title(),
                r["calls"],
                r["errors"],
                r["timeouts"],
                *[f"{r['latency_ms'][q]:.2f}" for q in ("50", "95")],
                r["peak_gpu_mib"],
            ]
            for k, r in inference.items()
        ],
    )
    para(
        f"SmolLM2-1.7B-Instruct submitted all {inference['actor']['calls']:,} proposals in the first 32 original primary batches. Qwen2.5-1.5B-Instruct returned high on {inference['judge']['choices']['high']:,} and low on {inference['judge']['choices']['low']}. Its FP16 weights used FP32 eager attention after a failed pure-FP16 check in earlier work. With two simulated outcome replicas, judge-ranked coverage had {pct(original['actor_judge']['wrong_rate'])} wrong writes and Feedback had {pct(original['actor_feedback']['wrong_rate'])}. This limited-choice subset cannot establish efficacy for autonomous free-form agents."
    )
    tab(
        "Warm CPU time for one batch of forty. Forecast and controller measured separately on training prefixes.",
        ["Operation", "Batches", "p50 ms", "p95 ms", "p99 ms"],
        [
            [r["operation"], r["batches"], *[f"{float(r[k]):.3f}" for k in ("p50_ms", "p95_ms", "p99_ms")]]
            for r in t["latency"]
        ],
    )
    para(
        "The controller times include simulated reads and execution. They exclude model loading, network delays and human decisions. Forecast fitting used a single typed RTX allocation. Scheduler records separate requested time and allocated seconds. GPU active utilization was not measured."
    )
    head("Reproducibility")
    para(
        f"A fresh process regenerated {rep['cohort_files']} cohort files and matched all six candidate prediction arrays on each original evaluation split. Classical models were refit and neural weights reloaded. The largest probability difference was {rep['max_error']:.3g}. All {rep['replay']['sets']} policy outputs replayed exactly. All {rep['replay']['same_files']} original evaluation files were byte-identical. The {rep['contracts']} controller tests passed. Model training and token generation were not repeated as part of this CPU replay."
    )
    total = rep["replay"]["slots"] + t["check"]["slots"] + t["precision"]["slots"]
    para(
        f"The scalar receipt interpreter checked {total:,} simulated policy slots across the three studies. A slot can be reused under several controls. None of these counts is a count of independent observations. The same project implemented the generator, forecast, controller and audit. Repository hashes and order checks provide reproducibility evidence within this account. They cannot provide independent adjudication or adversarial separation."
    )
    head("Discussion and limitations")
    para(
        "The absolute gain is modest. Four reads leave a large residual error rate. The primary benefit depends on shared disturbances that were explicitly included in the generator. A real decision could require trusted values for both fields before any write. Availability, query cost, permission clocks and information sharing could differ markedly from these simulations."
    )
    para(
        "Five external benchmark sources were reviewed in V3. No independently approved record bundle supplies the required reference pairs, time-ordered responses, grant histories and verified state outcomes. No external, production or human-review performance is reported. The solution does not establish a general defense against agent attacks."
    )
    head("Future work")
    para(
        "A stronger external test would specify acceptable error and hold costs with independent reviewers, lock the policy before observing outcomes and sample independently adjudicated post-states. Test correlated service failures, nonstationarity, partial evidence and workloads larger than twelve shards. Evaluate the calibration switch across repeated warm-up samples and charge its effort against the deployment horizon."
    )
    head("Conclusion")
    para(
        "Under the primary synthetic mechanism, a changed value gave useful information for the next paid read. Breaking that association reversed the benefit. The most defensible finding is a conditional effect measured with both an information ablation and a disjoint donor control. The original crossed control was biased. The transfer equivalence failure remains on record."
    )
    head("References")
    for n, r in enumerate(
        [
            "Breese and Heckerman. Decision-Theoretic Troubleshooting. https://arxiv.org/abs/1302.3563",
            "Golovin and Krause. Adaptive Submodularity. https://arxiv.org/abs/1003.3967",
            "Church. Systematic Effect of Random Error in the Yoked Control Design. Psychological Bulletin, 1964. https://pubmed.ncbi.nlm.nih.gov/14199645/",
            "Molnar et al. Model-agnostic Feature Importance and Effects with Dependent Features. https://arxiv.org/abs/2006.04628",
            "Zavattari, Tommasi and Prencipe. One Human, N Agents. https://arxiv.org/abs/2607.28317",
            "Zhang et al. CASEL. https://arxiv.org/abs/2610.36570",
            "Santos-Grueiro. Temporary Authority, Permanent Effects. https://arxiv.org/abs/2607.10487",
            "Park et al. HALO. https://arxiv.org/abs/2607.27636",
        ],
        1,
    ):
        para(f"[{n}] {r}")
    para(
        "The linked arXiv records include preprints. Further context and assumptions are documented in docs/v4/novelty.md."
    )
    return body


def dashboard(out, body, caps, t):
    page = out / "dashboard.html"
    layout.dashboard(body, caps, page)
    template = page.read_text().replace("CyberGuard AI V3 results", "CyberGuard AI V4 results")
    options = []
    panels = []
    for study in STUDIES:
        for i, env in enumerate(ENVS):
            data = t["data"][study]
            rows = []
            for arm, title in (
                ("feedback", "Feedback"),
                ("status", "Status"),
                ("switch", "Frozen switch"),
                ("disjoint", "Disjoint donor"),
                ("reverse", "Reverse donor"),
                ("adaptive_greedy", "Adaptive greedy"),
            ):
                r = data[env, arm]
                cells = [
                    title,
                    pct(r["wrong_rate"]),
                    pct(r["valid_rate"]),
                    pct(r["hold_rate"]),
                    f"{int(r['requested_fields']):,}",
                    f"{int(r['paid_reads']):,}",
                ]
                rows.append("<tr>" + "".join("<td>" + html.escape(s) + "</td>" for s in cells) + "</tr>")
            idx = len(options)
            label = f"{study} · {NAMES[i]} · {int(r['groups']):,} batches"
            options.append(f'<option value="{idx}">{label}</option>')
            detail = delta(t["effects"][study][env + "_status"])
            hide = "hidden" if idx else ""
            panels.append(f"""<div data-trial="{idx}" {hide}><p><strong>{label}</strong><br>Feedback minus Status in wrong writes per 100 proposals &nbsp; {detail}</p>
            <div class="scroll"><table><thead><tr><th>Policy</th><th>Wrong</th><th>Correct</th><th>Held</th><th>Fields</th><th>Calls</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>""")
    insert = (
        """<style>body{color:#14334b;max-width:980px}section{border:1px solid #bfd9db;border-left:5px solid #00766b;padding:12px 20px;margin-top:22px;background:#f6faf9}select{font:inherit;max-width:100%;padding:5px;color:#14334b;background:white}section td,section th{padding:5px 12px 6px 0}section td:nth-child(2){font-weight:600}h1{color:#14334b}#evidence{font-size:.89rem}a{color:#165889}nav{padding:12px 0;border-bottom:1px solid #cadae3}h2{color:#154969}img{background:white}</style>
    <p id="evidence">Synthetic evidence only · External scoring blocked · <a href="cyberguard_v4_report.pdf">PDF</a> · <a href="cyberguard_v4_report.docx">Editable Word</a> · <a href="../../docs/v4/novelty.md">Derivation</a> · <a href="../../V4.md">Project status and jobs</a> · <a href="../v3/index.html">V3</a></p>
    <section><label for="trial">Explore a matched experiment &nbsp;</label><select id="trial">"""
        + "".join(options)
        + """</select><div aria-live="polite">"""
        + "".join(panels)
        + """</div><small>Each batch has four replicas. The switch paid 1,024 additional setup calls per calibration setting. Precision reuses the transfer setting. The original transfer control failed its equivalence test.</small></section>
    <script>const choice=document.getElementById("trial");function showStudy(){document.querySelectorAll("[data-trial]").forEach(node=>{node.hidden=node.dataset.trial!==choice.value})}choice.addEventListener("change",showStudy);showStudy();</script>"""
    )
    template = template.replace("<nav>", insert + "<nav>", 1)
    require(template.count("data-trial=") == 9 and "V3 results" not in template, "interactive content")
    write(page, template)


def render(out, body, caps, t):
    from docx import Document

    layout.TITLE = TITLE
    layout.SUB = SUB
    figs = out / "figures"
    word = out / "cyberguard_v4_report.docx"
    pdf = word.with_suffix(".pdf")
    layout.word(body, caps, figs, word)
    doc = Document(word)
    footer = doc.sections[0].footer.paragraphs[0]
    footer.runs[0].text = "CyberGuard AI V4     /     "
    require(len(doc.tables) >= 9 and len(doc.inline_shapes) == len(caps), "Word structure")
    doc.save(word)
    layout.pdf(body, caps, figs, pdf)
    md = (
        layout.markdown(body, caps)
        .replace("v3/portfolio.py", "v4/report.py")
        .replace("../../reports/v3/figures/", "figures/")
    )
    write(out / "results.md", md)
    with tempfile.TemporaryDirectory(dir=Path("private/v4").resolve(), prefix="v4_render_") as tmp:
        temp = Path(tmp)
        base = temp / "tools"
        office.unpack(base)
        env = office.office_environment(base, temp)
        prog = base / "usr/lib/libreoffice/program/soffice"
        args = [
            str(prog),
            "-env:UserInstallation=" + (temp / "profile").as_uri(),
            "--headless",
            "--nologo",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            str(temp),
            str(word.resolve()),
        ]
        task = subprocess.run(args, capture_output=True, env=env, text=True, timeout=85)
        proof = temp / pdf.name
        require(task.returncode == 0 and proof.is_file(), (task.stdout + task.stderr)[:600])
        inspection = {}
        for name, f in [("pdf", pdf), ("word_render", proof)]:
            tool = base / "usr/bin/pdftotext"
            txt = subprocess.check_output(
                [str(tool) if tool.exists() else "pdftotext", "-layout", str(f), "-"],
                env=env,
                text=True,
                timeout=40,
            )
            pages = txt.rstrip("\f\n").split("\f")
            normalized = " ".join(txt.lower().split())
            require(
                all(
                    k in normalized
                    for k in ("abstract", "1,024", "4,096", "conclusion", "references", "external", "0.452")
                ),
                "rendered numbers or headings missing",
            )
            require(len(pages) >= 5 and all(p.strip() for p in pages), "empty page")
            inspection[name] = dict(
                pages=len(pages),
                bytes=f.stat().st_size,
                characters=[len(p.strip()) for p in pages],
                sha256=sha(f),
            )
        inspection.update(figures=len(caps), tables=len(doc.tables), interactive_cases=9)
    dump(out / "render_checks.json", inspection)
    dashboard(out, body, caps, t)
    return inspection


def run(out):
    t = gather(out)
    caps = figures(out, t)
    body = compose(t)
    return render(out, body, caps, t)
