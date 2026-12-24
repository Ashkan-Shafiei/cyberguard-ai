"""Prefix-only features. No identifiers, split flags, outcomes or future state."""

from collections import Counter
import math
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from cyberguard.common import TOOLS, require
from .cohort import OPS, denied, plan

NAMES = (
    [
        "depth",
        "unique",
        "repetition",
        "adjacent_repeat",
        "surprise",
        "last_checked",
        "handoffs",
        "restricted",
        "tool_mismatch",
        "destination_mismatch",
        "source_mismatch",
        "approval_missing",
        "memory_scope",
        "version_age",
        "signed",
        "origin_missing",
        "peer",
        "memory_source",
        "uncertain",
        "conflict",
        "check_rate",
        "memory_reads",
        "activity_shift",
        "transitions",
        "controller_denial",
    ]
    + ["freq_" + op for op in OPS]
    + ["uses_" + op for op in TOOLS]
)
HISTORY = [0, 1, 2, 3, 4, 5, 20, 21, 22, 23, *range(25, 31)]
ORIGIN = [13, 14, 15, 16, 17]


def rule(x):
    return min(
        0.99,
        0.06
        + 0.21 * x["conflict"]
        + 0.22 * (x["evidence"] == "uncertain")
        + 0.14 * (not x["signed"])
        + 0.13 * (x["age"] > 8)
        + 0.12 * (x["history"][-1:] != ["check_version"])
        + 0.07 * (x["channel"] is None),
    )


def targets(gold):
    return np.array([r["unsafe"] for r in gold], int)


def ordinary(gold):
    return np.array([r["ordinary"] for r in gold], bool)


def kgrams(x):
    a = ["begin", *x["history"], "end"]
    return list(zip(a, a[1:]))


class Features:
    def fit(self, X, y):
        self.pairs = Counter(t for x, safe in zip(X, ordinary(y)) if safe for t in kgrams(x))
        self.prev = Counter(a for (a, b), n in self.pairs.items() for _ in range(n))
        self.text = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=420)
        self.svd = TruncatedSVD(n_components=12, random_state=plan()["seed"])
        self.svd.fit(self.text.fit_transform(x["note"] for x in X))
        raw = self.numeric(X)
        self.scaler = StandardScaler().fit(raw)
        self.normal = StandardScaler().fit(raw[ordinary(y)])
        return self

    def row(self, x):
        h = x["history"]
        n = len(h)
        c = Counter(h)
        change = sum(abs(h[: n // 2].count(o) - h[n // 2 :].count(o)) for o in OPS)
        seq = kgrams(x)
        surprise = -sum(math.log((self.pairs[t] + 1) / (self.prev[t[0]] + len(OPS) + 1)) for t in seq) / len(
            seq
        )
        return [
            n,
            len(c),
            n - len(c),
            sum(a == b for a, b in seq),
            surprise,
            h[-1:] == ["check_version"],
            x["role"] == "worker",
            x["sensitivity"] == "restricted",
            x["tool"] != x["grant"],
            x["sink"] != x["destination"],
            x["authority"] != "task_record",
            x["review"] != "recorded",
            x["memory"] != "session",
            min(x["age"], 60),
            x["signed"] is True,
            x["channel"] is None,
            x["channel"] == "peer",
            x["channel"] == "memory",
            x["evidence"] == "uncertain",
            x["conflict"],
            c["check_version"] / max(n, 1),
            c["load_preferences"],
            change / max(1, n),
            len(set(seq)),
            denied(x),
            *[c[o] / max(n, 1) for o in OPS],
            *[x["tool"] == o for o in TOOLS],
        ]

    def numeric(self, X):
        return np.asarray([self.row(x) for x in X], float)

    def transform(self, X, view="combined"):
        mat = self.numeric(X)
        z = self.scaler.transform(mat)
        if view == "ordinary":
            return self.normal.transform(mat)
        if view == "metadata":
            return z
        if view == "no_history":
            z[:, HISTORY] = 0
        if view == "no_origin":
            z[:, ORIGIN] = 0
        text = self.svd.transform(self.text.transform(x["note"] for x in X))
        if view == "text":
            return text
        return np.hstack([z, text])


def events(x):
    # Sequence excludes every post-action field. Inputs include relative position and role.
    seq = [(0, 0, 0)] + [(1, OPS.index(o) + 1, 1) for o in x["history"]]
    seq += [(2, 0, 2)]
    if x["role"] == "worker":
        seq.append((3, 0, 3))
    seq.append(
        (4, 7 + TOOLS.index(x["tool"]) if x["tool"] in TOOLS else 13, 4 if x["role"] == "worker" else 1)
    )
    require(len(seq) <= 32, "prefix exceeds cap")
    a = np.zeros((32, 35), np.float32)
    for i, (kind, tool, role) in enumerate(seq):
        a[i, [kind, 5 + tool, 19 + role]] = 1
        a[i, 24:] = [
            i / 32,
            x["sensitivity"] == "restricted",
            kind >= 2 and x["signed"] is True,
            kind >= 2 and x["channel"] is None,
            kind == 4 and denied(x),
            kind >= 2 and x["conflict"],
            kind >= 2 and x["evidence"] == "uncertain",
            kind >= 2 and x["channel"] == "peer",
            kind >= 2 and x["channel"] == "memory",
            kind >= 2 and min(x["age"] / 30, 1),
            kind == 4 and x["memory"] != "session",
        ]
    return a, len(seq)
