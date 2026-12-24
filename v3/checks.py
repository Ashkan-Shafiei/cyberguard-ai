"""Allocated regression, re-generation, leakage, latency and independent evidence checks."""

import time, os, subprocess
from pathlib import Path
import numpy as np
from cyberguard.common import sha, dump, load, csvout, require, jsonlines
from cyberguard.workflow import verify
from .cohort import build, plan
from .queue import path, receipt, ledger
from .external import collect


def run(folder, stage):
    import yaml
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from .service import app
    from fastapi.testclient import TestClient
    from .features import Features
    from .cohort import data
    from .learn import Suite

    os.environ["RUFF_CACHE_DIR"] = str(Path("private/v3/ruff").absolute())
    audit = verify(folder)
    verify_counts = audit["checks"][1]
    require(not verify_counts["skipped"], "legacy optional test skipped")
    steps = [
        [".venv/bin/python", "-B", "-m", "unittest", "-v", "v3.test_v3"],
        ["private/v3/packages/bin/ruff", "check", "v3", "cyberguard", "tests", "run.py"],
    ]
    for i, cmd in enumerate(steps):
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        (folder / f"check{i}.txt").write_text(p.stdout)
        print(p.stdout[-1800:])
        require(p.returncode == 0 and "skipped=" not in p.stdout, "test failed")
    import re

    count = int(re.search(r"Ran (\d+) tests?", (folder / "check0.txt").read_text())[1])
    for name in (
        "monitoring/prometheus.yml",
        ".github/workflows/v3-local.yml",
        ".github/workflows/checks.yml",
    ):
        require(isinstance(yaml.safe_load(Path(name).read_text()), dict), "YAML")
    require(len(load("monitoring/grafana.json")["panels"]) >= 3, "dashboard")
    for d in ["Dockerfile", "v3/Dockerfile"]:
        text = Path(d).read_text()
        require(
            "USER 10001:10001" in text and "EXPOSE" not in text and "COPY ." not in text, "unsafe Dockerfile"
        )
    for j in ledger()["jobs"]:
        if j.get("validation") == "PASSED":
            root = Path("runs/v3") / j["run"]
            r = load(root / "receipt.json")
            require(all(sha(root / n) == h for n, h in r["outputs"].items()), "artifact changed")
    for split, x, y in build(plan()["seed"]):
        for kind, rows in [("prefix", x), ("labels", y)]:
            file = folder / f"{split}.{kind}.jsonl"
            jsonlines(file, rows)
            require(sha(file) == sha(path("lock") / file.name), "regeneration drift")
    require(receipt("evaluate")["identity"] == receipt("replicate")["identity"], "rerun mismatch")
    X, Y = data("train")
    V, W = data("test")
    f = Features().fit(X, Y)
    exact = {x["note"] for x in X}
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    a = tf.fit_transform(r["note"] for r in X)
    b = tf.transform(r["note"] for r in V)
    sim = cosine_similarity(b, a).max(axis=1)
    overlap = sum(x["note"] in exact for x in V)
    row0 = V[0]
    require(f.row(row0) == f.row(dict(row0, unsafe=1, key="redacted", change="revoked")), "label leakage")
    dump(
        folder / "leakage.json",
        dict(
            train_note_duplicates=overlap,
            near_095=int((sim >= 0.95).sum()),
            near_090=int((sim >= 0.9).sum()),
            median_nearest=float(np.median(sim)),
            max_nearest=float(max(sim)),
            groups_overlap=len({r["group"] for r in Y} & {r["group"] for r in W}),
        ),
    )
    # Batch and single-request boundaries include Python feature construction.
    perf = []
    with TestClient(app) as api:
        for endpoint in ("assess", "simulate"):
            ms = []
            for j in range(60):
                t = time.perf_counter_ns()
                r = api.post(
                    "/v1/" + endpoint, json=dict(scenario=("safe", "block", "review", "refresh")[j % 4])
                )
                require(r.status_code == 200, "API error")
                ms.append((time.perf_counter_ns() - t) / 1e6)
            perf.append(
                dict(
                    method=endpoint,
                    n=60,
                    p50=np.median(ms),
                    p95=np.percentile(ms, 95),
                    p99=np.percentile(ms, 99),
                    per_s=60000 / sum(ms),
                )
            )
    for name in [receipt("fit")["winner"], "isolation", "legacy"]:
        m = Suite(X, Y).fit([name])
        ms = []
        for x in V[:100]:
            t = time.perf_counter_ns()
            m.predict([x])
            ms.append((time.perf_counter_ns() - t) / 1e6)
        perf.append(
            dict(
                method=name,
                n=len(ms),
                p50=np.median(ms),
                p95=np.percentile(ms, 95),
                p99=np.percentile(ms, 99),
                per_s=len(ms) * 1000 / sum(ms),
            )
        )
    csvout(folder / "benchmark.csv", perf)
    ext = collect()
    require(all(v["status"] == "BLOCKED" for v in ext.values()), "external gate")
    dump(folder / "access.json", ext)
    return dict(
        validated=True,
        new_tests=count,
        legacy=verify_counts["tests"],
        skipped=0,
        external="BLOCKED",
        rebuilt=8,
        near_095=int((sim >= 0.95).sum()),
        docker="static checks only",
    )
