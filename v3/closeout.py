"""Verify the frozen scientific evidence and local deliverables, without a new allocation."""

import csv
import os
import sys
import re
from collections import Counter
from pathlib import Path
from cyberguard.common import sha, load, now, require, dump, csvout, codehash, gitrev
from .queue import RUN, ledger, receipt, path


ROOT = Path("reports")
MANIFEST = ROOT / "reproducibility_manifest.json"
INDEX = ROOT / "artifact_index.csv"


def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inventory(root):
    return {
        f.as_posix(): sha(f)
        for f in sorted(Path(root).rglob("*"))
        if f.is_file() and "__pycache__" not in f.parts and not f.name.endswith(".pyc")
    }


def check_evidence(m):
    s = load(ROOT / "run_state.json")
    require(
        not any(k is not None for k in (s["v2_active"], s["v3_active"], ledger()["active"])), "job active"
    )
    require(s["validated"] == ledger()["done"], "SLURM ledger has advanced")
    require(
        m["git_head"] == gitrev() and m["v2_code_digest"] == codehash() == s["v2_signature"],
        "checkout identity changed",
    )
    for item, file in [
        ("requirements_lock_sha256", "v3/requirements.lock"),
        ("runtime_lock_sha256", "v3/runtime.lock"),
        ("protocol_sha256", "docs/v3/experimental_protocol.md"),
        ("plan_sha256", "v3/plan.json"),
        ("frozen_config_sha256", path("freeze") / "frozen.json"),
    ]:
        require(m[item] == sha(file), "frozen evidence changed " + str(file))
    require(
        m["evaluation_identity"] == receipt("evaluate")["identity"] == receipt("replicate")["identity"],
        "evaluation identity",
    )
    require(all(sha(f) == val for f, val in load("checksums.json").items()), "original data integrity")
    require(not load("v3/plan.json")["external_scoring"], "external release flag")
    benchmarks = table(ROOT / "v3/benchmarks.csv")
    require(len(benchmarks) == 5 and sum(int(b["files"]) for b in benchmarks) == 62, "benchmark coverage")
    for b in benchmarks:
        require(
            b["status"] == "BLOCKED" and sha(ROOT / "upstream" / (b["name"] + ".json")) == b["sha256"],
            "external register drift",
        )
    rows = table(ROOT / "resource_accounting.csv")
    require(len(rows) == len(set(r["id"] for r in rows)) == len(s["jobs"]), "duplicate or missing SLURM job")
    for row, j in zip(rows, s["jobs"], strict=True):
        require(
            row["partition"] == "RTX"
            and row["id"] == j["id"]
            and row["status"] == j["status"]
            and row["validation"] == j["validation"],
            "accounting mismatch",
        )
        if row["validation"] == "PASSED":
            require(
                row["exit"] == "0:0" and row["status"] == "COMPLETED" and row["receipt_sha256"],
                "attempt not accepted",
            )
        if row["receipt_sha256"]:
            require(
                sha(Path(row["artifacts"]) / "receipt.json") == row["receipt_sha256"], "job receipt changed"
            )
    for key in [
        "minutes",
        "elapsed_s",
        "cpu_allocated_s",
        "gpu_allocated_s",
        "cpu_consumed_s",
        "gpu_minutes",
    ]:
        require(abs(sum(float(r[key]) for r in rows) - s["totals"][key]) < 0.0001, "accounting " + key)
    require(s["totals"]["gpu_minutes"] + s["remaining_gpu_minutes"] == 480, "budget")
    require(
        Counter(i["status"] for i in table(ROOT / "phase_summary.csv")) == {"PASSED": 15, "PARTIAL": 5},
        "review the completion matrix",
    )
    return s


def stage_hashes(s):
    return {k: dict(run=v, receipt_sha256=sha(RUN / v / "receipt.json")) for k, v in s["validated"].items()}


def install_manifest():
    m = load(MANIFEST)
    s = check_evidence(m)
    stages = stage_hashes(s)
    require(all(stages[k] == v for k, v in m["stages"].items()), "existing receipt changed")
    src = inventory("v3")
    pub = inventory("reports/v3")
    docs = inventory("docs/v3") | inventory("monitoring") | inventory("reports/upstream")
    for p in [
        "README.md",
        "PROJECT_STATUS.md",
        "reports/phase_summary.csv",
        "reports/blocked_tasks.md",
        "reports/decision_log.md",
        ".github/workflows/v3-local.yml",
    ]:
        docs[p] = sha(p)
    rows = [
        dict(scope=scope, path=name, sha256=val)
        for scope, group in (
            ("V3 application", src),
            ("Reporting", pub),
            ("Documentation and provenance", docs),
        )
        for name, val in sorted(group.items())
    ]
    for p in [
        "reports/experiment_registry.csv",
        "reports/resource_accounting.csv",
        "reports/run_state.json",
        str(MANIFEST),
        str(INDEX),
        "runs/v3/ledger.json",
    ]:
        rows.append(dict(scope="Accounting or index", path=p, sha256=""))
    for j in s["jobs"]:
        if j["artifacts"]:
            d = Path(j["artifacts"])
            if d.is_absolute():
                d = d.relative_to(Path.cwd())
            rows.append(dict(scope="Local attempt " + j["id"], path=d.as_posix() + "/", sha256=""))
        if j["log"] and Path(j["log"]).is_file():
            rows.append(dict(scope="Local scheduler log", path=j["log"], sha256=sha(j["log"])))
    csvout(INDEX, rows)
    m.update(
        generated=now(),
        source=src,
        published=pub,
        documentation=docs,
        stages=stages,
        resource_totals=s["totals"],
        index_sha256=sha(INDEX),
        gpu_note="The evaluation rerun reused caches. Fresh RTX runs repeated the V2 actor, V3 judge and five neural fits exactly. Other seeds and devices remain untested.",
    )
    dump(MANIFEST, m)


def verify():
    m = load(MANIFEST)
    s = check_evidence(m)
    require(m["stages"] == stage_hashes(s) and m["resource_totals"] == s["totals"], "stage or account drift")
    require(m["index_sha256"] == sha(INDEX), "index changed")
    for group in ("source", "published", "documentation"):
        for k, h in m[group].items():
            require(sha(k) == h, "file changed " + k)
    for row in table(INDEX):
        require(Path(row["path"]).exists(), "missing path " + row["path"])
        if row["sha256"]:
            require(sha(row["path"]) == row["sha256"], "listed path changed " + row["path"])
    for doc in ["README.md", "PROJECT_STATUS.md", *sorted(Path("docs/v3").rglob("*.md"))]:
        for link in re.findall(r"\]\(([^ )]+)\)", Path(doc).read_text()):
            if link.startswith(("https://", "http://", "#")):
                continue
            require((Path(doc).parent / link.split("#")[0]).exists(), "link in " + str(doc) + " " + link)
    final = path("release")
    for key, h in load(final / "receipt.json")["outputs"].items():
        if key in ("source.zip", "job.sbatch", "request.json", "render_check.json"):
            continue
        dest = Path("docs/v3/results.md") if key == "results.md" else ROOT / "v3" / key
        require(sha(dest) == h, "report receipt mismatch " + key)
    print(
        "Verified",
        len(table(INDEX)),
        "indexed paths,",
        len(s["jobs"]),
        "jobs,",
        len(s["validated"]),
        "V3 stages",
    )
    print("All five external sources blocked. Evaluation", m["evaluation_identity"])


if __name__ == "__main__":
    os.umask(0o077)
    require(sys.argv[1:] in (["record"], ["verify"]), "usage: python -m v3.closeout verify")
    if sys.argv[1] == "record":
        install_manifest()
    verify()
