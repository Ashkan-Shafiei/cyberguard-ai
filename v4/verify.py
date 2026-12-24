"""Install accepted copies and audit the complete local V4 release without new jobs."""

import csv
import os
import re
import sys
import shutil
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
from cyberguard.common import sha, dump, load, csvout, require, gitrev, write
from v3.closeout import verify as legacy, inventory
from . import pipeline as q
from .finish import registered

PUB = q.PUB
MANIFEST = PUB / "manifest.json"
INDEX = PUB / "artifact_index.csv"
STATUS = Path("V4.md")
COLD = ("training_replay.csv", "inference_replay.csv", "refit_predictions.csv", "cold_replay.json")


def read(f):
    with Path(f).open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def evidence():
    legacy()
    s = q.state()
    version = load(PUB / "state.json")
    require(version["active"] is None and s["active"] is None, "active allocation")
    require(
        not q.plan()["external_scoring"] and not load("v3/plan.json")["external_scoring"],
        "unexpected external release",
    )
    require(version["verified"] == s["done"] and set(q.PLAN) == set(s["done"]), "incomplete workflow")
    jobs = read(PUB / "all_jobs.csv")
    require(
        len(jobs) == len(set(j["id"] for j in jobs)) == len(q.history()["jobs"]) + len(s["jobs"]),
        "unmatched jobs",
    )
    totals = version["totals_including_v3"]
    for k in (
        "elapsed_s",
        "cpu_allocated_s",
        "gpu_allocated_s",
        "queue_s",
        "cpu_consumed_s",
        "minutes",
        "gpu_minutes",
    ):
        require(abs(sum(float(j[k] or 0) for j in jobs) - totals[k]) < 1e-4, "resource mismatch " + k)
    require(
        totals["cpu_requested_minutes"] == 2 * totals["minutes"]
        and totals["gpu_minutes"] + version["remaining_gpu_minutes"] == q.plan()["ceiling"]
        and version["remaining_gpu_minutes"] >= 0,
        "budget",
    )
    for j in jobs:
        require(j["partition"] == "RTX" and int(j["minutes"]) <= 120, "allocation")
        if int(j["gpu_minutes"]):
            require(
                "gres/gpu:2080_ti=1" in j["request"] and int(j["minutes"]) == int(j["gpu_minutes"]),
                "untyped GPU",
            )
    registry = {r["id"]: r for r in jobs}
    prev = "108773"
    for stage in q.PLAN:
        j = next(j for j in s["jobs"] if j["run"] == s["done"][stage])
        r = registry[j["id"]]
        require(j["config"] == q.fingerprint(stage), "frozen source drift " + stage)
        require(
            j["status"] == r["status"] == "COMPLETED"
            and j["validation"] == r["validation"] == "PASSED"
            and r["exit"] == "0:0"
            and prev == r["dependency"] == j["dependency"],
            "unvalidated dependency",
        )
        require(
            j["receipt"] == r["receipt_sha256"] and all(sha(f) == h for f, h in j["inputs"].items()),
            "inputs or receipt changed",
        )
        q.validate(j, True)
        prev = j["id"]
    from .report import PINNED as report_files
    from .replication import PINNED as repeat_files

    for f, h in (report_files | repeat_files).items():
        require(sha(f) == h, "supplement changed " + f)
    return jobs, totals


def copies():
    folder = q.path("report")
    require(q.result("report")["release_sha256"] == sha(folder / "release.json"), "release list changed")
    sources = {name: folder / "release" / name for name in load(folder / "release.json")}
    sources.update({f: q.path("cold") / f for f in COLD})
    return sources


def status(jobs, totals):
    counts = Counter(r["status"] for r in jobs)
    cold = q.result("cold")
    actor, judge = cold["inference"]
    report = q.result("report")
    replay = q.result("repeat")
    cases = sum([report["precision"]["slots"], replay["confirmation"]["slots"], replay["replay"]["slots"]])
    fields = dict(
        totals,
        head=gitrev(),
        attempts=len(jobs),
        complete=counts["COMPLETED"],
        failed=counts["FAILED"],
        cancelled=counts["CANCELLED"],
        remaining=q.plan()["ceiling"] - totals["gpu_minutes"],
        checked=cases,
        actor=actor["matches"],
        judge=judge["matches"],
        weights=cold["weights_identical"],
        losses=cold["training_loss_identical"],
        predictions=cold["predictions_identical"],
        outputs=cold["choices_identical"],
        pdf=report["render"]["pdf"]["pages"],
        word=report["render"]["word_render"]["pages"],
    )

    require(
        cold["external"] == "BLOCKED"
        and report["external"] == "BLOCKED"
        and replay["confirmation"]["external"] == "BLOCKED",
        "blocked branch",
    )
    compared = {
        "model choices": cold["choices_identical"],
        "parameter tensors": cold["weights_identical"],
        "loss histories": cold["training_loss_identical"],
        "neural predictions": cold["predictions_identical"],
    }
    changed = [name for name, exact in compared.items() if not exact]
    fields["matching"] = (
        "All choice arrays, parameter tensors, training loss histories and neural predictions matched exactly."
        if not changed
        else "Differences occurred in " + ", ".join(changed) + "."
    )
    classes = {r["model"]: r for r in read(PUB / "classification.csv") if r["split"] == "test"}
    labels = {"logistic": "Logistic", "boost": "Histogram boosting", "mean_logits": "Mean logits"}
    modelrows = []
    for r in read(PUB / "selection.csv"):
        key = r["model"]
        label = labels.get(key, key.replace("net_", "MLP seed "))
        item = classes[key]
        modelrows.append(
            f"| {label} | {float(r['validation_nll']):.4f} | {float(item['joint_nll']):.4f} | {float(item['auroc']):.4f} |"
        )
    fields["models"] = "\n".join(modelrows)

    def cell(r):
        point, lo, hi = [float(r[k]) for k in ("delta_pp", "low", "high")]
        return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "−")

    primary = read(PUB / "effects.csv")
    extra = read(PUB / "precision_effects.csv")
    studies = [
        {row["contrast"]: cell(row) for row in rows if row["split"] == split}
        for split, rows in [("test", primary), ("transfer", primary), ("transfer", extra)]
    ]
    metrics = {
        "coupled_status": "Coupled vs Status",
        "clean_coupled_status": "Ordinary completion vs Status",
        "coupled_disjoint": "Coupled vs disjoint donor",
        "crossed_disjoint": "Crossed vs disjoint donor",
        "interaction": "Matched interaction",
        "crossed_reverse": "Crossed vs reverse donor",
        "half_status": "Half crossed vs Status",
        "crossed_status": "Crossed vs Status",
        "coupled_adaptive_greedy": "Coupled vs adaptive greedy",
    }
    fields["effectrows"] = "\n".join(
        "| " + label + " | " + " | ".join(study[k] for study in studies) + " |"
        for k, label in metrics.items()
    )
    fields["jobrows"] = "\n".join(
        "| "
        + " | ".join(
            j[k] for k in ("id", "stage", "minutes", "gpu_minutes", "elapsed_s", "status", "validation")
        )
        + " |"
        for j in jobs
    )
    return Path("v4/status.md.in").read_text().format_map(fields)


def integrity():
    files = inventory("v4") | inventory("docs/v4") | inventory(PUB)
    for f in (MANIFEST, INDEX):
        files.pop(str(f), None)
    for f in (
        STATUS,
        q.STATE4,
        Path("reports/reproducibility_manifest.json"),
        Path("reports/artifact_index.csv"),
    ):
        files[str(f)] = sha(f)
    for j in q.state()["jobs"]:
        d = q.ROOT / j["run"]
        for p in (d / "request.json", d / "receipt.json", Path("logs") / f"cg4-{j['stage']}-{j['id']}.out"):
            if p.exists():
                files[str(p)] = sha(p)
    return files


def index_rows(files):
    rows = [dict(path=k, sha256=v) for k, v in sorted(files.items())]
    for j in q.state()["jobs"]:
        d = q.ROOT / j["run"]
        for p in sorted(d.rglob("*")):
            if p.is_file() and str(p) not in files:
                rows.append(dict(path=p.as_posix(), sha256=sha(p)))
    return rows + [dict(path=str(p), sha256="") for p in (INDEX, MANIFEST)]


def install(jobs, totals):
    for name, p in copies().items():
        dest = PUB / name
        require(not dest.exists() or sha(dest) == sha(p), "conflicting release file " + name)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    body = status(jobs, totals)
    require(not STATUS.exists() or STATUS.read_text() == body, "status differs")
    if not STATUS.exists():
        write(STATUS, body)
    files = integrity()
    if MANIFEST.exists():
        require(files == load(MANIFEST)["files"], "existing V4 manifest changed")
        return
    csvout(INDEX, index_rows(files))
    dump(
        MANIFEST,
        dict(
            sha256_index=sha(INDEX),
            files=files,
            git_head=gitrev(),
            totals=totals,
            external="BLOCKED",
            receipts={name: sha(q.path(name) / "receipt.json") for name in q.PLAN},
        ),
    )


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []
        self.ids = set()
        self.cases = []
        self.options = []

    def handle_starttag(self, tag, attrs):
        x = dict(attrs)
        if "id" in x:
            self.ids.add(x["id"])
        for attr in ("src", "href"):
            if attr in x:
                self.refs.append(x[attr])
        if "data-trial" in x:
            self.cases.append(x["data-trial"])
        if tag == "option":
            self.options.append(x["value"])


def verify_links():
    page = Page()
    page.feed((PUB / "dashboard.html").read_text())
    require(page.options == page.cases == list(map(str, range(9))), "selector mismatch")
    for ref in page.refs:
        require(
            ref[1:] in page.ids if ref.startswith("#") else (PUB / ref).is_file(),
            "broken dashboard link " + ref,
        )
    for doc in (STATUS, PUB / "results.md", *sorted(Path("docs/v4").rglob("*.md"))):
        for link in re.findall(r"\]\(([^ )]+)\)", doc.read_text()):
            if not link.startswith(("https://", "http://", "#")):
                require((doc.parent / link.split("#")[0]).exists(), f"missing {link} in {doc}")


def verify(jobs, totals):
    m = load(MANIFEST)
    require(
        m["git_head"] == gitrev() and m["external"] == "BLOCKED" and totals == m["totals"], "ledger drift"
    )
    require(m["files"] == integrity() and m["sha256_index"] == sha(INDEX), "file inventory drift")
    require(all(sha(q.path(k) / "receipt.json") == h for k, h in m["receipts"].items()), "receipt drift")
    require(all(sha(PUB / name) == sha(p) for name, p in copies().items()), "local product changed")
    require(STATUS.read_text() == status(jobs, totals), "consolidated totals changed")
    require(
        all(
            Path(r["path"]).is_file() and (not r["sha256"] or sha(r["path"]) == r["sha256"])
            for r in read(INDEX)
        ),
        "artifact index",
    )
    verify_links()
    for name, n in (("outcomes", 86), ("confirmation", 36), ("precision_results", 18)):
        rows = read(PUB / (name + ".csv"))
        require(
            len(rows) == n
            and all(
                int(r["wrong"]) + int(r["valid"]) + int(r["held"]) == int(r["slots"])
                and int(r["missing"]) == int(r["bypasses"]) == 0
                for r in rows
            ),
            "outcomes " + name,
        )
    require(
        load(PUB / "confirmation.json") == q.result("repeat")["confirmation"]
        and load(PUB / "precision.json") == q.result("report")["precision"],
        "study drift",
    )
    print(
        "V4 verified",
        len(read(INDEX)),
        "artifacts",
        len(jobs),
        "jobs",
        len(q.PLAN),
        "validated V4 stages, external BLOCKED",
    )
    print(totals)


def main():
    os.umask(0o077)
    require(sys.argv[1:] in ([], ["install"]), "usage: python -m v4.verify [install]")
    with registered():
        jobs, totals = evidence()
        if sys.argv[1:]:
            install(jobs, totals)
        verify(jobs, totals)


if __name__ == "__main__":
    main()
