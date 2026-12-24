"""Render the verified results again with the separate reproducibility evidence."""

import html
import os
import re
import shutil
import zipfile
import subprocess
import sys
from pathlib import Path

from cyberguard.common import dump, load, require, sha
from . import portfolio
from .local_validation import check_pdf, office_environment, render, unpack
from .queue import path, receipt


def run(folder, stage):
    orig = path("publish_local")
    old = receipt("publish_local")
    cold, training, assurance = (receipt(k) for k in ("rescore", "retrain", "assurance"))
    require(
        cold["exact"]
        and cold["score_files_byte_equal"]
        and training["exact"]
        and training["training_log_equal"],
        "incomplete rerun",
    )
    require(assurance["local_checks"]["monitor"]["expressions"] == 6, "dashboard validation")
    caps = {
        k: html.unescape(c)
        for k, c in re.findall(
            r'<img src="figures/([^"]+)[.]svg" alt="([^"]*)"', (orig / "index.html").read_text()
        )
    }
    require(len(caps) == old["figures"], "missing captions")
    figs = folder / "figures"
    shutil.copytree(orig / "figures", figs)
    for f in [*orig.glob("*.csv"), orig / "ceiling.json"]:
        shutil.copyfile(f, folder / f.name)
    for step, names in {
        "assurance": ["graph_performance.csv", "benchmarks.csv", "parity.json"],
        "retrain": ["checkpoints.csv"],
        "evaluate": ["test_timing.csv", "redacted_errors.csv", "bins.csv", "curves.csv"],
        "fit": ["importance.csv", "search.csv", "group_cv.csv"],
        "freeze": ["allocation_search.csv", "calibration_search.csv"],
        "neural": ["training.csv"],
    }.items():
        for name in names:
            shutil.copyfile(path(step) / name, folder / name)
    shutil.copyfile(path("rescore") / "comparison.json", folder / "cold_model_check.json")
    monitoring = (
        receipt("observability")["checks"] if stage == "release" else assurance["local_checks"]["monitor"]
    )
    dump(folder / "monitoring_check.json", monitoring)
    for name in ["outcomes", "detection", "calibration", "matched_budget"]:
        shutil.copyfile(
            path("compat_study") / "study" / (name + ".csv"), folder / ("v2_compat_" + name + ".csv")
        )
    proxy = (
        Path(
            next(
                r["artifacts"]
                for r in load("reports/run_state.json")["jobs"]
                if r["id"] == "108733" and r["validation"] == "PASSED"
            )
        )
        / "study/outcomes.csv"
    )
    require(
        sha(proxy) == load(folder / "request.json")["inputs"][str(proxy.relative_to(Path.cwd()))],
        "proxy outputs changed",
    )
    shutil.copyfile(proxy, folder / "v2_proxy_outcomes.csv")
    post = dict(
        order=old["ranking"],
        ceiling=old["ceiling"],
        extra=portfolio.table(orig / "exploratory_contrasts.csv"),
        repeat=(cold, training, assurance["graph"]),
    )
    body = portfolio.compose(portfolio.gather(), post)
    (folder / "results.md").write_text(portfolio.markdown(body, caps), encoding="utf-8")
    word = folder / "cyberguard_v3_report.docx"
    pdf = word.with_suffix(".pdf")
    portfolio.word(body, caps, figs, word)
    with zipfile.ZipFile(word) as z:
        require(z.testzip() is None and b"14,080" in z.read("word/document.xml"), "Word contents")
    portfolio.pdf(body, caps, figs, pdf)
    page = folder / "index.html"
    portfolio.dashboard(body, caps, page)
    markup = page.read_text()
    links = re.findall(r'(?:src|href)="([^"]+)"', markup)
    require(
        all(
            (f'id="{item[1:]}"' in markup if item.startswith("#") else (folder / item).is_file())
            for item in links
        ),
        "dashboard link",
    )
    tmp = (Path("private/v3") / ("validator-" + os.environ["SLURM_JOB_ID"])).resolve()
    tmp.mkdir(exist_ok=False)
    base = tmp / "userland"
    unpack(base)
    env = office_environment(base, tmp)
    checks = dict(pdf=check_pdf(base, pdf, env), word=render(base, tmp, word, env), links=len(links))
    if stage == "release":
        require(sha(folder / "paired.csv") == sha(path("evaluate") / "paired.csv"), "contrast drift")
        require(
            sha(folder / "classification.csv") == sha(path("evaluate") / "classification.csv"),
            "detector drift",
        )
        require(
            sha(folder / "results.md") == sha(path("report_update") / "results.md"), "study narrative drift"
        )
        subprocess.run(
            [base / "usr/bin/pdftoppm", "-scale-to", "450", "-png", tmp / pdf.name, tmp / "page"],
            check=True,
            env=env,
            timeout=70,
        )
        checks["application_subset"] = application_subset(tmp)
    dump(folder / "render_check.json", checks)
    return dict(validated=True, figures=len(caps), checks=checks, source=orig.name)


def application_subset(temp):
    """Test the exact COPY inputs in isolation without building or running a container."""
    import yaml
    import json
    import re
    from fnmatch import fnmatchcase

    target = temp / "app"
    recipe = Path("v3/Dockerfile").read_text()
    steps = [l.split() for l in recipe.splitlines() if l.startswith("COPY ")]
    rules = Path("v3/Dockerfile.dockerignore").read_text().splitlines()
    require(rules[0] == "**" and all(item.startswith("!") for item in rules[1:]), "context deny by default")
    require(
        "USER 10001:10001" in recipe and "EXPOSE" not in recipe and "--require-hashes" in recipe, "recipe"
    )
    for _, src, dst in steps:
        if src.endswith("/"):
            files = [
                p
                for p in Path(src).glob("*")
                if p.is_file()
                and any(
                    fnmatchcase(p.as_posix(), x[1:])
                    for x in rules
                    if x.startswith("!") and not x.endswith("/")
                )
            ]
        else:
            require("!" + src in rules, "missing build input")
            files = [Path(src)]
        for file in files:
            dest = target / dst.removeprefix("/app/") / file.name if dst.endswith("/") else target / dst
            require(dest.resolve().is_relative_to(target), "build path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    ci = yaml.safe_load(Path(".github/workflows/v3-local.yml").read_text())
    require("contracts" in ci["jobs"], "workflow")
    command = json.loads(next(l[4:] for l in recipe.splitlines() if l.startswith("CMD ")))
    require(command[:4] == ["python", "-B", "-m", "unittest"], "unexpected test entrypoint")
    env = dict(
        os.environ, HOME=str(temp), TMPDIR=str(temp), PYTHONPATH=str(Path("private/v3/packages").resolve())
    )
    p = subprocess.run(
        [sys.executable, "-S", *command[1:]], cwd=target, env=env, capture_output=True, text=True, timeout=130
    )
    text = p.stdout + p.stderr
    (temp / "app-check.log").write_text(text)
    print(text[-920:], flush=True)
    require(p.returncode == 0 and "skipped" not in text, "isolated application suite")
    return dict(tests=int(re.search(r"Ran (\d+) tests", text)[1]), docker=False)
